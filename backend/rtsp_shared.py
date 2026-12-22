"""관제 API 프로세스가 RTSP를 한 번 받아 원본 보기, 분석, 사건 녹화에 배분한다."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from io import BytesIO
import logging
from math import floor
from threading import Condition, Event, Lock, Thread
from time import monotonic

import av
import numpy as np

from backend.samples import MAX_CLIP_BYTES
from backend.rtsp_protocol import ANALYSIS_FPS, MAX_PIXELS, PLANAR_FORMAT, PLANAR_HEADER

PACKET_BUDGET = 32 * 1024 * 1024
PACKET_WINDOW_MS = 24_000
IDLE_SECONDS = 6
logger = logging.getLogger(__name__)


@dataclass
class Frame:
    sequence: int
    generation: int
    pts: float
    received: float
    image: av.VideoFrame
    lock: Lock = field(default_factory=Lock)
    _raw: memoryview | None = None
    _jpeg: bytes | None = None

    def raw(self):
        with self.lock:
            if self._raw is None:
                pixels = np.ascontiguousarray(self.image.to_ndarray(format="bgr24"))
                self._raw = memoryview(pixels).cast("B").toreadonly()
            return self._raw

    def analysis_parts(self):
        image = self.image
        # YUV420P는 색차 평면의 가로와 세로가 절반이다. 두 축을 정확히 나눌 수 없거나
        # 원본 형식이 다르면 워커가 바로 읽을 수 있는 BGR 배열 한 개로 보낸다.
        if image.format.name != PLANAR_FORMAT or image.width % 2 or image.height % 2:
            return (self.raw(),)
        # 카메라의 원본 색 공간을 보존하고 워커에서 실제 분석할 프레임만 BGR로 변환한다.
        header = PLANAR_HEADER.pack(image.colorspace, image.color_range)
        planes = image.planes
        # 행 사이에 여분의 바이트가 없을 때만 디코더 메모리를 그대로 공유한다.
        # 패딩까지 보내면 워커가 계산한 평면 경계와 어긋나 색이 잘못 복원된다.
        if all(plane.line_size == plane.width for plane in planes):
            return (header, *(memoryview(plane)[:plane.width * plane.height].toreadonly()
                              for plane in planes))
        # 행에 패딩이 있으면 기존과 같은 연속된 YUV 배열로 옮긴다.
        return header, memoryview(image.to_ndarray()).cast("B").toreadonly()

    # 연속 바이트가 필요한 호출에는 헤더와 평면을 묶어서 반환한다. 스트리밍은 analysis_parts를 직접 사용한다.
    def analysis_payload(self):
        parts = self.analysis_parts()
        return parts[0] if len(parts) == 1 else b"".join(parts)

    def jpeg(self):
        with self.lock:
            # 같은 프레임을 여러 브라우저가 요청해도 축소와 JPEG 인코딩은 한 번만 한다.
            # 분석에 전달할 원본은 그대로 두고 미리보기용 결과만 이 프레임에 보관한다.
            if self._jpeg is None:
                width, height = self.image.width, self.image.height
                scale = min(1, 960 / width, 540 / height)
                image = self.image.reformat(width=max(1, round(width * scale)),
                                            height=max(1, round(height * scale)),
                                            format="rgb24").to_image()
                output = BytesIO()
                image.save(output, format="JPEG", quality=75)
                self._jpeg = output.getvalue()
            return self._jpeg


@dataclass(frozen=True)
class Encoded:
    data: bytes
    pts: int
    dts: int
    duration: int
    time_base: Fraction
    keyframe: bool
    position: float


class AnalysisCadence:
    """첫 표시 시각부터 1/3초 간격의 슬롯마다 실제 원본 프레임을 하나씩 선택한다."""

    def __init__(self):
        self.origin = None
        self.slot = -1

    def take(self, pts):
        if self.origin is None:
            self.origin = pts
        # 카메라 타임베이스에서 밀리초로 바꿀 때 생기는 경계 반올림을 허용한다.
        slot = floor((pts - self.origin + .5) * ANALYSIS_FPS / 1000)
        if slot <= self.slot:
            return False
        # 예를 들어 15 fps 영상을 3 fps로 분석하면 보통 다섯 장마다 한 장을 고른다.
        # 시각이 여러 칸 뛰어도 같은 프레임을 복제해서 빈 칸을 채우지 않는다.
        self.slot = slot
        return True


def clip_packets(packets, event_ms, end_ms):
    # 이전 키프레임에서 재생을 시작하되, 기존 사건 클립의 길이 상한을 보존한다.
    start_ms = max(event_ms - 10_000, end_ms - 15_900)
    covering = [index for index, packet in enumerate(packets)
                if packet.keyframe and packet.position <= start_ms]
    if covering and packets[covering[-1]].position >= end_ms - 15_900:
        first = covering[-1]
    else:
        # 앞선 키프레임을 쓰면 길이 제한을 넘거나 이미 버퍼에서 빠진 경우다.
        # 사건 시각까지 재생을 시작할 수 있는 다음 키프레임이 없다면 이 클립은 생략한다.
        first = next((index for index, packet in enumerate(packets)
                      if packet.keyframe and start_ms <= packet.position <= event_ms), None)
    if first is None:
        return []
    selected = []
    for packet in packets[first:]:
        # 복호 순서의 연속 부분만 사용한다. 중간 패킷을 빼면 B 프레임 참조가 끊길 수 있다.
        if packet.position > end_ms:
            break
        selected.append(packet)
    return selected


class Source:
    def __init__(self, url, done):
        self.url = url
        self.done = done
        self.condition = Condition()
        self.stopped = Event()
        self.thread = Thread(target=self.run, name="rtsp-ingest", daemon=True)
        self.viewers = 0
        self.idle_at = None
        self.started = monotonic()
        self.preview_frame = None
        self.analysis_frame = None
        self.sequence = 0
        self.generation = 0
        self.stream = None
        self.packets = deque()
        self.packet_bytes = 0

    def expired(self):
        with self.condition:
            if self.idle_at is not None and monotonic() >= self.idle_at:
                self.stopped.set()
            return self.stopped.is_set()

    def clear(self):
        with self.condition:
            self.stream = None
            self.preview_frame = None
            self.analysis_frame = None
            self.packets.clear()
            self.packet_bytes = 0
            self.condition.notify_all()

    def run(self):
        try:
            while not self.expired():
                try:
                    with av.open(self.url, format="rtsp",
                                 options={"rtsp_transport": "tcp", "probesize": "65536",
                                          "analyzeduration": "1000000", "fflags": "+genpts"},
                                 timeout=(5, 5)) as container:
                        try:
                            self.receive(container)
                        finally:
                            self.clear()
                except (av.FFmpegError, OSError, ValueError, RuntimeError, IndexError):
                    # 라이브러리 오류에 포함될 수 있는 카메라 계정과 주소를 노출하지 않는다.
                    logger.debug("RTSP 수신을 다시 시도합니다.")
                self.stopped.wait(1)
        finally:
            self.stopped.set()
            self.clear()
            self.done(self)

    def receive(self, container):
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        with self.condition:
            # sequence는 수신기가 살아 있는 동안 계속 증가하고 generation은 다시 연결할
            # 때마다 바뀐다. 워커는 세대가 바뀐 첫 표본 앞에서 대기열과 추적 이력을 정리한다.
            self.generation += 1
            self.stream = stream
        offset = None
        previous = (monotonic() - self.started) * 1000
        fallback_step = 1000 / float(stream.average_rate or 30)
        analysis = AnalysisCadence()
        for packet in container.demux(stream):
            if self.expired():
                break
            if packet.pts is not None and packet.time_base is not None:
                timestamp = float(packet.pts * packet.time_base) * 1000
                if offset is None:
                    # 카메라가 부여한 첫 표시 시각은 0이 아닐 수 있다. 녹화 패킷과
                    # 디코딩된 분석 프레임이 같은 사건 시각을 가리키도록 기준을 맞춘다.
                    offset = (monotonic() - self.started) * 1000 - timestamp
                # 사건 녹화에 필요한 H.264 압축 패킷은 디코딩 전에 보관한다. 분석이 선택한
                # 프레임 수와 무관하게 버퍼에 남은 원본 영상으로 클립을 만들 수 있다.
                if packet.dts is not None and packet.size and stream.codec_context.name == "h264":
                    entry = Encoded(bytes(packet), packet.pts, packet.dts, packet.duration or 0,
                                    packet.time_base, packet.is_keyframe, timestamp + offset)
                    with self.condition:
                        self.packets.append(entry)
                        self.packet_bytes += len(entry.data)
                        # 카메라별 비트레이트가 달라 시간만 제한하면 메모리 사용량이
                        # 크게 달라진다. 시간 또는 용량 중 먼저 넘은 쪽을 기준으로 비운다.
                        while self.packets and (self.packet_bytes > PACKET_BUDGET or
                                entry.position - self.packets[0].position > PACKET_WINDOW_MS):
                            self.packet_bytes -= len(self.packets.popleft().data)
            for image in packet.decode():
                if not image.width or not image.height or image.width * image.height > MAX_PIXELS:
                    continue
                value = float(image.time) * 1000 + offset if image.time is not None and offset is not None else None
                # 패킷에 표시 시각이 없는 장치에서도 일정한 영상 시각을 제공한다.
                pts = value if value is not None and value > previous else previous + fallback_step
                previous = pts
                with self.condition:
                    self.sequence += 1
                    frame = Frame(self.sequence, self.generation, pts, monotonic(), image)
                    # 미리보기는 최신 FHD 한 장만 보관한다. 분석 슬롯에서 선택한 프레임은 별도로 둔다.
                    self.preview_frame = frame
                    if analysis.take(pts):
                        self.analysis_frame = frame
                    self.condition.notify_all()

    def next_frame(self, sequence):
        with self.condition:
            def ready():
                frame = self.preview_frame
                return self.stopped.is_set() or (frame is not None and frame.sequence > sequence)

            self.condition.wait_for(ready, timeout=1)
            frame = self.preview_frame
            if frame is not None and frame.sequence > sequence and monotonic() - frame.received <= .5:
                return frame
            return None

    # 분석 소비자가 직전에 받은 시퀀스를 건너뛰고, 수신 시각이 아직 유효한 표본만 반환한다.
    def next_analysis_frame(self, sequence):
        with self.condition:
            def ready():
                frame = self.analysis_frame
                return frame is not None and frame.sequence > sequence and monotonic() - frame.received <= .5

            self.condition.wait_for(lambda: self.stopped.is_set() or ready(), timeout=1)
            return self.analysis_frame if not self.stopped.is_set() and ready() else None

    def recording(self, event_ms, end_ms):
        output = BytesIO()
        with self.condition:
            packets = clip_packets(tuple(self.packets), event_ms, end_ms)
            if (self.stream is None or not packets or packets[-1].position < event_ms or
                    sum(len(packet.data) for packet in packets) > MAX_CLIP_BYTES):
                return None
            # 입력 세션이 닫히기 전에 코덱 설정만 복사한다. 실제 MP4 작성은 수신 잠금 밖에서 한다.
            container = av.open(output, mode="w", format="mp4")
            try:
                stream = container.add_stream_from_template(self.stream)
            except Exception:
                container.close()
                raise
        with container:
            # 첫 패킷의 디코딩 시각을 기준으로 표시 시각과 디코딩 시각을 함께 옮긴다.
            # 두 시각의 차이를 보존해야 표시 순서와 복호화 순서가 다른 프레임도 재생된다.
            start = packets[0].dts
            for item in packets:
                packet = av.Packet(item.data)
                packet.pts, packet.dts = item.pts - start, item.dts - start
                packet.duration, packet.time_base = item.duration, item.time_base
                packet.is_keyframe = item.keyframe
                packet.stream = stream
                container.mux(packet)
        clip = output.getvalue()
        if len(clip) > MAX_CLIP_BYTES or clip[4:8] != b"ftyp":
            return None
        duration = packets[-1].position - packets[0].position + float(
            packets[-1].duration * packets[-1].time_base) * 1000
        return (clip, round(duration)) if 0 < round(duration) <= 16_000 else None


class Sources:
    def __init__(self):
        self.lock = Lock()
        self.active = {}

    def done(self, item):
        with self.lock:
            # 종료 콜백은 수신 스레드에서 실행된다. 같은 주소에 새 수신기가 등록됐다면
            # 이전 연결을 정리하는 과정에서 새 항목을 지우지 않는다.
            if self.active.get(item.url) is item:
                del self.active[item.url]

    def acquire(self, url):
        while True:
            with self.lock:
                item = self.active.get(url)
                if item is None:
                    item = self.active[url] = Source(url, self.done)
                    item.thread.start()
                with item.condition:
                    if not item.stopped.is_set():
                        item.viewers += 1
                        item.idle_at = None
                        return item
            # 종료 중인 연결이 실제로 닫힌 이후에만 다시 연결한다.
            # 종료 콜백도 self.lock을 얻어야 한다. 잠금을 풀고 기다려야 서로의 종료를 기다리지 않는다.
            item.thread.join()

    def release(self, item):
        with item.condition:
            item.viewers -= 1
            if not item.viewers:
                # 화면 전환 직후 분석기가 같은 URL을 다시 요청할 수 있다.
                # 유휴 기한 전 acquire가 들어오면 연결을 유지해 새 세대 전환을 피한다.
                item.idle_at = monotonic() + IDLE_SECONDS

    def recording(self, url, event_ms, end_ms):
        with self.lock:
            item = self.active.get(url)
        return item.recording(event_ms, end_ms) if item is not None else None

    def close(self):
        with self.lock:
            items = tuple(self.active.values())
        for item in items:
            item.stopped.set()
            with item.condition:
                item.condition.notify_all()
        for item in items:
            item.thread.join(timeout=6)


sources = Sources()


def video_available(url):
    source = sources.acquire(url)
    try:
        deadline = monotonic() + 8
        while not source.stopped.is_set() and monotonic() < deadline:
            if source.next_frame(0) is not None:
                return True
        return False
    finally:
        sources.release(source)
