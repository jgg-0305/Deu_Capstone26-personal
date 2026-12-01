"""관제 API 프로세스가 RTSP를 한 번 받아 원본 보기, 분석, 사건 녹화에 배분한다."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from io import BytesIO
import logging
from threading import Condition, Event, Lock, Thread
from time import monotonic

import av

from backend.samples import MAX_CLIP_BYTES
from backend.rtsp_protocol import MAX_PIXELS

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
    _raw: bytes | None = None
    _jpeg: bytes | None = None

    def raw(self):
        with self.lock:
            if self._raw is None:
                self._raw = self.image.to_ndarray(format="bgr24").tobytes()
            return self._raw

    def jpeg(self):
        with self.lock:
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


def clip_packets(packets, event_ms, end_ms):
    # 이전 키프레임에서 재생을 시작하되, 기존 사건 클립의 길이 상한을 보존한다.
    start_ms = max(event_ms - 10_000, end_ms - 15_900)
    covering = [index for index, packet in enumerate(packets)
                if packet.keyframe and packet.position <= start_ms]
    if covering and packets[covering[-1]].position >= end_ms - 15_900:
        first = covering[-1]
    else:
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
        self.frames = deque(maxlen=6)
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
            self.frames.clear()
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
            self.generation += 1
            self.stream = stream
        offset = None
        previous = (monotonic() - self.started) * 1000
        fallback_step = 1000 / float(stream.average_rate or 30)
        for packet in container.demux(stream):
            if self.expired():
                break
            if packet.pts is not None and packet.time_base is not None:
                timestamp = float(packet.pts * packet.time_base) * 1000
                if offset is None:
                    offset = (monotonic() - self.started) * 1000 - timestamp
                if packet.dts is not None and packet.size and stream.codec_context.name == "h264":
                    entry = Encoded(bytes(packet), packet.pts, packet.dts, packet.duration or 0,
                                    packet.time_base, packet.is_keyframe, timestamp + offset)
                    with self.condition:
                        self.packets.append(entry)
                        self.packet_bytes += len(entry.data)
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
                    self.frames.append(Frame(self.sequence, self.generation, pts, monotonic(), image))
                    self.condition.notify_all()

    def next_frame(self, sequence, newest=False):
        with self.condition:
            self.condition.wait_for(lambda: self.stopped.is_set() or
                                    (self.frames and self.frames[-1].sequence > sequence), timeout=1)
            now = monotonic()
            items = reversed(self.frames) if newest else iter(self.frames)
            return next((item for item in items if item.sequence > sequence and now - item.received <= .5), None)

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
            item.thread.join()

    def release(self, item):
        with item.condition:
            item.viewers -= 1
            if not item.viewers:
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
            if source.next_frame(0, newest=True) is not None:
                return True
        return False
    finally:
        sources.release(source)
