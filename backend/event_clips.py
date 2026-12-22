"""실시간 영상의 감지 전후 프레임만 보관하고 브라우저 재생용 MP4로 변환한다."""

from bisect import bisect_right
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore

import cv2

from backend.samples import MAX_CLIP_BYTES

PRE_MS = 10_000
POST_MS = 5_000
FRAME_MS = 200


def encode_clip(ffmpeg, frames, start, end):
    timestamps = [timestamp for timestamp, _ in frames]
    # 수신 간격이 일정하지 않은 웹캠 프레임을 5 FPS로 맞춘다. 출력 시각까지 들어온
    # 마지막 사진을 골라 중간 프레임이 비어도 클립이 빨리 재생되지 않게 한다.
    images = b"".join(frames[bisect_right(timestamps, timestamp) - 1][1]
                      for timestamp in range(start, end + 1, FRAME_MS))
    with TemporaryDirectory() as directory:
        output = Path(directory) / "event.mp4"
        subprocess.run([
            ffmpeg, "-loglevel", "error", "-f", "image2pipe", "-framerate", "5",
            "-vcodec", "mjpeg", "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "ultrafast", "-vf", "scale=in_range=full:out_range=tv",
            "-pix_fmt", "yuv420p", "-color_range", "tv", "-movflags", "+faststart", str(output),
        ], input=images, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=True, timeout=20)
        if output.stat().st_size > MAX_CLIP_BYTES:
            raise ValueError("사건 클립 크기가 제한을 넘었습니다.")
        return output.read_bytes()


class LiveEventClips:
    """최근 영상만 메모리에 두고 사건이 생기면 앞뒤 구간을 별도 스레드에서 저장한다."""

    def __init__(self, publish, copy_clip=None):
        self.publish = publish
        self.copy_clip = copy_clip
        # RTSP 녹화는 공유 수신기의 원본 패킷을 사용한다. 분석 샘플을 영상으로 반복하지 않는다.
        self.ffmpeg = which("ffmpeg") if copy_clip is None else None
        self.frames = deque(maxlen=(PRE_MS + POST_MS) // FRAME_MS + 16)
        self.pending = []
        self.executor = ThreadPoolExecutor(max_workers=1)
        # 저장 중인 작업과 대기 작업을 합쳐 제한한다. 인코딩이 느릴 때 과거
        # 프레임 묶음이 계속 쌓여 실시간 분석까지 지연되는 것을 막는다.
        self.slots = BoundedSemaphore(3)
        if not self.ffmpeg and not self.copy_clip:
            print("사건 영상 저장에는 H.264 인코더가 포함된 FFmpeg가 필요합니다.", flush=True)

    def push(self, frame, timestamp):
        if self.ffmpeg and (not self.frames or timestamp - self.frames[-1][0] >= FRAME_MS):
            height, width = frame.shape[:2]
            scale = min(1, 640 / width, 480 / height)
            # 아래 인코더의 yuv420p 형식에 맞게 축소한 가로와 세로를 각각 짝수로 맞춘다.
            size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
            try:
                image = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    self.frames.append((timestamp, jpeg.tobytes()))
            except cv2.error:
                pass
        # 사건 전 영상은 이미 버퍼에 있다. 사건 후 구간까지 들어왔는지 영상 시각으로
        # 확인한 뒤 저장을 요청해 추론에 걸린 시간이 클립 길이에 영향을 주지 않게 한다.
        while self.pending and self.pending[0][0] + POST_MS <= timestamp:
            self.submit(*self.pending.pop(0))

    def start(self, timestamp, event_ids):
        if event_ids and (self.copy_clip or self.frames):
            # 사건 ID는 이미 API가 발급했다. 같은 시각의 사건들은 이후 구간이
            # 확보되면 하나의 영상을 만들고 각 사건 ID에 그 결과를 등록한다.
            self.pending.append((timestamp, event_ids))

    def submit(self, timestamp, event_ids):
        start = max(self.frames[0][0], timestamp - PRE_MS) if self.frames else timestamp
        end = min(self.frames[-1][0], timestamp + POST_MS) if self.frames else timestamp
        frames = tuple((time, image) for time, image in self.frames if time <= end)
        # 대기열이 가득 차면 이미 등록된 사건은 유지하고 이 클립 저장만 건너뛴다.
        # 분석 스레드는 인코더가 자리를 비울 때까지 기다리지 않는다.
        if not self.slots.acquire(blocking=False):
            print("사건 클립 저장 대기열이 가득 찼습니다.", flush=True)
            return
        self.executor.submit(self.save, frames, start, end, event_ids, timestamp)

    def save(self, frames, start, end, event_ids, timestamp):
        try:
            copied = self.copy_clip(timestamp) if self.copy_clip else None
            if copied is None:
                if not self.ffmpeg or not frames:
                    print("사건 원본 스트림과 대체 녹화 프레임을 사용할 수 없습니다.", flush=True)
                    return
                clip = encode_clip(self.ffmpeg, frames, start, end)
                duration = ((end - start) // FRAME_MS + 1) * FRAME_MS
            else:
                clip, duration = copied
            for event_id in event_ids:
                try:
                    self.publish(event_id, clip, duration)
                except (RuntimeError, OSError) as error:
                    print(f"사건 클립 등록 실패: {type(error).__name__}", flush=True)
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            print(f"사건 클립 인코딩 실패: {type(error).__name__}", flush=True)
        finally:
            self.slots.release()

    def reset(self):
        # 수신 종료나 재접속 때는 확보된 구간까지만 제출한다. 이전 연결의 사진과
        # 새 연결의 사진이 한 영상에 섞이지 않게 제출 후 버퍼를 비운다.
        for timestamp, event_ids in self.pending:
            self.submit(timestamp, event_ids)
        self.pending.clear()
        self.frames.clear()

    def close(self):
        self.reset()
        self.executor.shutdown()
