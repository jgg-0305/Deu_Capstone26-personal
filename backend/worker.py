# 영상 분석 작업을 가져오는 백엔드 워커다. 파일과 실시간 작업 슬롯을 분리하고 가중치 해시를 확인한다. 소스 시각에 따라 인물 추적, 행동
# 추론과 상품 규칙을 실행하며 진행 상태와 사건을 내부 API로 보낸다.
"""저장소의 모델로 등록된 파일과 실시간 영상 소스를 분석한다."""

import argparse
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from threading import Condition, Event, Lock, Thread
from queue import Empty, Queue
from datetime import datetime, timezone
from functools import lru_cache, partial
from importlib.metadata import version
import hashlib
import json
import math
import os
import platform
import signal
import time
from uuid import UUID
from weakref import WeakValueDictionary

import av
import cv2
import numpy as np
import requests
import torch
from urllib3.exceptions import HTTPError

from backend.analysis_media import frame_path
from backend.behavior_upload import MODEL_DIR, UPLOAD_PREFIX, normalize_behavior_model
from backend.auxiliary_models import BAG_MODEL_PATH, article_model_path
from backend.event_clips import LiveEventClips
from backend.kakao_images import IMAGE_LIMIT
from backend.pose_batch import pose_batches
from backend.rtsp_protocol import (ANALYSIS_FPS, HEADER, MAX_PIXELS, PLANAR_FORMAT, PLANAR_HEADER,
                                   PLANAR_HEADER_NAME, planar_payload_size)
from backend.pose_upload import uploaded_pose_path
from backend.samples import MAX_CLIP_BYTES, ROOT, source_path
from core.detector import HumanDetector, ObjectDetector, enable_metal_pipeline
from core.article_tracking import (
    ArticleDetector, ArticleSmokingGate, ArticleTracker, RepeatedPocketMotion, SmokingMotionEvidence,
    applicable_article_evidence, merge_article_views,
)
from core.bag_transfer import BagDetector, BagTransferTracker
from core.kpt_behavior_classifier import TrackBehaviorBuffer
from core.labels import label_en
from core.rgb_behavior_classifier import RgbBehaviorClassifier
from core.theft_monitor import TheftMonitor
from core.tracker import HumanTracker
from core.tracking_geometry import match_keypoints

RULE_VERSION = "stand-pos-v2"
ARTICLE_RULE_VERSION = "article-trajectory-v26"
ARTICLE_ARBITRATION_THRESHOLD = 0.5
STOP = Event()
_metal_models = WeakValueDictionary()
_metal_load_lock = Lock()


def _warm_frame_detector(detector, frame, metal):
    if not metal:
        detector.detect(frame)
        return
    # 동일 가중치와 입력 설정의 검출기는 카메라 간 공유된다. 첫 호출이
    # 성공한 뒤에만 완료 표시를 남겨 다른 채널의 중복 추론을 막는다.
    with _metal_load_lock:
        if not vars(detector).get("_live_warmed"):
            detector.detect(frame)
            detector._live_warmed = True


@lru_cache(maxsize=1)
def _release_warmup_memory():
    """macOS 워커에서 모델 로딩 후 남은 할당기의 유휴 페이지를 한 번만 반환한다."""
    import ctypes
    import gc

    # 네 채널이 동시에 예열을 마쳐도 실제 정리는 한 번만 한다. 실행 중인
    # 텐서와 예열한 Metal 캐시는 유지해 첫 실측에서 다시 할당하지 않는다.
    gc.collect()
    try:
        release = ctypes.CDLL(None).malloc_zone_pressure_relief
    except (AttributeError, OSError):
        return
    release.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    release.restype = ctypes.c_size_t
    release(None, 0)


class EventEpisodes:
    """규칙 판정에서 모델 판정으로 짧게 전환되어도 같은 도난 사건을 유지한다."""

    def __init__(self):
        self.previous = set()
        self.theft_seen = {}
        self.theft_started = {}
        self.reported_bag = {}
        self.reported_stand = {}

    def reset(self):
        self.previous.clear()
        self.theft_seen.clear()
        self.theft_started.clear()
        self.reported_bag.clear()
        self.reported_stand.clear()

    def started(self, candidates, source_ms, bag_episodes=None, *, stand_episodes=None, repeated_pockets=()):
        # 후보 키에는 판정 방식까지 들어가므로 같은 사람이 규칙에서 모델로 넘어가면
        # 키가 바뀐다. 직전 키 외에 사람별 영상 시각도 비교해 한 동작의 중복 발행을 막는다.
        # API의 producer_event_key는 이 단계가 끝난 뒤 같은 요청이 재전송될 때 쓰인다.
        bag_episodes = bag_episodes or {}
        self.reported_bag = {tid: episode for tid, episode in self.reported_bag.items()
                             if bag_episodes.get(tid) == episode}
        stand_episodes = stand_episodes or {}
        self.reported_stand = {tid: episode for tid, episode in self.reported_stand.items()
                               if stand_episodes.get(tid) == episode}
        # 같은 ID의 모델·규칙 경보가 짧은 시간 안에 교체되면 이미 본 후보와 비교한다.
        # 새 동작으로 경보를 다시 열 수 있는 시점은 최초 경보 기록으로 따로 관리한다.
        self.theft_seen = {tid: seen for tid, seen in self.theft_seen.items()
                           if 0 <= source_ms - seen[0] <= 1000}
        self.theft_started = {tid: started for tid, started in self.theft_started.items()
                              if 0 <= source_ms - started < 2000}
        starts = []
        for key in candidates:
            tid, kind, method = key
            if kind != "theft_suspected" or tid is None:
                if key not in self.previous:
                    starts.append(key)
                continue
            seen = self.theft_seen.get(tid)
            starts_episode = key not in self.previous and (seen is None or seen[1] == method)
            if method == "model" and tid in repeated_pockets and tid not in self.theft_started:
                starts_episode = True
            if method == "rule":
                # 가판대 미결제와 가방 은닉은 각 규칙이 부여한 사건 시작값으로 중복 발행을 막는다.
                if stand_episodes and candidates[key].get("rule_code") == "stand_pos":
                    episode = stand_episodes.get(tid)
                    reported = self.reported_stand
                else:
                    episode = bag_episodes.get(tid)
                    reported = self.reported_bag
                if episode is not None:
                    if reported is self.reported_bag and tid not in self.theft_started:
                        starts_episode = True
                    starts_episode &= reported.get(tid) != episode
                    reported[tid] = episode
            if starts_episode:
                starts.append(key)
                self.theft_started[tid] = source_ms
            self.theft_seen[tid] = (source_ms, method)
        self.previous = set(candidates)
        return starts


def limit_cpu_threads(predictor):
    """YOLO 초기화가 덮어쓴 CPU 병렬도를 추론 시작 시 복원한다."""
    # Metal 워커는 카메라별 스레드가 이미 병렬로 동작한다. 외형 추출의 CPU 연산이
    # 다시 여러 스레드를 점유해 다음 GPU 요청 제출을 지연시키지 않게 한다.
    limit = 1 if predictor.device.type == "mps" else 2
    if torch.get_num_threads() > limit:
        torch.set_num_threads(limit)


def load_yolo_detector(detector_type, path, artifact_id, *, metal, metal_fp16=False, **settings):
    def create():
        detector = detector_type(path, **settings)
        detector.model.add_callback("on_predict_start", limit_cpu_threads)
        if metal:
            detector.device = "mps"
            if metal_fp16:
                detector.half = True
            enable_metal_pipeline(detector.model, sequential_views=detector_type is BagDetector)
        return detector

    if not metal:
        return create()
    # 같은 가중치와 설정의 검출기만 공유한다. 마지막 사용자가 놓으면 캐시에서도 빠진다.
    key = (detector_type, path, artifact_id, metal_fp16, tuple(sorted(settings.items())))
    with _metal_load_lock:
        detector = _metal_models.get(key)
        if detector is None:
            detector = create()
            _metal_models[key] = detector
        return detector


def create_behavior_buffer(path, artifact_id, *, metal, **settings):
    if not metal:
        return TrackBehaviorBuffer(path, **settings)
    # Metal 워커의 행동 모델은 CPU에서 읽기 전용으로 실행한다. 검증된 가중치만 공유하고
    # 입력 시퀀스, 임계값, 예측 이력은 카메라마다 새로 만든 버퍼에 둔다.
    key = (TrackBehaviorBuffer, path, artifact_id)
    with _metal_load_lock:
        buffer = TrackBehaviorBuffer(path, device="cpu", shared_model=_metal_models.get(key), **settings)
        _metal_models[key] = buffer.model
        return buffer


def create_human_tracker(*, metal, **settings):
    if not metal:
        return HumanTracker(**settings)
    # DeepSORT의 기본 외형 추출기는 고정된 평가 모드다. ID와 외형 비교 기록은 공유하지 않는다.
    with _metal_load_lock:
        tracker = HumanTracker(embedder=_metal_models.get(HumanTracker), **settings)
        _metal_models[HumanTracker] = tracker.tracker.embedder
        return tracker


def encode_event_image(frame):
    height, width = frame.shape[:2]
    scale = min(1, 640 / width, 480 / height)
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    try:
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    except cv2.error:
        return None
    return base64.b64encode(jpeg.tobytes()).decode("ascii") if ok and jpeg.nbytes <= IMAGE_LIMIT else None


class SourceError(RuntimeError):
    """카메라 주소를 담지 않는 영상 입력 오류."""


class ModelError(RuntimeError):
    """실행 로그에 기록할 수 있는 모델 검증 오류."""


class WorkerError(RuntimeError):
    def __init__(self, path, status):
        self.status = status
        super().__init__(f"분석 API {path}: HTTP {status}")


class WorkerClient:
    def __init__(self, url, token):
        self.url = url.rstrip("/")
        self.token = token
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {token}"

    def request(self, method, path, body=None):
        # 같은 작업의 내부 요청은 연결을 재사용한다. 인증 헤더를 붙인 요청은 리디렉션을
        # 따라가지 않으며 본문이 없는 성공 응답은 JSON 변환을 건너뛴다.
        response = self.session.request(method, self.url + "/internal/v1" + path,
                                        json=body, timeout=(5, 15), allow_redirects=False)
        if not response.ok or response.is_redirect:
            raise WorkerError(path, response.status_code)
        return response.json() if response.content else None

    def copy_clip(self, path, lease, timestamp):
        try:
            with requests.get(
                self.url + "/internal/v1" + path + "/recording", params={"event_ms": timestamp},
                headers={"Authorization": f"Bearer {self.token}", "X-CCTV-Lease": lease},
                timeout=(5, 12), allow_redirects=False,
            ) as response:
                # 공유 녹화에서 가져온 영상은 길이 헤더, 바이트 수, MP4 식별자를 함께 확인한다.
                # 조건을 만족하지 못하면 호출부가 클립을 가져오지 못한 경우로 처리한다.
                if response.status_code == 200 and 12 <= len(response.content) <= MAX_CLIP_BYTES:
                    duration = int(response.headers["X-CCTV-Clip-Duration"])
                    if 0 < duration <= 16_000 and response.content[4:8] == b"ftyp":
                        return response.content, duration
        except (requests.RequestException, ValueError, KeyError):
            pass
        return None


    def upload_clip(self, path, lease, clip, duration):
        response = requests.post(
            self.url + "/internal/v1" + path, data=clip,
            headers={"Authorization": f"Bearer {self.token}", "X-CCTV-Lease": lease,
                     "Content-Type": "video/mp4"},
            params={"duration_ms": duration}, timeout=(5, 15), allow_redirects=False,
        )
        if not response.ok or response.is_redirect:
            raise WorkerError(path, response.status_code)


# 크기와 나노초 단위 수정 시각도 캐시 키에 포함한다. 여러 채널에서 같은 파일을
# 열 때는 해시를 재사용하고, 같은 경로의 파일 정보가 바뀌면 다시 읽는다.
@lru_cache(maxsize=16)
def model_digest(path, size, mtime_ns):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def local_article_model():
    path = article_model_path()
    if path is None and os.getenv("CCTV_ARTICLE_MODEL", "").strip():
        raise ModelError("CCTV_ARTICLE_MODEL이 가리키는 상품 추적 가중치 파일이 없습니다.")
    return path


def checkpoint_digest(path):
    if path is None:
        return None
    stat = path.stat()
    return model_digest(path, stat.st_size, stat.st_mtime_ns)


def verified_models(api, behavior_model, pose_model="human_pose"):
    manifest = json.loads((ROOT / "docs/design/model-manifest.json").read_text(encoding="utf-8"))
    # 디스크의 가중치, 배포 목록의 해시, 서버에 등록된 역할을 대조한다. paths는
    # 추론기가 열 파일이고 ids는 이 실행에서 사용한 모델을 DB에 기록할 식별자다.
    registered = {(item["name"], item["sha256"]): item for item in api.request("GET", "/models")}
    roles = {pose_model: "pose", "store_objects": "object", behavior_model: "behavior"}
    paths, ids = {}, {}
    for artifact in manifest["models"]:
        role = roles.get(artifact["id"])
        if role is None:
            continue
        path = ROOT / artifact["path"]
        if role == "pose":
            uploaded = uploaded_pose_path(artifact)
            if not MODEL_DIR.is_symlink() and not uploaded.is_symlink() and uploaded.is_file():
                path = uploaded
        if not path.is_file():
            raise ModelError(f"{artifact['id']} 모델 파일이 없습니다. 모델을 다시 첨부하거나 설치하세요.")
        stat = path.stat()
        digest = model_digest(path, stat.st_size, stat.st_mtime_ns)
        model = registered.get((artifact["id"], digest))
        if digest != artifact["sha256"] or model is None or model["role"] != role:
            raise ModelError(f"{artifact['id']} 모델의 해시 또는 등록 정보가 일치하지 않습니다.")
        paths[role], ids[role] = str(path), model["id"]
    if behavior_model.startswith(UPLOAD_PREFIX):
        # 사용자가 올린 행동 모델은 배포 목록 밖에 있다. 등록명에서 해시를 얻어 저장 경로를
        # 구성하고 실제 파일의 해시까지 맞는지 확인한 다음에만 추론기에 전달한다.
        digest = behavior_model.removeprefix(UPLOAD_PREFIX)
        model = registered.get((behavior_model, digest))
        if (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                or model is None or model["role"] != "behavior"):
            raise ModelError("첨부한 행동 모델이 등록되어 있지 않습니다.")
        path = MODEL_DIR / f"{digest}.pth"
        if MODEL_DIR.is_symlink() or path.is_symlink() or not path.is_file():
            raise ModelError("첨부한 행동 모델 파일을 찾을 수 없습니다.")
        stat = path.stat()
        if model_digest(path, stat.st_size, stat.st_mtime_ns) != digest:
            raise ModelError("첨부한 행동 가중치의 해시가 일치하지 않습니다.")
        paths["behavior"], ids["behavior"] = str(path), model["id"]
    if paths.keys() != {"pose", "object", "behavior"}:
        raise ModelError("분석에 필요한 모델이 목록에 없습니다.")
    return paths, ids


@contextmanager
def source_frames(run, camera_id, api, path, lease, *, keep_pending=None, frame_stats=None, reserve_slots=None):
    # 세 입력은 모두 (영상, 밀리초 시각)을 제공한다. 웹캠은 브라우저가 보낸 최신 사진,
    # RTSP는 공유 수신기, 파일은 이 작업이 직접 연 디코더에서 읽는다.
    source_type = run["source_type"]
    if source_type == "webcam":
        yield webcam_frames(camera_id)
        return
    if source_type == "rtsp":
        with rtsp_frames(api, path, lease["lease_token"], keep_pending=keep_pending,
                         frame_stats=frame_stats, reserve_slots=reserve_slots) as frames:
            yield frames
        return
    capture = cv2.VideoCapture(str(source_path(run["source_storage_key"])))
    try:
        if not capture.isOpened():
            raise SourceError("영상 소스를 열 수 없습니다.")
        run["total_frames"] = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = capture.get(cv2.CAP_PROP_FPS)
        run["source_fps"] = fps if math.isfinite(fps) and fps > 0 else None
        yield capture_frames(capture)
    finally:
        capture.release()


def capture_frames(capture):
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        fps = 30
    index = 0
    started = time.monotonic()
    first_pts = None
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        # 영상 첫 장의 0은 정상적인 시작 시각이다. 이후에도 0이거나 시각이 유효하지 않으면
        # 프레임 번호와 FPS로 위치를 복구해 처리 속도가 영상 시간에 섞이지 않게 한다.
        pts = capture.get(cv2.CAP_PROP_POS_MSEC)
        if not math.isfinite(pts) or pts < 0 or (index and pts == 0):
            pts = index * 1000 / fps
        if first_pts is None:
            first_pts = pts
        # 파일을 카메라 입력처럼 재생할 때 원본 영상 시간에 맞춰 프레임을 보낸다.
        if STOP.wait(max(0, started + (pts - first_pts) / 1000 - time.monotonic())):
            return
        yield frame, pts
        index += 1


class RtspMediaClock:
    """추론에 영상 시각을 사용하고 실시간 대기열의 경과 시간은 별도로 계산한다."""

    def __init__(self, fps):
        self.period = 1000 / fps if math.isfinite(fps) and 0 < fps <= 240 else None
        self.origin = None
        self.last = None

    def timestamp(self, ticks, position, received):
        pts = ticks * self.period if self.period is not None and math.isfinite(ticks) else position
        if not math.isfinite(pts) or pts < 0:
            pts = None
        if self.last is None:
            self.origin = received - pts if pts is not None else None
            self.last = received
        else:
            fallback = self.last + self.period if self.period is not None else max(received, self.last)
            if self.origin is None and pts is not None:
                self.origin = fallback - pts
            timestamp = self.origin + pts if self.origin is not None and pts is not None else fallback
            self.last = timestamp if timestamp > self.last + 1e-3 else fallback
        return self.last


# RAW YUV 헤더에 저장된 색 공간과 범위로 BGR을 복원해 검출기에 기존과 같은 픽셀을 전달한다.
def decode_planar_frame(data, width, height):
    colorspace, color_range = PLANAR_HEADER.unpack_from(data)
    pixels = np.frombuffer(data, dtype=np.uint8, offset=PLANAR_HEADER.size).reshape(height * 3 // 2, width)
    # 읽기 전용 수신 버퍼를 BGR 변환이 끝날 때까지 공유한다. FHD 한 장당
    # 약 3 MiB의 YUV 복사를 피하고, 반환되는 BGR 배열은 수신 버퍼와 독립적이다.
    image = av.VideoFrame.from_numpy_buffer(pixels, format=PLANAR_FORMAT)
    image.colorspace, image.color_range = colorspace, color_range
    return image.to_ndarray(format="bgr24")


# 수신 스레드가 원본 순서로 넣고 분석 스레드가 꺼내는 유한 대기열이다.
class RtspFrameBacklog:
    def __init__(self, maxsize, interval):
        self.maxsize = maxsize
        self.interval = interval
        self.pending = deque()
        self.ready = Condition()
        self.generation = None
        self.reservation = None
        # 진행 중인 연속 확인에 한해 일반 보관 범위에 최대 1초를 더 허용한다.
        self.reservation_limit = maxsize * interval + 1.

    def reserve(self, generation, last_pts, slots):
        # 수신 스레드에서는 추적기 상태에 접근하지 않고 연결 세대와 종료 시각만 읽는다.
        with self.ready:
            self.reservation = None
            if slots and last_pts is not None:
                # interval은 초, RTSP 헤더의 pts는 밀리초다. 반 슬롯의 여유는
                # 카메라 프레임 시각이 분석 경계와 조금 어긋날 때 마지막 표본을 포함한다.
                end = last_pts + (min(slots, self.maxsize) + .5) * self.interval * 1000
                self.reservation = (generation, end)

    def reserved(self, generation, pts):
        window = self.reservation
        return window is not None and window[0] == generation and pts <= window[1]

    def append(self, item, protection=None):
        # 반환값은 연결 교체로 비운 장수, 용량 초과로 버린 표본의 시각,
        # 가장 오래된 표본의 보존 여부다. 새로 도착한 표본도 폐기 대상이 될 수 있다.
        _, _, _, generation = item
        overflow_pts = None
        preserved_oldest = False
        with self.ready:
            replaced = 0
            # 재연결 시 이전 연결의 대기 프레임을 폐기해 서로 다른 영상 세대가 섞이지 않게 한다.
            if generation != self.generation:
                replaced = len(self.pending)
                self.pending.clear()
                self.generation = generation
                self.reservation = None
            if len(self.pending) == self.maxsize:
                drop_index = 0
                # 새 프레임을 넣을 공간이 없으면 우선 보호 구간 밖이거나 보관 시간이 지난 프레임을 찾는다.
                if self.reservation is not None or (protection is not None and protection[0] == generation):
                    protected_until = protection[1] if protection and protection[0] == generation else -math.inf
                    for index, (_, pts, arrived, _) in enumerate(self.pending):
                        if self.reserved(generation, pts) and item[2] - arrived <= self.reservation_limit:
                            continue
                        if pts > protected_until or item[2] - arrived > self.maxsize * self.interval:
                            drop_index = index
                            break
                    else:
                        # 기존 프레임이 모두 보호 대상이면 보호 범위 밖의 신규 프레임을 버린다.
                        if item[1] > protected_until:
                            return replaced, item[1], True
                preserved_oldest = drop_index != 0
                overflow_pts = self.pending[drop_index][1]
                del self.pending[drop_index]
            self.pending.append(item)
            self.ready.notify()
        return replaced, overflow_pts, preserved_oldest

    def pop(self, timeout=0):
        with self.ready:
            if not self.ready.wait_for(lambda: self.pending, timeout):
                raise Empty
            return self.pending.popleft()

    def peek(self):
        with self.ready:
            return self.pending[0] if self.pending else None


def _reacquire_slots(tracks):
    # 확정된 사람이 처음 미관측된 직후에만 한 번 더 확인한다. 추가 폐기로
    # 관절 이력이 끊기는 것을 막되, 장기 이탈 중에는 예약을 반복하지 않는다.
    return int(any(not track.get("observed", True) and track.get("missing_frames") == 1
                   for track in tracks))


@contextmanager
def rtsp_frames(api, path, lease, *, keep_pending=None, frame_stats=None, reserve_slots=None):
    # 일시적인 추론 지연은 짧은 대기열로 흡수하고, 오래 밀리면 실시간으로 복귀한다.
    max_wait = 1 / ANALYSIS_FPS
    history_size = 5
    latest = RtspFrameBacklog(history_size, max_wait)
    protection = None
    stopped = Event()
    stats = frame_stats if frame_stats is not None else {}
    stats.update(received=0, received_bytes=0, planar_frames=0, overflow_dropped=0,
                 stale_dropped=0, stale_kept_continuity=0, overflow_kept_oldest=0, replaced_connection=0)

    def read():
        headers = {"Authorization": f"Bearer {api.token}", "X-CCTV-Lease": lease,
                   PLANAR_HEADER_NAME: PLANAR_FORMAT}
        while not stopped.is_set() and not STOP.is_set():
            try:
                with requests.get(api.url + "/internal/v1" + path + "/frames", headers=headers,
                                  stream=True, timeout=(5, 4), allow_redirects=False) as response:
                    if response.status_code in (404, 409):
                        stopped.set()
                        return
                    if response.status_code != 200:
                        raise WorkerError(path + "/frames", response.status_code)
                    while not stopped.is_set() and not STOP.is_set():
                        header = response.raw.read(HEADER.size)
                        if len(header) != HEADER.size:
                            break
                        size, generation, pts, width, height = HEADER.unpack(header)
                        # 길이 0은 공유 수신기가 새 표본을 기다리는 동안 보내는 연결 유지 신호다.
                        # 실제 프레임을 받은 횟수나 대기열에 넣을 표본으로 세지 않는다.
                        if not size:
                            continue
                        # 요청에서 YUV를 허용해도 원본에 따라 BGR이 올 수 있다. 가로·세로로 계산한
                        # 두 형식의 길이와 모두 다르면 경계를 신뢰할 수 없어 스트림을 다시 연다.
                        planar = size == planar_payload_size(width, height)
                        if (not width or not height or width * height > MAX_PIXELS or not math.isfinite(pts)
                                or (not planar and size != width * height * 3)):
                            break
                        data = response.raw.read(size)
                        if len(data) != size:
                            break
                        # YUV는 수신 즉시 변환하지 않는다. 대기열에서 살아남아 추론할 프레임만 소비 스레드에서 변환한다.
                        frame = ((data, width, height) if planar else
                                 np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3))
                        item = (frame, pts, time.monotonic(), generation)
                        stats["received"] += 1
                        stats["received_bytes"] += size
                        stats["planar_frames"] += int(planar)
                        replaced, overflow_pts, preserved_oldest = latest.append(item, protection)
                        # 세대 교체로 비운 장수와 대기열 용량 때문에 버린 장수를 나눠 센다.
                        # overflow_kept_oldest는 폐기할 때 맨 앞 표본을 살린 경우라 누락 수에 다시 더하지 않는다.
                        stats["replaced_connection"] += replaced
                        stats["overflow_dropped"] += overflow_pts is not None
                        stats["overflow_kept_oldest"] += preserved_oldest
                        # 다음 응답을 읽는 동안 폐기되거나 소비된 FHD 입력을 붙들지 않는다.
                        del item, frame, data
            except (requests.RequestException, WorkerError, HTTPError, OSError):
                pass
            stopped.wait(1)

    def consume():
        nonlocal protection
        generation = None
        last_pts = None
        timeout_rescue = None
        while not stopped.is_set() and not STOP.is_set():
            # 추적 상태는 분석 스레드만 읽는다. 직전 프레임 분석이 끝나면 보호 종료 시각과
            # 연결 세대를 한 쌍으로 수신 스레드에 전달한다.
            next_protection = None
            if last_pts is not None and keep_pending is not None:
                for step in range(history_size, 0, -1):
                    when = last_pts + 1000 * max_wait * step
                    if keep_pending(when / 1000):
                        next_protection = (generation, when + 0.5 * 1000 * max_wait)
                        break
            protection = next_protection
            if reserve_slots is not None:
                latest.reserve(generation, last_pts, reserve_slots())
            try:
                frame, pts, received, current = latest.pop(timeout=1)
                # 뒤에 더 최근 표본이 있을 때만 교체한다. 마지막 한 장까지 폐기하면
                # 송출이 잠시 멈춘 동안 판단에 쓸 수 있는 관측도 함께 사라진다.
                while (following := latest.peek()) is not None:
                    same_connection = current == generation
                    transfer_pending = same_connection and keep_pending is not None and keep_pending(pts / 1000)
                    # 같은 연결은 짧은 추론 지연을 흡수하고, 확인 중인 상품 이동은 대기열 전체 범위까지 허용한다.
                    # 폐기 여부는 수신 후 실제 경과 시간으로 판단한다.
                    wait_slots = history_size if transfer_pending else 3 if same_connection else 1
                    now = time.monotonic()
                    age = now - received
                    if same_connection and latest.reserved(current, pts) and age <= latest.reservation_limit:
                        break
                    if age <= wait_slots * max_wait:
                        break
                    # 시간을 넘긴 표본도 다음 장과 한 슬롯 정도 차이라면 연속 동작을 복원할 수 있다.
                    # 아래에서는 영상 시각 차이로 연속성을 보고, 수신 뒤 경과 시간으로 보관 한도를 검사한다.
                    next_pts, next_received, next_generation = following[1:]
                    if (same_connection and next_generation == current
                            and 0 < next_pts - pts <= 1500 * max_wait
                            and age <= (history_size + 1) * max_wait):
                        next_protected = keep_pending is not None and keep_pending(next_pts / 1000)
                        next_limit = history_size if next_protected else 3
                        gap = (pts - last_pts) / (1000 * max_wait)
                        # 보통은 한 슬롯이 이미 빠졌을 때만 추가 공백을 막고, 반복 정체에서는 양보한다.
                        can_bridge = (1.5 <= gap <= 2.5 and now - next_received > next_limit * max_wait
                                      and (timeout_rescue is None or pts - timeout_rescue >= 1000))
                        if transfer_pending or can_bridge:
                            timeout_rescue = pts
                            stats["stale_kept_continuity"] += 1
                            break
                    try:
                        frame, pts, received, current = latest.pop()
                        # 더 최근 표본을 실제로 꺼낸 경우에만 방금 대체한 한 장을 시간 초과로 기록한다.
                        stats["stale_dropped"] += 1
                    except Empty:
                        break
            except Empty:
                yield None, None
                continue
            # 첫 새 세대 프레임을 넘기기 전에 상태 초기화를 알린다. 타임아웃 신호에는 영상 시각이 없다.
            if generation is not None and current != generation:
                timeout_rescue = None
                yield None, pts
            generation = current
            # peek로 빌린 다음 프레임은 대기열이 소유한다.
            following = None
            if isinstance(frame, tuple):
                frame = decode_planar_frame(*frame)
            last_pts = pts
            yield frame, pts
            del frame

    reader = Thread(target=read, daemon=True)
    reader.start()
    try:
        yield consume()
    finally:
        stopped.set()
        reader.join(timeout=6)


def webcam_frames(camera_id):
    path = frame_path(camera_id, "webcam.jpg")
    last_stamp = 0
    started = time.monotonic()
    last_frame = started
    while not STOP.is_set() and time.monotonic() - last_frame < 25:
        try:
            with path.open("rb") as image:
                # 브라우저가 사진을 교체하는 도중에도 지금 연 파일과 그 수정 시각이 일치해야 한다.
                # 이전에 읽은 사진이나 지난 연결이 남긴 오래된 사진은 새 관측으로 세지 않는다.
                stat = os.fstat(image.fileno())
                if stat.st_mtime_ns != last_stamp and time.time() - stat.st_mtime < 10:
                    last_stamp = stat.st_mtime_ns
                    frame = cv2.imdecode(np.frombuffer(image.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        last_frame = time.monotonic()
                        yield frame, (last_frame - started) * 1000
                        continue
        except FileNotFoundError:
            pass
        time.sleep(0.08)
    if not STOP.is_set():
        raise SourceError("브라우저에서 웹캠 프레임을 받지 못했습니다.")


def snapshot_preview(frame):
    height, width = frame.shape[:2]
    scale = min(1, 640 / width, 480 / height)
    if scale >= 1:
        return frame
    return cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))


def publish_snapshot(api, path, lease, run_id, frame, tracks, keypoints, predictions,
                     objects, suspects, frame_count, pts, fps, scene, file_source, diagnostics,
                     article_suspects=(), deferred_smoking=(), source_shape=None):
    # RTSP는 전송 전에 이미지를 줄여도 검출 좌표는 원본 픽셀 단위로 남아 있다.
    # 원본 크기로 나누어 두면 관제 화면이 타일 크기에 맞게 좌표를 다시 그릴 수 있다.
    height, width = source_shape if source_shape is not None else frame.shape[:2]

    def box(item):
        x1, y1, x2, y2 = item["bbox"]
        return [x1 / width, y1 / height, x2 / width, y2 / height]

    people = []
    for track in tracks:
        tid = track["track_id"]
        label, score = predictions.get(tid, (None, None))
        progress = diagnostics["buffers"].get(tid)
        if progress and progress["state"] == "uncertain":
            # 정상 후보도 표시 기준 미달이면 확정된 정상 결과로 표시하지 않는다.
            label, score = None, None
        if tid in deferred_smoking:
            label, score = None, None
        # 규칙으로 표시한 도난은 모델 점수를 비워 둔다. 원래 예측은 model_result에
        # 그대로 남겨 관제 화면의 최종 표시와 모델 단독 결과를 비교할 수 있다.
        if tid in article_suspects or (tid in suspects and not label):
            label, score = 6, None
        points = keypoints.get(tid)
        if points is None:
            points = ()
        people.append({
            "id": tid, "box": box(track), "label": label, "score": score,
            "model_result": predictions.get(tid),
            "observed": track.get("observed", True), "missing_frames": track.get("missing_frames", 0),
            "method": "rule" if tid in article_suspects or (tid in suspects and score is None) else "model",
            "buffer": progress,
            "smoking_deferred": tid in deferred_smoking,
            "points": [[float(x) / width, float(y) / height, float(conf)] for x, y, conf in points],
        })
    # time_ms는 영상에서 동작이 일어난 위치이고 updated_at_ms는 상태를 만든 시각이다.
    # 전자는 파일 재생과 관절을 맞출 때, 후자는 화면 갱신 지연을 판단할 때 쓴다.
    snapshot = {
        "run_id": run_id, "frame_count": frame_count, "time_ms": round(pts),
        "fps": round(fps, 1), "people": people, "scene": scene,
        "objects": [{"class_id": item["cls"], "box": box(item)} for item in objects],
        "width": width, "height": height, "updated_at_ms": round(time.time() * 1000),
        **{key: value for key, value in diagnostics.items() if key != "buffers"},
    }
    ok, image = cv2.imencode(".jpg", snapshot_preview(frame), [cv2.IMWRITE_JPEG_QUALITY, 72])
    if ok:
        snapshot["image"] = base64.b64encode(image.tobytes()).decode("ascii")
    api.request("POST", path + "/snapshot", {**lease, "snapshot": snapshot, "timeline": file_source})


class LiveSnapshotPublisher:
    """RTSP 추론을 막지 않도록 대기 중인 미리보기 중 최신 결과만 전송한다."""

    def __init__(self, api):
        self.api = WorkerClient(api.url, api.token)
        self.pending = Queue(maxsize=1)
        self.stopped = Event()
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()

    def submit(self, send):
        # 이 큐에는 관제 화면을 갱신할 콜백만 넣는다. 사건 등록은 analyze에서
        # 직접 처리하므로 화면이 밀려 이전 콜백을 빼더라도 사건 저장 요청은 남는다.
        try:
            self.pending.get_nowait()
        except Empty:
            pass
        self.pending.put_nowait(send)

    def run(self):
        try:
            while not self.stopped.is_set():
                try:
                    send = self.pending.get(timeout=.25)
                except Empty:
                    continue
                try:
                    send(self.api)
                except WorkerError as error:
                    if error.status == 409:
                        break
                except requests.RequestException:
                    continue
                finally:
                    # 전송을 끝낸 콜백에 원본 프레임이 묶인 채 다음 추론을 기다리지 않게 한다.
                    del send
        finally:
            self.api.session.close()

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=16)


@torch.inference_mode()
def analyze(api, camera_id, threshold, job=None):
    settings = {
        "resolution": 480, "detection_interval": 1, "detection_confidence": 0.4,
        "max_age": 30, "event_threshold": 0.9, **(job.get("settings", {}) if job else {}),
    }
    behavior_model = normalize_behavior_model(settings.pop("behavior_model", "behavior"))
    pose_model = settings.pop("pose_model", "human_pose")
    paths, ids = verified_models(api, behavior_model, pose_model)
    article_path = local_article_model() if behavior_model != "behavior_rgb" else None
    bag_path = BAG_MODEL_PATH
    use_bag = article_path is not None and pose_model == "human_pose_m" and bag_path.is_file()
    auxiliary_models = {"article": checkpoint_digest(article_path),
                        "bag": checkpoint_digest(bag_path) if use_bag else None}
    article_config = {"article_rule_version": ARTICLE_RULE_VERSION} if article_path else {}
    claim = {"job_id": job["id"], "claim_token": job["claim_token"]} if job else {}
    run = api.request("POST", "/runs", {
        **claim, **settings, **article_config, "camera_id": str(camera_id), "worker_id": "video-worker",
        "models": ids, "rule_version": RULE_VERSION, "behavior_threshold": threshold,
    })
    path = f"/runs/{run['id']}"
    lease = {"lease_token": run["lease_token"]}
    file_source = run["source_type"] in {"file", "sample"}
    status = "failed"
    count = 0
    frame_count = 0
    publisher = None
    recorder = None
    pose_models = ExitStack()
    error_code = "model_load_failed"
    try:
        api.request("POST", path + "/snapshot", {**lease, "snapshot": {
            "phase": "loading", "people": [], "objects": [], "frame_count": 0,
            "pose_model": pose_model, "behavior_model": behavior_model,
            "inference_count": 0, "pose_count": 0, "fps": 0,
            "updated_at_ms": round(time.time() * 1000),
        }})
        rtsp_source = run["source_type"] == "rtsp"
        metal_requested = rtsp_source and os.getenv("CCTV_RTSP_YOLO_DEVICE", "").strip().lower() == "mps"
        metal = metal_requested and platform.system() == "Darwin" and torch.backends.mps.is_available()
        if metal_requested and not metal:
            print("Metal 추론을 사용할 수 없어 기존 YOLO 장치로 시작합니다.", flush=True)

        # 기본 Metal 포즈 정밀도는 FP32다. FP16 전환과 여러 프레임 배치는 각각 별도 설정으로 켠다.
        pose_fp16 = metal and os.getenv("CCTV_RTSP_POSE_FP16") == "1"
        create_pose = partial(load_yolo_detector, HumanDetector, paths["pose"], ids["pose"], metal=metal,
                              metal_fp16=pose_fp16,
                              conf_threshold=settings["detection_confidence"], imgsz=settings["resolution"])
        batch_enabled = metal and os.getenv("CCTV_RTSP_POSE_BATCH") == "1"
        pose_batch = (pose_models.enter_context(pose_batches.acquire(
            ("mps", paths["pose"], ids["pose"], pose_fp16), create_pose))
                      if batch_enabled else None)
        pose = pose_batch.detector if pose_batch else create_pose()
        # Metal 단일 프레임은 전처리와 후처리를 겹치는 경로를 쓴다. 배치가 켜져 있으면 배치 실행기에 위임한다.
        detect_pose = pose.detect_live if metal else pose.detect
        if pose_batch:
            detect_pose = partial(pose_batch.detect, confidence=settings["detection_confidence"],
                                  resolution=settings["resolution"])
        detector = load_yolo_detector(ObjectDetector, paths["object"], ids["object"], metal=metal,
                                      conf_threshold=.25, imgsz=settings["resolution"])
        rgb = RgbBehaviorClassifier(paths["behavior"]) if behavior_model == "behavior_rgb" else None
        article_detector = (load_yolo_detector(ArticleDetector, article_path, auxiliary_models["article"],
                                               metal=metal) if article_path else None)
        bag_detector = (load_yolo_detector(BagDetector, bag_path, auxiliary_models["bag"], metal=metal)
                        if use_bag else None)
        bag_transfer = BagTransferTracker(recover_compressed=rtsp_source) if bag_detector else None
        bag_suspects = set()
        if rtsp_source and isinstance(api, WorkerClient):
            publisher = LiveSnapshotPublisher(api)
        if not file_source and isinstance(api, WorkerClient):
            def publish_clip(event_id, clip, duration):
                api.upload_clip(f"{path}/events/{event_id}/clip", lease["lease_token"], clip, duration)

            def copy_clip(timestamp):
                return api.copy_clip(path, lease["lease_token"], timestamp)

            recorder = LiveEventClips(publish_clip, copy_clip=copy_clip if rtsp_source else None)
        extended_article_tracking = rtsp_source or pose_model == "human_pose_m"
        article_tracker = ArticleTracker(
            pocket_recovery=True, continuous_carry=extended_article_tracking,
            strict_concealment=pose_model == "human_pose_m", recover_compressed=rtsp_source,
            include_conventional=True,
        )
        smoking_motion = SmokingMotionEvidence() if rtsp_source else None
        pocket_motion = RepeatedPocketMotion() if rtsp_source and article_detector else None
        article_suspects = set()
        smoking_gate = ArticleSmokingGate()
        deferred_smoking = set()
        article_trace = None
        behavior = None if rgb else create_behavior_buffer(
            paths["behavior"], ids["behavior"], metal=metal, abn_conf_thr=threshold, max_missing=settings["max_age"],
            theft_confirmation_threshold=max(.90, threshold, settings["event_threshold"]),
            verify_live_vandalism=rtsp_source,
            retry_missed_stride=rtsp_source and os.getenv("CCTV_RTSP_RETRY_BEHAVIOR") == "1",
            fast_theft_confirmation=rtsp_source,
            # 최대 2초 분량의 미분석 슬롯만 허용한다. 실제 가림과 재연결은 별도 초기화한다.
            max_source_gap_seconds=2. if rtsp_source else 0.,
        )
        scene = None
        predictions = {}
        objects = []
        last_object_detection_pts = -math.inf
        object_reference = None
        frame_stats = {} if rtsp_source else None
        suspects = set()
        last_frame_pts = -math.inf
        pose_count = 0
        tracks, keypoints = [], {}
        reuse_appearance = rtsp_source and pose.device == "mps"
        tracker_options = {
            "max_age": settings["max_age"],
            "reuse_appearance": reuse_appearance,
            "live_continuity": rtsp_source,
            # 실시간 연결이 지속돼도 한 사람의 외형 비교 기록이 끝없이 늘지 않게 한다.
            "max_appearance_samples": None if file_source else 256,
        }
        tracker = create_human_tracker(metal=metal, **tracker_options)
        rule = TheftMonitor(confirm_on_loss=not rtsp_source)
        if not pose.is_pose or detector.names != {0: "stand", 1: "pos"}:
            raise RuntimeError("등록된 모델의 분류 구성이 올바르지 않습니다.")
        error_code = "inference_failed"
        if rtsp_source:
            tracker.warmup_live()
            warmup = np.zeros((360, 640, 3), dtype=np.uint8)
            if not pose_batch:
                _warm_frame_detector(pose, warmup, metal)
            _warm_frame_detector(detector, warmup, metal)
            # Metal에서는 큰 가방 입력을 먼저 준비해 뒤의 작은 상품 입력들이
            # 유휴 버퍼를 재사용할 수 있게 한다. 다른 장치는 기존 순서를 따른다.
            if metal and bag_detector:
                bag_detector.warmup_live()
            if article_detector:
                article_detector.warmup_live()
            if not metal and bag_detector:
                bag_detector.warmup_live()
            del warmup
            if metal:
                with _metal_load_lock:
                    _release_warmup_memory()

        runtime = {"os": platform.system(), "arch": platform.machine(), "torch": str(torch.__version__),
                   "opencv": cv2.__version__, "ultralytics": version("ultralytics"),
                   "pose_device": str(pose.device),
                   "pose_precision": "fp16" if pose.half else "fp32",
                   "article_precision": ("fp16" if extended_article_tracking and article_detector.device == 0
                                         else "fp32") if article_detector else None}

        def diagnostics():
            classifier = rgb or behavior
            return {
                "phase": "classifying" if classifier.inference_count else "collecting",
                "pose_model": pose_model, "behavior_model": behavior_model,
                "pose_count": pose_count, "inference_count": classifier.inference_count,
                "pose_batch_sizes": pose_batch.statistics() if pose_batch else None,
                "total_frames": run.get("total_frames", 0), "device": str(classifier.device),
                "auxiliary_models": auxiliary_models,
                "runtime": runtime,
                "article_trace": article_trace,
                "cpu_threads": torch.get_num_threads(),
                "reused_appearance_count": tracker.reused_embeddings,
                # 수신량·대기열 초과·시간 만료·연결 교체를 별도 카운터로 노출해 프레임 손실 원인을 확인한다.
                "rtsp_frame_stats": dict(frame_stats) if frame_stats is not None else None,
                "source_fps": run.get("source_fps"),
                "frame_duration_ms": round(1000 * settings["detection_interval"] / run["source_fps"], 3) if run.get("source_fps") else None,
                "buffer_reset_count": behavior.reset_count if behavior else 0,
                "recovered_source_gaps": behavior.recovered_source_gaps if behavior else 0,
                "buffers": {t["track_id"]: behavior.progress(t["track_id"]) for t in tracks} if behavior else {},
                "scene_buffer": {"collected": len(rgb.features), "required": 3} if rgb else None,
                "behavior_threshold": threshold, "event_threshold": settings["event_threshold"],
                "behavior_sample_fps": behavior.sample_fps if behavior else None,
            }
        episodes = EventEpisodes()
        last_heartbeat = started = time.monotonic()
        last_snapshot = 0

        # 주머니·가방 이동 또는 모델의 도난 추가 확인에 필요한 영상 시각의 프레임을 보호한다.
        def keep_transfer_frame(seconds):
            return (article_tracker.waiting_for_pocket_observation(seconds)
                    or (bag_transfer is not None and bag_transfer.waiting_for_bag_observation(seconds))
                    or (behavior is not None and behavior.waiting_for_theft_confirmation(seconds)))

        def transfer_slots():
            # 다음 한 프레임으로 상품·관절·가방 검사를 함께 진행할 수 있다.
            # 각 검사에서 필요한 길이 중 최댓값만큼 같은 시간대를 보호한다.
            return max(article_tracker.pocket_recheck_slots(),
                       _reacquire_slots(tracks),
                       behavior.theft_recheck_slots() if behavior is not None else 0,
                       bag_transfer.initial_link_slots() if bag_transfer is not None else 0,
                       bag_transfer.bag_recheck_slots() if bag_transfer is not None else 0)

        frame_options = {"keep_pending": keep_transfer_frame, "frame_stats": frame_stats,
                         "reserve_slots": transfer_slots} if rtsp_source else {}
        with source_frames(run, camera_id, api, path, lease, **frame_options) as frames:
            for frame, pts in frames:
                if STOP.is_set():
                    status = "stopped"
                    return
                now = time.monotonic()
                if now - last_heartbeat >= 8:
                    api.request("POST", path + "/heartbeat", lease)
                    last_heartbeat = now
                if frame is None:
                    if pts is not None:
                        # 새 연결에서 처음 받은 표본 직전에만 이 경로를 지난다.
                        # 가중치는 재사용해도 이전 사람 ID와 상품 궤적은 이어갈 수 없다.
                        # pts가 없는 일시적인 수신 지연에서는 아래 초기화를 건너뛴다.
                        if recorder:
                            recorder.reset()
                        tracker = HumanTracker(embedder=tracker.tracker.embedder, **tracker_options)
                        if behavior:
                            behavior.reset()
                        if rgb:
                            rgb.features.clear()
                        rule = TheftMonitor(confirm_on_loss=False)
                        article_tracker.reset()
                        if pocket_motion:
                            pocket_motion.reset()
                        if bag_transfer:
                            bag_transfer.reset()
                        bag_suspects.clear()
                        article_suspects.clear()
                        smoking_gate.blocked.clear()
                        if smoking_motion:
                            smoking_motion.reset()
                        deferred_smoking.clear()
                        tracks, keypoints, predictions, objects, suspects, scene = [], {}, {}, [], set(), None
                        last_object_detection_pts = -math.inf
                        object_reference = None
                        episodes.reset()
                    reconnect = {**lease, "snapshot": {
                        **diagnostics(), "phase": "reconnecting", "people": [], "objects": [],
                        "connection_generation_changed": pts is not None,
                        "frame_count": frame_count, "fps": 0, "updated_at_ms": round(time.time() * 1000),
                    }}
                    if publisher:
                        publisher.submit(lambda client, body=reconnect: client.request("POST", path + "/snapshot", body))
                    else:
                        api.request("POST", path + "/snapshot", reconnect)
                    continue
                if recorder:
                    recorder.push(frame, round(pts))
                repeated_pockets = set()
                if frame_count % settings["detection_interval"] == 0:
                    detections = detect_pose(frame)
                    pose_count += 1
                    tracks = tracker.update(detections, frame, source_seconds=pts / 1000)
                    keypoints = match_keypoints(tracks, detections)
                    # 가판대와 결제기는 대체로 고정돼 있어 RTSP 관절·상품 분석과 따로 갱신한다.
                    object_age = pts - last_object_detection_pts
                    if not rtsp_source or object_age >= 650:
                        thumbnail = cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA) if rtsp_source else None
                        refresh_age = 8_000 if objects else 2_000
                        if (thumbnail is None or object_reference is None or object_age >= refresh_age
                                or cv2.absdiff(thumbnail, object_reference).mean() >= 12):
                            objects = detector.detect(frame)
                            last_object_detection_pts = pts
                            object_reference = thumbnail
                    if rgb:
                        scene = rgb.update(frame)
                    else:
                        predictions = behavior.update(tracks, keypoints, source_seconds=pts / 1000, frame=frame)
                    observed_tracks = [t for t in tracks if t.get("observed", True)]
                    suspects = rule.update(observed_tracks, keypoints, objects, source_seconds=pts / 1000, include_lost=True)
                    supported_smoking = smoking_motion.update(observed_tracks, pts / 1000) if smoking_motion else set()
                    if article_detector:
                        seconds = pts / 1000
                        due = article_tracker.needs_frame(seconds)
                        items, pocket_items, recovered_items = [], [], []
                        # 새 영상 슬롯에서만 상품 모델을 실행한다. 확대 추적에서는 기본·근접 영역을 한 번에 검사한다.
                        if due and extended_article_tracking:
                            near_transfer = rtsp_source and bag_transfer is not None
                            items, pocket_items = article_detector.detect_with_compact_views(
                                frame, observed_tracks, near_transfer=near_transfer)
                        elif due:
                            items = article_detector.detect(frame, observed_tracks)
                            pocket_items = article_detector.detect(frame, observed_tracks, compact=True)
                        if due:
                            # 기본 검출에서 놓친 상품이 있으면 직전 실측 상자와 손목 이동으로 근처를 다시 확인한다.
                            estimates = article_tracker.wrist_estimates(observed_tracks, seconds, frame.shape)
                            recovered_items = article_detector.recover_near_wrist(frame, estimates, items + pocket_items)
                        # 손목의 직전 위치로 다시 찾은 상자는 주머니 경로에만 보탠다. 가방 경로는
                        # 두 보기의 직접 검출을 받아 자체 이동 이력으로 가림을 판단한다.
                        detections, views = merge_article_views(items, pocket_items + recovered_items)
                        article = article_tracker.update(observed_tracks, detections, seconds, frame=frame, views=views)
                        if bag_transfer:
                            bag_suspects = bag_transfer.update(observed_tracks, items + pocket_items,
                                                               seconds, frame, bag_detector)
                        # 손목과 연결된 상품 중 이동·가림 검사를 통과한 ID가 raw_suspects다.
                        # 흡연 등 다른 행동 근거와 비교한 뒤 남은 ID를 accepted_suspects에
                        # 기록한다. 두 목록을 비교하면 어느 단계에서 후보가 빠졌는지 알 수 있다.
                        rule_candidates = behavior.rule_candidates(predictions, ARTICLE_ARBITRATION_THRESHOLD)
                        article_suspects = applicable_article_evidence(
                            rule_candidates, set(article) | bag_suspects, observed_tracks,
                            bag_suspects=bag_suspects, supported_smoking=supported_smoking if rtsp_source else None,
                            conventional_active=article_tracker.conventional_active)
                        # 손 동작이 겹칠 때 기존 흡연 점수의 잔류와 새 손·얼굴 관측을 구별해 경보 충돌을 줄인다.
                        deferred_smoking = smoking_gate.update(rule_candidates, article_suspects, observed_tracks,
                                                               behavior.inference_origins, ARTICLE_ARBITRATION_THRESHOLD)
                        if due:
                            article_trace = {
                                "sample_time_ms": round(pts),
                                "trajectory": article_tracker.trace,
                                "regular_detections": len(items), "compact_detections": len(pocket_items),
                                "duplicate_detections": len(items) + len(pocket_items) + len(recovered_items) - len(detections),
                                "pocket_wrist_estimates": len(estimates),
                                "pocket_recovered_detections": len(recovered_items),
                                "bag": bag_transfer.trace if bag_transfer else None,
                                "raw_suspects": sorted(set(article) | bag_suspects)[:32],
                                "accepted_suspects": sorted(article_suspects)[:32],
                            }
                            if pocket_motion:
                                # 직전에도 같은 사람의 모델 도난 후보가 있었을 때만 반복 동작을 찾는다.
                                # 계속 표시 중인 예측 하나가 여러 경보를 만들지 않게 새 주머니 동작을 추가로 요구한다.
                                eligible = {tid for tid, (label, score) in predictions.items()
                                            if label == 6 and score >= max(threshold, settings["event_threshold"])
                                            and (tid, "theft_suspected", "model") in episodes.previous}
                                repeated_pockets = pocket_motion.update(
                                    observed_tracks, items + pocket_items, eligible, seconds)
                                article_trace["repeated_pockets"] = sorted(repeated_pockets)[:32]
                    else:
                        deferred_smoking = set()
                    if smoking_motion:
                        deferred_smoking.update(tid for tid, (label, _) in predictions.items()
                                                if label == 4 and tid not in supported_smoking)
                present = {track["track_id"] for track in tracks if track.get("observed", True)}
                # 모델 경보에는 행동과 사건 기준 중 높은 값을 적용한다. 아래 규칙 경보는
                # 이동 경로 등 별도 근거를 갖기 때문에 점수를 만들어 저장하지 않는다.
                candidates = {
                    (tid, label_en(label).lower().replace("theft", "theft_suspected"), "model"): {
                        "model_score": score, "score_model_role": "behavior",
                    }
                    for tid, (label, score) in predictions.items()
                    if label and tid not in article_suspects and tid not in deferred_smoking
                    and score >= max(threshold, settings["event_threshold"])
                }
                if scene and scene[0] and scene[1] >= max(threshold, settings["event_threshold"]):
                    kind = label_en(scene[0]).lower().replace("theft", "theft_suspected")
                    candidates[(None, kind, "model")] = {"model_score": scene[1], "score_model_role": "behavior"}
                for tid in suspects:
                    candidates[(tid, "theft_suspected", "rule")] = {
                        "rule_code": "stand_pos", "rule_version": RULE_VERSION,
                        "evidence": {"reason": "pos_timeout" if tid in present else "track_lost"},
                    }
                # 두 도난 규칙이 같은 사람을 지목하면 같은 후보 키를 사용한다. 나중에 넣는
                # 상품 경로의 근거가 남고, 가방과 주머니가 겹치면 가방으로 사유를 기록한다.
                for tid in article_suspects:
                    reason = "article_disappeared_inside_bag" if tid in bag_suspects else "article_disappeared_near_hip"
                    candidates[(tid, "theft_suspected", "rule")] = {
                        "rule_code": "article_trajectory", "rule_version": ARTICLE_RULE_VERSION,
                        "evidence": {"reason": reason},
                    }
                bag_episodes = bag_transfer.active if bag_transfer else None
                new_events = episodes.started(candidates, pts, bag_episodes, stand_episodes=rule.theft_episodes,
                                              repeated_pockets=repeated_pockets)
                # 한 프레임에서 여러 사건이 시작돼도 사진은 한 번만 인코딩한다. 사건별로 발급된
                # ID를 모아 같은 시각의 클립과 연결한다.
                jpeg = encode_event_image(frame) if new_events else None
                photo = {"image_jpeg": jpeg} if jpeg is not None else {}
                event_ids = []
                for tid, kind, method in new_events:
                    details = candidates[(tid, kind, method)]
                    stored = api.request("POST", path + "/events", {
                        **lease, **details, **photo, "event_type": kind, "detection_method": method,
                        "track_id": str(tid) if tid is not None else None, "producer_event_key": f"{frame_count}:{tid}:{kind}:{method}",
                        "detected_at": datetime.now(timezone.utc).isoformat(),
                        "source_time_ms": round(pts), "source_frame_index": frame_count,
                    })
                    if recorder:
                        event_ids.append(stored["id"])
                    count += 1
                if recorder:
                    recorder.start(round(pts), event_ids)
                frame_count += 1
                # 추론·사건 사진 처리가 끝난 후 전송 대기열과 마지막 상태에는 축소본만
                # 남긴다. 상자와 관절의 정규화 기준은 원본 영상의 크기다.
                source_shape = frame.shape[:2]
                if rtsp_source:
                    frame = snapshot_preview(frame)
                # 파일의 타임라인은 실제 분석 간격에 맞춘다. 실시간 화면은 게시 간격을 별도로
                # 제한하므로 스냅샷 수와 추론 횟수는 다를 수 있다.
                publish_due = (frame_count - 1) % settings["detection_interval"] == 0 if file_source else now - last_snapshot >= 0.10
                if publish_due:
                    snapshot = (path, lease, run["id"], frame, tracks, keypoints, predictions, objects,
                                set(suspects), frame_count, pts, frame_count / max(.01, time.monotonic() - started),
                                scene, file_source, diagnostics(), set(article_suspects), set(deferred_smoking),
                                source_shape)
                    if publisher:
                        publisher.submit(lambda client, args=snapshot: publish_snapshot(client, *args))
                    else:
                        publish_snapshot(api, *snapshot)
                    del snapshot
                    last_snapshot = now
                    last_frame_pts = pts
        if STOP.is_set():
            status = "stopped"
            return
        if frame_count == 0:
            raise SourceError("해석 가능한 영상 프레임이 없습니다.")
        if publisher:
            # 진행 중인 미리보기 전송이 완료 상태를 덮어쓰지 않도록 게시자에 중지를 요청하고
            # 종료를 기다린다. 마지막 상태는 대기열을 거치지 않고 직접 보낸다.
            publisher.close()
            publisher = None
        publish_snapshot(api, path, lease, run["id"], frame, tracks, keypoints,
                         predictions, objects, suspects, frame_count, pts,
                         frame_count / max(0.01, time.monotonic() - started), scene, file_source,
                         {**diagnostics(), "phase": "completed"}, article_suspects, deferred_smoking, source_shape)
        status = "completed"
    except SourceError:
        error_code = "source_unavailable"
        raise
    except WorkerError as error:
        if error.status != 409:
            raise
        status = "stopped"
    except KeyboardInterrupt:
        status = "stopped"
        raise
    finally:
        # 미리보기 게시를 중단하고 남은 사건 클립을 처리한 뒤 종료를 보고한다.
        # 먼저 실행을 끝내면 클립 등록이 서버의 실행 상태 검사에서 거절될 수 있다.
        pose_models.close()
        if publisher:
            publisher.close()
        if recorder:
            recorder.close()
        try:
            api.request("POST", path + "/finish", {
                **lease, "status": status, "error_code": error_code if status == "failed" else None,
            })
        except WorkerError as error:
            if error.status != 409:
                raise
    print(f"분석 {run['id']} {status}: {frame_count}프레임, 사건 {count}건", flush=True)


def run_job(args, token, job):
    api = WorkerClient(args.api_url, token)
    try:
        analyze(api, job["camera_id"], job["threshold"], job)
    except Exception as error:
        try:
            # 실행 생성 전에 실패한 경우에도 선점한 작업이 남지 않게 한다. 서버는 이미
            # run_id가 연결된 작업이면 이 요청을 무시하고 실행의 종료 결과를 유지한다.
            api.request("POST", f"/jobs/{job['id']}/fail", {"claim_token": job["claim_token"]})
        except (WorkerError, requests.RequestException):
            pass
        # 연결 주소나 인증 정보가 들어갈 수 있는 외부 라이브러리 오류는 기록하지 않는다.
        detail = str(error) if isinstance(error, (ModelError, SourceError, WorkerError)) else type(error).__name__
        print(f"분석 {job['id']} 실패: {detail}", flush=True)
    finally:
        api.session.close()


def report_presence(url, token):
    # 작업 요청이나 DB 잠금 대기가 워커 연결 신호를 막지 않도록 독립 연결을 사용한다.
    api = WorkerClient(url, token)
    try:
        while not STOP.is_set():
            try:
                api.request("POST", "/worker/heartbeat")
            except (WorkerError, requests.RequestException) as error:
                print(f"분석 워커 연결 실패: {error}", flush=True)
            STOP.wait(3)
    finally:
        api.session.close()


def serve(api, args, token):
    # 웹캠과 RTSP가 실시간 슬롯을 공유한다. 파일 분석은 별도 한 자리를 두므로
    # 네 실시간 슬롯이 모두 사용 중이어도 업로드 영상 한 건을 처리할 수 있다.
    running = {"file": [], "live": []}
    executor = ThreadPoolExecutor(max_workers=1 + args.live_slots)
    presence = Thread(target=report_presence, args=(args.api_url, token), daemon=True)
    presence.start()
    try:
        print("관제실 영상 분석 요청을 기다립니다.", flush=True)
        while not STOP.is_set():
            for kind, limit in (("file", 1), ("live", args.live_slots)):
                running[kind] = [job for job in running[kind] if not job.done()]
                if len(running[kind]) < limit:
                    try:
                        job = api.request("POST", f"/jobs/claim?kind={kind}")
                    except (WorkerError, requests.RequestException) as error:
                        print(f"분석 대기열 연결 실패: {error}", flush=True)
                        break
                    if job:
                        running[kind].append(executor.submit(run_job, args, token, job))
            STOP.wait(0.5)
    finally:
        STOP.set()
        executor.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--camera-id", type=UUID)
    mode.add_argument("--serve", action="store_true", help="관제실의 분석 요청을 처리합니다.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--live-slots", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--threshold", type=float, default=0.90)
    args = parser.parse_args()
    token = os.environ.get("CCTV_WORKER_TOKEN", "")
    if len(token) < 32 or not 0.5 <= args.threshold <= 1:
        parser.error("Set CCTV_WORKER_TOKEN and use a threshold between 0.5 and 1.")
    api = WorkerClient(args.api_url, token)
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    try:
        torch.set_num_threads(min(2, torch.get_num_threads()))
        cv2.setNumThreads(1)
        if args.serve:
            serve(api, args, token)
        else:
            analyze(api, args.camera_id, args.threshold)
    except KeyboardInterrupt:
        pass
    finally:
        api.session.close()


if __name__ == "__main__":
    main()
