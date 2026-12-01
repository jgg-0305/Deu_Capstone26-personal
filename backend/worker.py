# 영상 분석 작업을 가져오는 백엔드 워커다. 파일과 실시간 작업 슬롯을 분리하고 가중치 해시를 확인한다. 소스 시각에 따라 인물 추적, 행동
# 추론과 상품 규칙을 실행하며 진행 상태와 사건을 내부 API로 보낸다.
"""저장소의 모델로 등록된 파일과 실시간 영상 소스를 분석한다."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event, Thread
from queue import Empty, Queue
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import version
import hashlib
import json
import math
import os
import platform
import signal
import time
from uuid import UUID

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
from backend.rtsp_protocol import HEADER, MAX_PIXELS
from backend.pose_upload import uploaded_pose_path
from backend.samples import MAX_CLIP_BYTES, ROOT, source_path
from core.detector import HumanDetector, ObjectDetector
from core.article_tracking import ArticleDetector, ArticleSmokingGate, ArticleTracker, SmokingMotionEvidence, applicable_article_evidence
from core.bag_transfer import BagDetector, BagTransferTracker
from core.kpt_behavior_classifier import TrackBehaviorBuffer
from core.labels import label_en
from core.rgb_behavior_classifier import RgbBehaviorClassifier
from core.theft_monitor import TheftMonitor
from core.tracker import HumanTracker
from core.tracking_geometry import match_keypoints

RULE_VERSION = "stand-pos-v1"
ARTICLE_RULE_VERSION = "article-trajectory-v18"
ARTICLE_ARBITRATION_THRESHOLD = 0.5
STOP = Event()


class EventEpisodes:
    """규칙 판정에서 모델 판정으로 짧게 전환되어도 같은 도난 사건을 유지한다."""

    def __init__(self):
        self.previous = set()
        self.theft_seen = {}
        self.reported_bag = {}

    def reset(self):
        self.previous.clear()
        self.theft_seen.clear()
        self.reported_bag.clear()

    def started(self, candidates, source_ms, bag_episodes=None):
        bag_episodes = bag_episodes or {}
        self.reported_bag = {tid: episode for tid, episode in self.reported_bag.items()
                             if bag_episodes.get(tid) == episode}
        self.theft_seen = {tid: seen for tid, seen in self.theft_seen.items()
                           if 0 <= source_ms - seen[0] <= 1000}
        starts = []
        for key in candidates:
            tid, kind, method = key
            if kind != "theft_suspected" or tid is None:
                if key not in self.previous:
                    starts.append(key)
                continue
            seen = self.theft_seen.get(tid)
            starts_episode = key not in self.previous and (seen is None or seen[1] == method)
            bag_episode = bag_episodes.get(tid) if method == "rule" else None
            if bag_episode is not None:
                starts_episode &= self.reported_bag.get(tid) != bag_episode
                self.reported_bag[tid] = bag_episode
            if starts_episode:
                starts.append(key)
            self.theft_seen[tid] = (source_ms, method)
        self.previous = set(candidates)
        return starts


def limit_cpu_threads(predictor):
    """YOLO 초기화가 덮어쓴 CPU 병렬도를 추론 시작 시 복원한다."""
    if predictor.device.type == "cpu" and torch.get_num_threads() > 2:
        torch.set_num_threads(2)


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
def source_frames(run, camera_id, api, path, lease):
    source_type = run["source_type"]
    if source_type == "webcam":
        yield webcam_frames(camera_id)
        return
    if source_type == "rtsp":
        with rtsp_frames(api, path, lease["lease_token"]) as frames:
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


@contextmanager
def rtsp_frames(api, path, lease):
    # API가 공유 수신한 BGR을 읽는다. 느린 추론 때문에 최신 프레임의 수신이 밀리지 않게 한다.
    latest = Queue(maxsize=6)
    stopped = Event()

    def read():
        headers = {"Authorization": f"Bearer {api.token}", "X-CCTV-Lease": lease}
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
                        if not size:
                            continue
                        if size != width * height * 3 or size > MAX_PIXELS * 3 or not math.isfinite(pts):
                            break
                        data = response.raw.read(size)
                        if len(data) != size:
                            break
                        frame = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
                        item = (frame, pts, time.monotonic(), generation)
                        if latest.full():
                            try:
                                latest.get_nowait()
                            except Empty:
                                pass
                        latest.put_nowait(item)
            except (requests.RequestException, WorkerError, HTTPError, OSError):
                pass
            stopped.wait(1)

    def consume():
        generation = None
        while not stopped.is_set() and not STOP.is_set():
            try:
                frame, pts, received, current = latest.get(timeout=1)
                while not latest.empty() and time.monotonic() - received > .5:
                    try:
                        frame, pts, received, current = latest.get_nowait()
                    except Empty:
                        break
            except Empty:
                yield None, None
                continue
            if generation is not None and current != generation:
                yield None, pts
            generation = current
            yield frame, pts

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


def publish_snapshot(api, path, lease, run_id, frame, tracks, keypoints, predictions,
                     objects, suspects, frame_count, pts, fps, scene, file_source, diagnostics,
                     article_suspects=(), deferred_smoking=()):
    height, width = frame.shape[:2]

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
    snapshot = {
        "run_id": run_id, "frame_count": frame_count, "time_ms": round(pts),
        "fps": round(fps, 1), "people": people, "scene": scene,
        "objects": [{"class_id": item["cls"], "box": box(item)} for item in objects],
        "width": width, "height": height, "updated_at_ms": round(time.time() * 1000),
        **{key: value for key, value in diagnostics.items() if key != "buffers"},
    }
    scale = min(1, 640 / width, 480 / height)
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
    ok, image = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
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
    error_code = "model_load_failed"
    try:
        api.request("POST", path + "/snapshot", {**lease, "snapshot": {
            "phase": "loading", "people": [], "objects": [], "frame_count": 0,
            "pose_model": pose_model, "behavior_model": behavior_model,
            "inference_count": 0, "pose_count": 0, "fps": 0,
            "updated_at_ms": round(time.time() * 1000),
        }})
        pose = HumanDetector(paths["pose"], conf_threshold=settings["detection_confidence"],
                             imgsz=settings["resolution"])
        detector = ObjectDetector(paths["object"], conf_threshold=0.25, imgsz=settings["resolution"])
        pose.model.add_callback("on_predict_start", limit_cpu_threads)
        detector.model.add_callback("on_predict_start", limit_cpu_threads)
        rgb = RgbBehaviorClassifier(paths["behavior"]) if behavior_model == "behavior_rgb" else None
        article_detector = ArticleDetector(article_path) if article_path else None
        rtsp_source = run["source_type"] == "rtsp"
        bag_detector = BagDetector(bag_path) if use_bag else None
        bag_transfer = BagTransferTracker(recover_compressed=rtsp_source) if bag_detector else None
        bag_suspects = set()
        article_tracker = ArticleTracker(strict_concealment=pose_model == "human_pose_m")
        if rtsp_source and isinstance(api, WorkerClient):
            publisher = LiveSnapshotPublisher(api)
        if not file_source and isinstance(api, WorkerClient):
            def publish_clip(event_id, clip, duration):
                api.upload_clip(f"{path}/events/{event_id}/clip", lease["lease_token"], clip, duration)

            def copy_clip(timestamp):
                return api.copy_clip(path, lease["lease_token"], timestamp)

            recorder = LiveEventClips(publish_clip, copy_clip=copy_clip if rtsp_source else None)
        extended_article_tracking = rtsp_source or pose_model == "human_pose_m"
        pocket_tracker = ArticleTracker(pocket_recovery=True, continuous_carry=extended_article_tracking,
                                        strict_concealment=pose_model == "human_pose_m", recover_compressed=rtsp_source)
        smoking_motion = SmokingMotionEvidence() if rtsp_source else None
        article_suspects = set()
        smoking_gate = ArticleSmokingGate()
        deferred_smoking = set()
        article_trace = None
        behavior = None if rgb else TrackBehaviorBuffer(
            paths["behavior"], abn_conf_thr=threshold, max_missing=settings["max_age"],
            theft_confirmation_threshold=max(.90, threshold, settings["event_threshold"]),
            verify_live_vandalism=rtsp_source,
        )
        scene = None
        predictions = {}
        objects = []
        last_object_detection_pts = -math.inf
        suspects = set()
        last_frame_pts = -math.inf
        pose_count = 0
        tracks, keypoints = [], {}
        tracker = HumanTracker(max_age=settings["max_age"])
        rule = TheftMonitor()
        if not pose.is_pose or detector.names != {0: "stand", 1: "pos"}:
            raise RuntimeError("등록된 모델의 분류 구성이 올바르지 않습니다.")
        error_code = "inference_failed"
        if rtsp_source:
            tracker.warmup_live()
            warmup = np.zeros((360, 640, 3), dtype=np.uint8)
            pose.detect(warmup)
            detector.detect(warmup)
            if article_detector:
                article_detector.warmup_live()
            if bag_detector:
                bag_detector.warmup_live()

        runtime = {"os": platform.system(), "arch": platform.machine(), "torch": str(torch.__version__),
                   "opencv": cv2.__version__, "ultralytics": version("ultralytics"),
                   "pose_precision": "fp16" if pose.half else "fp32",
                   "article_precision": ("fp16" if extended_article_tracking and article_detector.device == 0
                                         else "fp32") if article_detector else None}

        def diagnostics():
            classifier = rgb or behavior
            return {
                "phase": "classifying" if classifier.inference_count else "collecting",
                "pose_model": pose_model, "behavior_model": behavior_model,
                "pose_count": pose_count, "inference_count": classifier.inference_count,
                "total_frames": run.get("total_frames", 0), "device": str(classifier.device),
                "auxiliary_models": auxiliary_models,
                "runtime": runtime,
                "article_trace": article_trace,
                "cpu_threads": torch.get_num_threads(),
                "source_fps": run.get("source_fps"),
                "frame_duration_ms": round(1000 * settings["detection_interval"] / run["source_fps"], 3) if run.get("source_fps") else None,
                "buffer_reset_count": behavior.reset_count if behavior else 0,
                "buffers": {t["track_id"]: behavior.progress(t["track_id"]) for t in tracks} if behavior else {},
                "scene_buffer": {"collected": len(rgb.features), "required": 3} if rgb else None,
                "behavior_threshold": threshold, "event_threshold": settings["event_threshold"],
                "behavior_sample_fps": behavior.sample_fps if behavior else None,
            }
        episodes = EventEpisodes()
        last_heartbeat = started = time.monotonic()
        last_snapshot = 0
        with source_frames(run, camera_id, api, path, lease) as frames:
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
                        if recorder:
                            recorder.reset()
                        tracker = HumanTracker(max_age=settings["max_age"], embedder=tracker.tracker.embedder)
                        if behavior:
                            behavior.reset()
                        if rgb:
                            rgb.features.clear()
                        rule = TheftMonitor()
                        article_tracker.reset()
                        pocket_tracker.reset()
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
                if frame_count % settings["detection_interval"] == 0:
                    detections = pose.detect(frame)
                    pose_count += 1
                    tracks = tracker.update(detections, frame)
                    keypoints = match_keypoints(tracks, detections)
                    # 가판대와 결제기는 대체로 고정돼 있어 RTSP 관절·상품 분석과 따로 갱신한다.
                    if not rtsp_source or pts - last_object_detection_pts >= 650:
                        objects = detector.detect(frame)
                        last_object_detection_pts = pts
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
                        items, pocket_items = [], []
                        if due and extended_article_tracking:
                            items, pocket_items = article_detector.detect_with_compact_views(frame, observed_tracks)
                        elif due:
                            items = article_detector.detect(frame, observed_tracks)
                            pocket_items = article_detector.detect(frame, observed_tracks, compact=True)
                        article = article_tracker.update(observed_tracks, items, seconds, frame=frame)
                        pocket = pocket_tracker.update(observed_tracks, pocket_items, seconds, frame=frame)
                        if bag_transfer:
                            bag_suspects = bag_transfer.update(observed_tracks, items + pocket_items,
                                                               seconds, frame, bag_detector)
                        rule_candidates = behavior.rule_candidates(predictions, ARTICLE_ARBITRATION_THRESHOLD)
                        article_suspects = applicable_article_evidence(
                            rule_candidates, set(article) | set(pocket) | bag_suspects, observed_tracks)
                        if rtsp_source:
                            article_suspects.difference_update(
                                tid for tid, (label, score) in rule_candidates.items()
                                if label == 4 and score >= .75 and (tid in supported_smoking or tid not in article)
                            )
                        deferred_smoking = smoking_gate.update(rule_candidates, article_suspects, observed_tracks,
                                                               behavior.inference_origins, ARTICLE_ARBITRATION_THRESHOLD)
                        if due:
                            article_trace = {
                                "sample_time_ms": round(pts),
                                "regular": article_tracker.trace, "pocket": pocket_tracker.trace,
                                "bag": bag_transfer.trace if bag_transfer else None,
                                "raw_suspects": sorted(set(article) | set(pocket) | bag_suspects)[:32],
                                "accepted_suspects": sorted(article_suspects)[:32],
                            }
                    else:
                        deferred_smoking = set()
                    if smoking_motion:
                        deferred_smoking.update(tid for tid, (label, _) in predictions.items()
                                                if label == 4 and tid not in supported_smoking)
                present = {track["track_id"] for track in tracks if track.get("observed", True)}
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
                for tid in article_suspects:
                    reason = "article_disappeared_inside_bag" if tid in bag_suspects else "article_disappeared_near_hip"
                    candidates[(tid, "theft_suspected", "rule")] = {
                        "rule_code": "article_trajectory", "rule_version": ARTICLE_RULE_VERSION,
                        "evidence": {"reason": reason},
                    }
                bag_episodes = bag_transfer.active if bag_transfer else None
                new_events = episodes.started(candidates, pts, bag_episodes)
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
                publish_due = (frame_count - 1) % settings["detection_interval"] == 0 if file_source else now - last_snapshot >= 0.10
                if publish_due:
                    snapshot = (path, lease, run["id"], frame, tracks, keypoints, predictions, objects,
                                set(suspects), frame_count, pts, frame_count / max(.01, time.monotonic() - started),
                                scene, file_source, diagnostics(), set(article_suspects), set(deferred_smoking))
                    if publisher:
                        publisher.submit(lambda client, args=snapshot: publish_snapshot(client, *args))
                    else:
                        publish_snapshot(api, *snapshot)
                    last_snapshot = now
                    last_frame_pts = pts
        if STOP.is_set():
            status = "stopped"
            return
        if frame_count == 0:
            raise SourceError("해석 가능한 영상 프레임이 없습니다.")
        if publisher:
            publisher.close()
            publisher = None
        publish_snapshot(api, path, lease, run["id"], frame, tracks, keypoints,
                         predictions, objects, suspects, frame_count, pts,
                         frame_count / max(0.01, time.monotonic() - started), scene, file_source,
                         {**diagnostics(), "phase": "completed"}, article_suspects, deferred_smoking)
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
