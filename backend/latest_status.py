"""관제 화면용 최신 통계만 Redis에 캐시하고 원본 스냅샷은 파일에서 읽는다."""

import json
import logging
import os
from contextlib import contextmanager
from time import monotonic

from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry

from backend.analysis_media import frame_path, read_snapshot

STATUS_FIELDS = (
    "run_id", "updated_at_ms", "phase", "pose_model", "behavior_model", "frame_count",
    "total_frames", "pose_count", "inference_count", "fps", "source_fps", "scene",
    "scene_buffer", "behavior_sample_fps", "frame_duration_ms",
)
logger = logging.getLogger("uvicorn.error")


def summary(snapshot):
    if snapshot is None:
        return None
    result = {name: snapshot[name] for name in STATUS_FIELDS if name in snapshot}
    result["people"] = [
        {name: person[name] for name in ("observed", "label", "score") if name in person}
        for person in snapshot.get("people", [])
    ]
    return result


def snapshot_version(camera_id):
    try:
        stat = frame_path(camera_id, "analysis.json").stat()
    except OSError:
        return None
    return f"{stat.st_dev}:{stat.st_ino}:{stat.st_mtime_ns}:{stat.st_size}"


def read_statuses(rows, image_ids, cache=None):
    statuses = {}
    pending = {}
    for row in rows:
        camera_id, run_id = row["camera_id"], row["run_id"]
        if run_id is None:
            statuses[camera_id] = None
        elif camera_id in image_ids:
            statuses[camera_id] = read_snapshot(camera_id, run_id)
        else:
            pending[camera_id] = run_id
    if not pending:
        return statuses
    if cache is None or monotonic() < cache.retry_at:
        statuses.update((camera_id, summary(read_snapshot(camera_id, run_id)))
                        for camera_id, run_id in pending.items())
    else:
        statuses.update(cache.read(pending))
    return statuses


class LatestStatusCache:
    def __init__(self, client):
        self.client = client
        self.retry_at = 0.0

    def read(self, pending):
        versions = {camera_id: snapshot_version(camera_id) for camera_id in pending}
        candidates = [camera_id for camera_id, version in versions.items() if version is not None]
        keys = {camera_id: f"cctv:status:v1:{camera_id}:{pending[camera_id]}"
                for camera_id in candidates}
        found = {}
        failed = False
        if keys:
            try:
                values = self.client.mget(list(keys.values()))
                for camera_id, value in zip(keys, values):
                    if value is not None:
                        version, cached = json.loads(value)
                        if version == versions[camera_id] and cached["run_id"] == str(pending[camera_id]):
                            found[camera_id] = cached
            except (RedisError, ValueError, TypeError, KeyError):
                failed = True
                self.retry_at = monotonic() + 5

        updates = []
        for camera_id, run_id in pending.items():
            if camera_id in found:
                continue
            state = found[camera_id] = summary(read_snapshot(camera_id, run_id))
            # 파일 교체 중 읽은 값이 이전 파일 버전으로 캐시되지 않도록 확인한다.
            if (not failed and state is not None and camera_id in keys
                    and snapshot_version(camera_id) == versions[camera_id]):
                updates.append((keys[camera_id], json.dumps((versions[camera_id], state))))
        if updates:
            try:
                with self.client.pipeline(transaction=False) as pipeline:
                    for key, value in updates:
                        pipeline.set(key, value, ex=10)
                    pipeline.execute()
            except RedisError:
                self.retry_at = monotonic() + 5
        return found


@contextmanager
def latest_status_cache():
    url = os.getenv("CCTV_REDIS_URL", "").strip()
    if not url:
        yield None
        return
    try:
        client = Redis.from_url(url, socket_timeout=0.05, socket_connect_timeout=0.05,
                                max_connections=16, retry=Retry(NoBackoff(), 0))
    except (RedisError, ValueError):
        logger.warning("Redis 설정을 확인할 수 없어 관제 상태를 로컬 스냅샷에서 읽습니다.")
        yield None
        return
    try:
        yield LatestStatusCache(client)
    finally:
        client.close()
