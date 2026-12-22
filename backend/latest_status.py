"""관제 화면용 최신 통계만 Redis에 캐시하고 원본 스냅샷은 파일에서 읽는다."""

import json
import logging
import os
from collections import OrderedDict
from contextlib import contextmanager
from threading import Lock
from time import monotonic

from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry

from backend.analysis_media import frame_path, read_snapshot

# 이미지와 상세 진단을 빼고 관제 카드와 통계에 필요한 값만 요약에 담는다.
STATUS_FIELDS = (
    "run_id", "updated_at_ms", "phase", "pose_model", "behavior_model", "frame_count",
    "total_frames", "pose_count", "inference_count", "fps", "source_fps", "scene",
    "scene_buffer", "behavior_sample_fps", "frame_duration_ms",
)
logger = logging.getLogger("uvicorn.error")


def summary(snapshot):
    if snapshot is None:
        return None
    # 허용 목록을 기준으로 새 객체를 만든다. 추후 스냅샷에 진단 항목을 추가해도
    # 모든 카메라의 Redis 값과 관제 응답 크기가 함께 커지지 않게 한다.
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
    # 스냅샷은 같은 경로에서 원자적으로 교체되므로 inode와 수정 시각 등을 함께 비교한다.
    return f"{stat.st_dev}:{stat.st_ino}:{stat.st_mtime_ns}:{stat.st_size}"


def read_statuses(rows, image_ids, cache=None):
    statuses = {}
    pending = {}
    for row in rows:
        camera_id, run_id = row["camera_id"], row["run_id"]
        if run_id is None:
            statuses[camera_id] = None
        elif camera_id in image_ids:
            statuses[camera_id] = (cache.preview(camera_id, run_id) if cache is not None
                                   else read_snapshot(camera_id, run_id))
        else:
            pending[camera_id] = run_id
    if not pending:
        return statuses
    # 이미지를 요청한 채널은 원본을 사용하고, 나머지 채널의 요약만 한꺼번에 조회한다.
    # Redis 장애 직후에는 재접속을 잠시 미루고 파일에서 동일한 요약을 만든다.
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
        self._previews = OrderedDict()
        self._preview_lock = Lock()

    def preview(self, camera_id, run_id):
        # 권한과 최신 실행은 매 요청마다 API에서 확인한다. 동일한 프레임을
        # 여러 관제 화면이 요청할 때만 읽기 전용 JSON 객체를 재사용한다.
        # 원본 이미지는 Redis에 저장하지 않고 프로세스 안에 채널별 한 장만 둔다.
        version = snapshot_version(camera_id)
        if version is None:
            return read_snapshot(camera_id, run_id)
        # 같은 카메라를 다시 실행하면 파일 경로는 같아도 run_id가 달라진다.
        # 같은 실행에서도 파일이 매번 교체되므로 두 값이 모두 맞을 때만 재사용한다.
        with self._preview_lock:
            entry = self._previews.get(camera_id)
            if entry and entry[:2] == (run_id, version):
                self._previews.move_to_end(camera_id)
                return entry[2]

        # 파일 잠금 재시도 중에 다른 채널을 막지 않는다. 읽는 동안 교체된
        # 파일과 실패 응답은 저장하지 않아 다음 요청에서 다시 확인한다.
        snapshot = read_snapshot(camera_id, run_id)
        if snapshot is not None and snapshot_version(camera_id) == version:
            with self._preview_lock:
                self._previews[camera_id] = (run_id, version, snapshot)
                self._previews.move_to_end(camera_id)
                if len(self._previews) > 8:
                    self._previews.popitem(last=False)
        return snapshot

    def read(self, pending):
        versions = {camera_id: snapshot_version(camera_id) for camera_id in pending}
        candidates = [camera_id for camera_id, version in versions.items() if version is not None]
        keys = {camera_id: f"cctv:status:v1:{camera_id}:{pending[camera_id]}"
                for camera_id in candidates}
        found = {}
        failed = False
        if keys:
            try:
                # 카메라와 분석 실행 ID마다 키를 분리하고, 한 번의 요청으로 모든 후보를 읽는다.
                # 키가 있어도 현재 파일 버전과 실행 ID가 일치해야 유효한 캐시로 본다.
                values = self.client.mget(list(keys.values()))
                for camera_id, value in zip(keys, values):
                    if value is not None:
                        version, cached = json.loads(value)
                        if version == versions[camera_id] and cached["run_id"] == str(pending[camera_id]):
                            found[camera_id] = cached
            except (RedisError, ValueError, TypeError, KeyError):
                # 이번 요청에서 아직 못 찾은 채널은 아래 파일 경로에서 채운다.
                # 이후 요청은 retry_at까지 Redis를 건너뛰므로 장애 중에도 화면이 갱신된다.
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
                # 카메라별 캐시 쓰기는 독립적이다. 왕복은 한 번으로 줄이고 사용하지 않는 키는 짧은 TTL로 정리한다.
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
        # 캐시 응답을 기다리느라 관제 화면 폴링이 지연되지 않도록 연결과 읽기에 짧은 제한을 둔다.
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
