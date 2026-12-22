"""로컬 관제 서버와 워커를 함께 실행한다. 웹 빌드와 DB 준비를 확인하고 API 준비 응답을 받은 뒤 분석 워커와 선택적 카카오 발송 워커를
시작한다. 사진용 ngrok 자동 실행을 켜면 서명된 사건 사진만 제공하는 게이트웨이를 함께 운영한다.
"""

import argparse
import os
import secrets
import shutil
import subprocess
import sys
from threading import Thread
import time
from urllib.error import URLError
from urllib.request import urlopen

from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry

from backend.manage import migrate, register_models
from backend.kakao_image_gateway import photo_gateway
from backend.kakao_images import settings as image_settings
from backend.kakao_notify import delivery_link
from backend.samples import ROOT


LOCAL_REDIS_URL = "redis://127.0.0.1:6379/3"
REDIS_CONTAINER = "deu-cctv-redis"
REDIS_CONTAINER_LABEL = "deu-cctv.role=status-cache"


# 프로세스의 기동 여부 대신 실제 Redis 연결과 PING 응답으로 사용 가능 상태를 확인한다.
def redis_ready(url):
    try:
        with Redis.from_url(url, socket_timeout=.3, socket_connect_timeout=.3, retry=Retry(NoBackoff(), 0)) as client:
            return client.ping()
    except (RedisError, ValueError):
        return False


def start_local_redis():
    try:
        if sys.platform == "darwin":
            brew = shutil.which("brew")
            if brew and shutil.which("redis-server"):
                return subprocess.run([brew, "services", "start", "redis"], timeout=20, check=False).returncode == 0
        elif sys.platform == "win32" and (docker := shutil.which("docker")):
            # Windows의 로컬 엔진을 사용한다. 다른 Docker 컨텍스트에 캐시를 생성하지 않는다.
            command = [docker, "--host", "npipe:////./pipe/docker_engine", "container"]
            existing = subprocess.run(
                [*command, "ls", "-a", "--filter", f"name=^/{REDIS_CONTAINER}$",
                 "--filter", f"label={REDIS_CONTAINER_LABEL}", "--format", "{{.Names}}"],
                capture_output=True, text=True, timeout=10, check=False,
            )
            if existing.returncode:
                return False
            # 이름과 프로젝트 라벨을 함께 확인한 기존 컨테이너만 다시 시작한다.
            if existing.stdout.strip() == REDIS_CONTAINER:
                return subprocess.run([*command, "start", REDIS_CONTAINER], timeout=20, check=False).returncode == 0
            print("관제 상태 캐시용 Redis 컨테이너를 준비합니다.", flush=True)
            return subprocess.run(
                [*command, "run", "--detach", "--name", REDIS_CONTAINER, "--label", REDIS_CONTAINER_LABEL,
                 "--publish", "127.0.0.1:6379:6379", "redis:7.4-alpine", "redis-server",
                 "--save", "", "--appendonly", "no"],
                timeout=180, check=False,
            ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        pass
    return False


def configure_status_cache(env, disabled):
    # --no-redis는 부모가 전달한 URL도 자식 프로세스 환경에서 제거한다.
    if disabled:
        env.pop("CCTV_REDIS_URL", None)
        return
    url = env.get("CCTV_REDIS_URL", "").strip()
    if not url and sys.platform in ("darwin", "win32"):
        url = LOCAL_REDIS_URL
    if not url:
        return
    # PING이 일시적으로 실패해도 설정 주소를 API에 전달한다. API가 로컬 스냅샷을
    # 읽다가 Redis 접속을 재시도할 수 있어 카메라 분석을 다시 시작할 필요가 없다.
    env["CCTV_REDIS_URL"] = url
    ready = redis_ready(url)
    # 로컬 기본 포트에 연결할 때만 Redis 서비스의 자동 기동을 시도한다.
    # 응답이 지연되어도 짧게만 기다리고, 이후에는 API의 파일 조회 경로에 맡긴다.
    if not ready and url.startswith("redis://127.0.0.1:6379/") and start_local_redis():
        deadline = time.monotonic() + 5
        while not ready and time.monotonic() < deadline:
            time.sleep(.25)
            ready = redis_ready(url)
    print("Redis 관제 상태 캐시를 연결했습니다." if ready else
          "Redis 연결 대기 중. 관제 상태를 로컬 스냅샷에서 읽습니다.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--live-slots", type=int, choices=range(1, 9), default=3,
                        help="한 워커가 동시에 분석할 실시간 카메라 수")
    parser.add_argument("--no-redis", action="store_true", help="이 실행에서 Redis 관제 상태 캐시를 끔")
    args = parser.parse_args()
    if not (ROOT / "frontend/dist/index.html").is_file():
        parser.error("Build the frontend with npm --prefix frontend run build.")
    migrate()
    register_models()
    # API와 워커는 같은 내부 인증 토큰을 사용해야 한다. 외부에서 지정한 값은 유지하고
    # 값이 없을 때만 이번 실행의 자식 프로세스들이 함께 쓸 토큰을 만든다.
    env = os.environ.copy()
    env.setdefault("CCTV_WORKER_TOKEN", secrets.token_urlsafe(32))
    if len(env["CCTV_WORKER_TOKEN"]) < 32:
        parser.error("CCTV_WORKER_TOKEN must contain at least 32 characters.")
    configure_status_cache(env, args.no_redis)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    address = f"http://127.0.0.1:{args.port}"
    photo_config = image_settings()
    auto_ngrok = env.get("CCTV_KAKAO_NGROK") == "1"
    ngrok = shutil.which("ngrok") if auto_ngrok else None
    if auto_ngrok and (not ngrok or photo_config is None):
        print("사진 게이트웨이 설정을 확인하세요. ngrok 실행 파일, HTTPS 주소와 서명 키가 필요합니다.", flush=True)
        ngrok = None

    def start(*command):
        return subprocess.Popen([sys.executable, "-m", *command], cwd=ROOT, env=env)

    api = start("uvicorn", "backend.api:app", "--host", "127.0.0.1", "--port", str(args.port), "--workers", "1", "--no-access-log")
    worker = None
    notifier = None
    notifier_retry = 0.0
    gateway = None
    tunnel = None
    tunnel_retry = 0.0
    kakao_link = delivery_link()
    if env.get("CCTV_KAKAO_LINK_URL") and not kakao_link:
        print("카카오톡 발송 주소가 올바르지 않아 알림 워커를 시작하지 않습니다.", flush=True)
    try:
        # 서버 프로세스가 떠도 DB 준비가 끝나지 않았을 수 있다. 준비 응답을 받은 뒤
        # 분석·알림 워커를 띄워 시작 직후의 연결 실패와 재시작을 줄인다.
        for _ in range(50):
            if api.poll() is not None:
                raise RuntimeError("Web API exited before startup.")
            try:
                with urlopen(address + "/health/ready", timeout=1):
                    break
            except (URLError, TimeoutError):
                time.sleep(.2)
        else:
            raise RuntimeError("Web API did not become ready.")
        if ngrok:
            # 운영체제가 할당한 전용 포트의 게이트웨이만 공개 대상으로 사용한다.
            gateway = photo_gateway(0, args.port)
            Thread(target=gateway.serve_forever, daemon=True).start()
            print(f"카카오톡 사진 게이트웨이: 127.0.0.1:{gateway.server_port}", flush=True)
            # 터널은 로컬 사진 게이트웨이의 포트만 알면 된다. 카메라 인증 정보와 DB 주소 등
            # CCTV_ 환경 변수를 터널 프로세스가 상속하지 않게 한다.
            ngrok_env = {key: value for key, value in env.items() if not key.startswith("CCTV_")}
        worker_retry = 0.0
        # 분석·알림·터널의 재시작 시각을 따로 관리한다. 한 프로세스의 대기 시간 동안에도
        # 나머지 상태를 확인하고, API가 종료되면 모두 정리한다.
        while api.poll() is None:
            now = time.monotonic()
            if tunnel is not None and tunnel.poll() is not None:
                print(f"사진용 ngrok 종료({tunnel.returncode}). 10초 뒤 다시 시작합니다.", flush=True)
                tunnel, tunnel_retry = None, now + 10
            if gateway and tunnel is None and now >= tunnel_retry:
                target = f"http://127.0.0.1:{gateway.server_port}"
                try:
                    tunnel = subprocess.Popen([ngrok, "http", target, "--url", photo_config[0],
                                               "--inspect=false", "--log", "stdout", "--log-level", "warn"],
                                              cwd=ROOT, env=ngrok_env)
                    print("카카오톡 사진용 ngrok을 시작했습니다.", flush=True)
                except OSError:
                    print("사진용 ngrok을 시작하지 못했습니다. 10초 뒤 다시 시도합니다.", flush=True)
                    tunnel_retry = now + 10
            if worker is not None and worker.poll() is not None:
                print(f"분석 워커 종료({worker.returncode}). 2초 뒤 다시 시작합니다.", flush=True)
                worker, worker_retry = None, now + 2
            if worker is None and now >= worker_retry:
                worker = start("backend.worker", "--serve", "--api-url", address, "--live-slots", str(args.live_slots))
            if notifier is not None and notifier.poll() is not None:
                print(f"카카오톡 워커 종료({notifier.returncode}). 10초 뒤 다시 시작합니다.", flush=True)
                notifier, notifier_retry = None, now + 10
            if kakao_link and notifier is None and now >= notifier_retry:
                notifier = start("backend.kakao_notify", "serve")
            time.sleep(.5)
        raise SystemExit(api.returncode)
    except KeyboardInterrupt:
        pass
    finally:
        # 이번 실행기가 직접 띄운 자식만 종료한다. 외부 서비스로 시작한 Redis는 계속 실행된다.
        for process in (notifier, worker, tunnel, api):
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        if gateway:
            gateway.shutdown()
            gateway.server_close()


if __name__ == "__main__":
    main()
