# 기술 기본 가이드

처음 설치할 때는 [README의 설치 절차](../README.md#설치와-실행)를 따른다. 이 가이드는 설치 후 서버를 다시 열고, 한 대의 영상이 사건으로 기록되는 과정을 확인한 뒤 네 채널로 확장하는 순서로 구성했다.

| 목적 | 먼저 볼 자료 |
| --- | --- |
| 테이블과 외래 키 확인 | [PostgreSQL ER 다이어그램](design/er-diagram.md) |
| 영상 처리 코드 탐색 | [클래스와 역할](design/class-diagram.md) |
| 요청 순서와 실패 지점 확인 | [시퀀스 다이어그램](design/sequence-diagram.md) |
| 고부하 실험 설계와 선택 이유 | [실험 기록과 판단 근거](design/rtsp-experiments.md) |
| 직접 검산하고 테스트 읽기 | [기술 학습 문서](learning-guide.md) |

## 1. 시스템 한눈에 보기

| 구성 요소 | 맡은 일 | 동작 확인 |
| --- | --- | --- |
| React와 Vite | 카메라 등록, 영상·분석 결과 표시, 사건 검토 | `frontend/dist/index.html`과 관제 화면 |
| FastAPI | 세션·권한, 작업과 실행, 공유 RTSP 수신, 사건 저장 | `/health/live`와 `/health/ready` |
| 분석 워커 | 프레임 선택 결과를 받아 인물과 상품을 추적하고 행동·규칙 판정 | `관제실 영상 분석 요청을 기다립니다.` 로그와 타일의 프레임 수 |
| PostgreSQL | 계정, 카메라, 작업, 실행, 모델, 사건과 발송 상태 | `schema_migrations`와 `inference_runs` |
| Redis와 파일 | 최신 통계 요약을 여러 화면에서 재사용하고 전체 스냅샷은 파일로 제공 | Redis 연결 로그와 관제 화면의 갱신 |
| 알림 워커 | 조건을 충족한 발송 요청을 가져와 카카오로 전송 | `notification_deliveries.status` |

웹 경로의 시작점은 [`backend.run_local`](../backend/run_local.py)이다. DB 마이그레이션과 모델 등록 후 API를 열고 준비 상태를 확인한 다음 워커를 시작한다. [`main.py`](../main.py)는 초기 PyQt5 데스크톱 경로다.

## 2. 설치한 환경 다시 실행하기

저장소 루트에서 실행한다. 새 터미널을 열었다면 TCP DB용 `CCTV_DATABASE_URL`을 먼저 설정한다. 누락되거나 예시 사용자명이 그대로 남은 경우 서버에서 DB에 연결할 수 없다. 첫 설치 후나 프런트엔드를 변경한 경우에는 웹을 빌드한다.

**Windows PowerShell**

```powershell
$Py = ".\.venv-web\Scripts\python.exe"
npm.cmd --prefix frontend run build
& $Py -m backend.run_local --port 8000
```

**macOS에서 기존 프로젝트 전용 DB를 사용할 때**

```bash
bash backend/run_local_mac.sh --port 8000
```

[Mac 스크립트](../backend/run_local_mac.sh)는 `.local-db/web.env`와 `.local-db/data/PG_VERSION`을 읽고, 해당 PostgreSQL을 로컬 소켓으로 실행한 뒤 웹을 빌드한다. 기존 환경 파일이 있으면 그 파일에서 지정한 값이 적용된다.

**macOS에서 새로 만든 TCP DB를 사용할 때**

```bash
npm --prefix frontend run build
.venv-web/bin/python -m backend.run_local --port 8000
```

두 번째 터미널에서 [API 생존 상태](http://127.0.0.1:8000/health/live)와 [DB 준비 상태](http://127.0.0.1:8000/health/ready)를 확인한다. 응답의 `status`는 각각 `ok`와 `ready`다. 이어서 워커 시작 로그를 확인한다. 작업이 끝나면 실행한 터미널에서 `Ctrl+C`로 종료한다. 독립적으로 실행한 DB와 Redis 서비스는 계속 실행될 수 있다.

## 3. 한 채널로 저장 경로 확인하기

1. [관제 화면](http://127.0.0.1:8000/)에서 회원가입하고 로그인한다. **모델 설정**에서 포즈와 행동 모델을 확인한다.
2. 사용 권한이 있는 MP4 한 편을 등록한다. 파일은 최대 256 MiB다. 분석이 시작되면 프레임 수가 늘고 사람별 관절 수집 상태가 표시되는지 본다.
3. **사건 기록**에서 사건이 발생했다면 같은 카메라와 실행인지 확인한다. 검출 방법이 `model`이면 점수, `rule`이면 규칙 코드와 근거를 읽는다. 정상 영상에서 사건이 0건일 수도 있다.
4. 파일은 원본 재생 시각에 맞춰 분석 이력을 표시한다. 실시간 카메라는 최신 스냅샷을 갱신한다. RTSP 사건 클립은 별도로 원본 H.264 패킷을 사용해 앞 10초와 뒤 5초 확보를 시도한다. 연결 시점과 키프레임 간격에 따라 실제 길이는 달라진다.
5. IP 카메라는 [허용 주소와 계정 설정](../README.md#rtsp-허용-주소-설정)을 확인하고 등록한다. 실시간 영상은 하나의 수신 연결을 미리보기·분석·녹화에서 공유한다.

## 4. 네 채널 동시 분석

통합 실행기의 기본 실시간 슬롯은 3개다. `--live-slots 4`는 한 워커가 동시에 맡을 웹캠·RTSP 작업 수를 네 개로 늘린다. 파일 분석 슬롯은 별도로 하나다. 카메라 네 대의 등록과 영상 송출은 별도로 준비한다.

```powershell
# Windows PowerShell
$Py = ".\.venv-web\Scripts\python.exe"
& $Py -m backend.run_local --port 8000 --live-slots 4
```

```bash
# Apple Silicon Mac, 기존 프로젝트 전용 DB
export CCTV_RTSP_YOLO_DEVICE=mps
export PYTORCH_ENABLE_MPS_FALLBACK=1
export CCTV_RTSP_POSE_FP16=0
export CCTV_RTSP_POSE_BATCH=0
unset CCTV_MPS_MAX_INFLIGHT CCTV_RTSP_RETRY_BEHAVIOR
bash backend/run_local_mac.sh --port 8000 --live-slots 4
```

위 Mac 설정은 [복원 시험](design/rtsp-experiments.md)의 장치 조건이다. `web.env`에 같은 변수가 있다면 값이 일치하는지 확인한다. TCP DB 환경에서는 마지막 줄을 `.venv-web/bin/python -m backend.run_local --port 8000 --live-slots 4`로 바꾼다.

| 항목 | 확인할 내용 |
| --- | --- |
| 기본 설치 | `yolo11n-pose.pt`, `model/objects.pt`, `train/1_behavior/output/kpt_behavior.pth`가 매니페스트와 일치해야 한다. |
| 시험용 모델 | 포즈 m, 기본 행동 모델, `model/article-occlusion-expanded.pt`, `.local-models/yolo11s-bag.pt`를 사용했다. 포즈 m과 가방 가중치는 별도 준비가 필요하다. |
| 판정 설정 | 포즈 입력 480, 사람 검출 60%, 검출 간격 1, 행동과 모델 사건 90%를 각각 확인한다. |
| 실제 장치 | 상세 스냅샷의 `runtime.pose_device`, `runtime.pose_precision`, `runtime.article_precision`과 `pose_batch_sizes`를 본다. 시험에서는 `mps`, `fp32`, `fp32`, 배치 기록 없음이었다. |
| Redis | Windows와 Mac 통합 실행기는 기본 `redis://127.0.0.1:6379/3`에 연결을 시도한다. Windows는 Docker Desktop, Mac은 Homebrew Redis를 쓸 수 있다. `--no-redis`로 해당 실행에서 끌 수 있다. |

## 5. 증상별 점검 순서

| 증상 | 먼저 확인 | 이어서 볼 곳 |
| --- | --- | --- |
| 로그인 또는 준비 상태가 503 | DB 서비스, 접속 환경 변수, 마이그레이션 | [DB 설정](../backend/db.py)과 [관리 명령](../backend/manage.py) |
| 네 번째 카메라가 대기 중 | `--live-slots 4`, 기존 웹캠 사용량, 워커 로그 | `analysis_jobs.status`와 `inference_runs.status` |
| 미리보기는 보이는데 분석 장수가 적음 | 15 fps 영상과 3 fps 분석 목표를 구분 | `rtsp_frame_stats.received`, `overflow_dropped`, `stale_dropped` |
| 사람이 보였다가 ID가 바뀜 | `observed`, 재연결 세대, 관절 수집량 | `buffer_reset_count`와 `recovered_source_gaps` |
| 손에 든 상품이 경보로 이어지지 않음 | `article_trace`의 검출과 이동, `raw_suspects`, `accepted_suspects` | [후보 충돌 검사](../core/article_tracking.py)와 [새 사건 판정](../backend/worker.py) |
| 경보는 있는데 클립이나 알림이 없음 | 클립 확보 시간, `event_media`, 카카오 계정 연결 | `notification_deliveries`의 상태와 오류 코드 |
| Redis 접속 실패 | 연결 로그와 스냅샷 갱신 확인 | [파일 대체 경로](../backend/latest_status.py) |

상세 스냅샷은 로그인한 계정이 소유한 카메라의 `/api/v1/cameras/snapshots` 응답에서 확인한다. `image_id`에 포함되지 않은 채널에는 요약만 올 수 있다. 원본 화면, 인증 토큰, DB 접속 문자열은 문제 보고서에서 제외한다.
