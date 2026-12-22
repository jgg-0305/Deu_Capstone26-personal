# CCTV 이상 현상 감지 시스템

YOLO11 + DeepSORT + KeypointLSTM 기반 실시간 **이상행동 감지** 시스템입니다.
인물을 감지·추적하며 17관절 키포인트 시퀀스로 **인물(트랙 ID)별** 이상행동을 분류하고, 매장 **가판대·결제기**를 감지해 **도난 의심 규칙**을 적용합니다.

현재 관제 화면은 **React 웹**으로 실행합니다. FastAPI와 분석 워커가 MP4·웹캠·RTSP를 처리하고 사건과 분석 이력을 PostgreSQL에 기록합니다. 초기 **PyQt5 데스크톱 관제**의 소스와 이상행동 자동 녹화 기능은 저장소에 남아 있습니다.

**시작하기** · [처음 설치](#설치와-실행) · [설치 후 다시 실행](#설치-후-다시-실행) · [4채널 설정](docs/technical-guide.md#4-네-채널-동시-분석) · [실험 결과](#4채널-연속-시험)

## 개발 문서

| 알고 싶은 내용 | 문서 |
| --- | --- |
| 실행 순서, 필수 모델, 장애 확인 | [기술 기본 가이드](docs/technical-guide.md) |
| 계정부터 사건과 알림까지 데이터가 연결되는 방식 | [PostgreSQL ER 다이어그램](docs/design/er-diagram.md) |
| RTSP 수신기, 사람·상품 추적기와 판정 객체의 역할 | [클래스 다이어그램](docs/design/class-diagram.md) |
| 카메라 등록, 실시간 분석, 사건 저장, Redis 조회 순서 | [시퀀스 다이어그램](docs/design/sequence-diagram.md) |
| 성능 개선 과정, 어려웠던 점과 복원 버전 선택 근거 | [4채널 실험과 최종 선택](docs/design/rtsp-experiments.md) |
| CSV 검산, 추적 ID, 임곗값, DB와 캐시 실습 | [기술 학습 문서](docs/learning-guide.md) |

[다이어그램 12개 오프라인 열람본](docs/design/cctv-architecture-908fc71.html)을 내려받아 브라우저에서 열면 그림을 확대하거나 전체 인쇄할 수 있습니다.

## 목차

- [파이프라인](#파이프라인)
- [주요 기능](#주요-기능)
- [기술 스택](#기술-스택)
- [프로젝트 구조](#프로젝트-구조)
- [설치와 실행](#설치와-실행)
- [영상 등록과 사건 확인](#영상-등록과-사건-확인)
- [4채널 연속 시험](#4채널-연속-시험)
- [관제 상태 조회와 Redis](#관제-상태-조회와-redis)
- [카메라 여러 대 등록과 추가](#카메라-여러-대-등록과-추가)
- [웹에서 새 카메라 직접 추가](#웹에서-새-카메라-직접-추가)
- [모델 선택과 비교](#모델-선택과-비교)
- [카카오톡 알림](#카카오톡-알림)
- [데이터베이스와 pgAdmin](#데이터베이스와-pgadmin)
- [문제 해결](#문제-해결)
- [학습과 검증](#학습과-검증)

## 파이프라인

```text
MP4 · 웹캠 · RTSP → 분석 워커 → 영상 프레임
                    ↓
YOLO11 Pose → 인물 상자 + 17관절 → DeepSORT → 인물별 track_id와 손목 좌표
                    ↓
├─ 행동 분류 → KeypointLSTM → 인물별 행동·신뢰도
│  └─ HandFusion 가중치 선택 시 손목 주변 RGB 영상과 움직임 특징을 함께 사용
├─ 가판대·결제기 규칙 → objects.pt로 영역 검출 → 가판대 상호작용·결제기 경유 확인
└─ 상품·가방 보조 추적 → 손목 주변에서 상품 검출 → 같은 손에 연결해 이동 추적
   ├─ 골반 근처에서 상품의 가림 판정
   └─ 가방 검출이 활성화된 경우 가방으로 이동한 상품의 가림 판정
                    ↓
모델 결과와 규칙 근거 결합 → 상자·관절·행동 표시 및 도난 의심 판정
                    ↓
FastAPI
├─ React 관제 화면 → 원본 재생·AI 오버레이·사건 조회
├─ 스냅샷 파일 → 미리보기 재사용 · Redis 통계 요약
└─ PostgreSQL → 사건 기록·알림 대기열 → 카카오톡 워커(설정 시)
```

손목 좌표는 YOLO11 Pose의 17관절에서 가져옵니다. **손 영상 융합**은 행동 분류에 손 주변 영상과 움직임을 더하는 모델이고, **손 주변 상품·가방 추적**은 상품의 이동과 가림을 확인해 도난 의심 근거를 만드는 별도 경로입니다. 상품 추적에는 인물별 행동 모델과 상품 가중치가 필요합니다. 가방 추적은 여기에 YOLO11m Pose와 가방 가중치가 모두 있을 때 실행됩니다. 활성화 조건과 파일 경로는 [모델 선택과 비교](#모델-선택과-비교)에 있습니다.

웹 워커의 기본 분석에는 포즈·가판대/결제기 검출·행동 가중치가 필요합니다. 기존 PyQt5는 포즈 가중치만으로 인물 감지·추적과 관절 표시를 지원하며, 이상행동 감지 시 전후 영상과 `recordings.json`을 남기는 경로가 코드에 보존되어 있습니다.

## 주요 기능

| 기능 | 설명 |
| --- | --- |
| **인간 감지 + 포즈** | YOLO11 Pose로 인물 상자와 COCO 17관절을 검출합니다. |
| **다중 객체 추적** | DeepSORT로 인물별 트랙 ID를 유지하고 화면에 구분해 표시합니다. |
| **인물별 이상행동 분류** | KeypointLSTM으로 트랙별 8종 행동을 분류합니다. 기존 PyQt5는 이상행동 인물을 빨간 상자와 `ID:1 \| ASSAULT 92%` 같은 라벨로 표시합니다. |
| **가판대·결제기 감지** | 커스텀 YOLO(`objects.pt`)로 가판대와 결제기 영역을 검출합니다. 데스크톱 화면에는 가판대 주황색·결제기 파란색 표시 옵션이 있습니다. |
| **손 영상 융합** | HandFusion 행동 가중치를 선택하면 손 주변 이미지와 손의 움직임을 관절 시퀀스에 결합합니다. |
| **상품·가방 추적** | 손 주변 상품을 검출해 같은 손에 연결하고, 골반이나 가방 근처의 이동과 가림을 추적합니다. |
| **도난 의심 규칙** | 가판대 상호작용 이후 결제기 경유 여부와 활성화된 상품·가방 보조 추적 결과를 각각 판정 근거로 사용합니다. |
| **이벤트 녹화** | 기존 PyQt5는 이상행동 발생 전후 영상과 발생 시각·행동·신뢰도를 `recordings.json`과 함께 저장합니다. |
| **녹화 기록 메뉴** | 기존 PyQt5의 **녹화 기록** 메뉴에서 녹화 목록을 보고 재생하거나 삭제합니다. |
| **다중 소스 + MDI** | 파일·웹캠·RTSP를 연결합니다. 기존 PyQt5는 독립 영상창의 이동·크기 조절과 영상별 재생바를 지원하고, 웹은 소스를 타일로 배치합니다. |
| **IP 카메라** | RTSP 스트림을 처리하며 연결이 끊기면 다시 연결합니다. |
| **경량화** | 감지 모델(n/s/m), 해상도(384/480/640), 검출 간격을 조정합니다. CUDA에서는 지원 모델에 FP16을 사용하며, 기존 데스크톱 코드에는 Raspberry Pi용 카메라 입력 설정도 있습니다. |
| **웹 관제와 사건 관리** | 회원가입·로그인, 원본·AI 화면 전환, 모델 파일 첨부, 사건 검토·재생·삭제와 저장 공간 정리를 지원합니다. |
| **카카오톡 알림** | 연결한 계정의 **나와의 채팅**으로 사건을 전송합니다. 공개 HTTPS 사진 경로를 설정하면 피드 카드에 사건 사진을 표시합니다. |

이상행동 분류 8종: `정상 / 전도(쓰러짐) / 파손 / 방화 / 흡연 / 유기 / 절도(도난 의심) / 폭행`

## 기술 스택

| 구성 | 기술 | 역할 |
| --- | --- | --- |
| 웹 프런트엔드 | React · JavaScript/JSX · CSS · Vite | 영상 관제, 모델 설정, 사건 조회·재생·삭제 화면 |
| 웹 백엔드 | Python · FastAPI · Uvicorn | 관제 로그인과 세션, 영상·사건 API, 분석 워커 연결 |
| 데이터베이스 | **PostgreSQL** · psycopg 3 | 계정·카메라·대기열·분석 실행·사건·발송 기록 및 SQL 마이그레이션 |
| 관제 상태 캐시 | Redis (선택) | 여러 관제 화면이 읽는 최신 FPS·인원수 등 통계 캐시 |
| DB 관리 도구 | pgAdmin 4 | PostgreSQL 테이블, 관계와 인덱스 조회 |
| 영상 처리와 추론 | OpenCV · Ultralytics YOLO11 · DeepSORT · PyTorch | 포즈 검출, 인물 추적, 행동 분류, 손 주변 상품·가방 추적 |
| 알림 | 카카오 로그인 · 카카오톡 메시지 API | 연결 계정의 나와의 채팅 및 사건 사진 피드 |
| 기존 데스크톱 코드 | PyQt5 | 초기 관제 화면과 로컬 이벤트 녹화 |

## 프로젝트 구조

```text
Deu_Capstone26/
├── frontend/
│   ├── index.html                 # 웹 진입점
│   ├── package.json               # React 의존성과 빌드·테스트 명령
│   ├── vite.config.js             # 웹 개발 서버와 API 프록시
│   └── src/
│       ├── main.jsx               # 로그인, 관제 타일, 사건 기록
│       ├── analysis.jsx           # 원본·AI 모드, 모델 설정, 분석 오버레이
│       ├── analysis-settings.js   # 모델과 실행 설정 복원
│       ├── analysis-timeline.js   # 재생 위치에 맞는 관절 분석 선택
│       ├── storage.jsx            # 저장 용량과 소스 파일 정리
│       └── style.css              # 웹 화면 스타일
├── backend/
│   ├── api.py                      # 관제 화면, 인증, 소스·모델·사건 API
│   ├── worker.py                   # 대기열에서 분석 작업을 받아 실행
│   ├── db.py                       # PostgreSQL 연결
│   ├── manage.py                   # 마이그레이션, 기본 모델과 계정 관리
│   ├── migrations/                 # PostgreSQL 스키마 변경 및 객체 주석
│   ├── behavior_upload.py          # 행동 가중치 검증
│   ├── pose_upload.py              # 등록된 YOLO 포즈 가중치 첨부
│   ├── live.py                     # 웹 미리보기와 내부 프레임 전송
│   ├── rtsp_shared.py              # RTSP 한 연결에서 영상 수신·디코딩·사건 녹화
│   ├── analysis_media.py           # 웹캠 프레임과 분석 결과 저장 경로
│   ├── article_trace.py            # 상품 검출·손 연결·은닉 진단 조회
│   ├── storage.py                  # 저장 공간 집계 및 파일 정리
│   ├── run_local.py                # API와 분석 워커 통합 실행
│   ├── run_local_mac.sh            # 기존 Mac 소켓 DB와 통합 실행기 시작
│   ├── kakao_notify.py             # 카카오톡 알림 대기열 처리
│   ├── kakao_image_gateway.py      # 카카오톡 사건 사진 전용 게이트웨이
│   └── tests/                      # 분석·권한·삭제·알림 테스트
├── core/
│   ├── detector.py                 # YOLO 인물·관절·가판대·결제기 검출
│   ├── tracker.py                  # DeepSORT 추적
│   ├── tracking_geometry.py        # 인물 추적 ID와 관절 연결
│   ├── kpt_behavior_classifier.py # 관절 시퀀스 기반 행동 분류
│   ├── hand_behavior.py            # 손 주변 RGB 영상·움직임 특징 융합
│   ├── rgb_behavior_classifier.py # 장면 단위 RGB 행동 분류
│   ├── theft_monitor.py            # 가판대·결제기 규칙
│   ├── article_tracking.py         # 손 주변 상품 추적
│   ├── bag_transfer.py             # 가방으로의 상품 이동 판정
│   ├── video_thread.py             # 기존 PyQt5 영상 처리 스레드
│   └── recorder.py                 # 기존 PyQt5 이벤트 녹화
├── gui/
│   ├── main_window.py              # 기존 PyQt5 관제 창
│   └── recordings_dialog.py        # 기존 녹화 기록 창
├── main.py                        # 기존 PyQt5 실행 진입점
├── run.bat                        # 기존 Windows 데스크톱 실행
├── model/
│   └── objects.pt                 # 가판대·결제기 가중치
├── yolo11n-pose.pt                 # 기본 포즈 가중치
├── train/
│   ├── 1_behavior/                 # 초기 행동 학습과 output/kpt_behavior.pth
│   ├── 2_keypoint/                 # UniPose 관절 학습
│   ├── 3_stand/                    # 가판대·결제기 학습
│   ├── behavior_repair/            # AI-Hub 기반 재학습과 검증
│   └── behavior_tf/                # TensorFlow 학습과 PyTorch 가중치 변환
└── docs/
    ├── technical-guide.md         # 구성 요소와 실행·점검 순서
    ├── learning-guide.md          # 테스트와 SQL을 이용한 학습 실습
    ├── design/                    # 다이어그램, 모델 매니페스트, 실험 기록
    └── experiments/20261222/      # 복원 후보 순위와 구간별 검산 자료
```

실행 환경에는 `.local-db/`(기존 Mac 로컬 DB), `.local-models/`(첨부·보조 가중치), `.local-videos/`(업로드 영상·분석 파일), `.local-kakao/`(카카오 계정 토큰)이 별도로 생길 수 있습니다.

## 설치와 실행

Python 3.12, PostgreSQL 16 이상, Node.js 22.12 이상을 준비합니다. 모든 셸 명령은 이 저장소의 루트에서 실행합니다. Apple Silicon Mac에서는 ARM64 Python을 사용합니다.

통합 실행기는 PostgreSQL 마이그레이션과 기본 모델 등록을 처리하고, FastAPI가 준비되면 분석 워커를 시작합니다. Windows와 macOS에서는 [Redis 관제 상태 캐시](#관제-상태-조회와-redis)도 자동으로 연결합니다. 워커는 내부 토큰으로 API에 연결하므로 관제 화면에는 회원가입과 로그인으로 접속하면 됩니다.

### Windows PowerShell

1. PostgreSQL 서비스를 시작합니다. 첫 실행이라면 PostgreSQL 관리자 계정으로 `psql -U postgres -d postgres`에 접속하고 아래 명령을 실행합니다. `\password`가 요청하는 비밀번호를 직접 정합니다. 이미 프로젝트 DB가 있다면 기존 계정과 DB를 사용합니다.

   ```sql
   CREATE ROLE cctv_user LOGIN;
   \password cctv_user
   CREATE DATABASE cctv OWNER cctv_user;
   \q
   ```

2. PowerShell에서 의존성을 설치하고 웹 관제를 시작합니다. 아래 PyTorch 설치는 CPU 실행 기준입니다. CUDA로 실행하는 컴퓨터는 해당 환경에 맞는 CUDA 빌드의 PyTorch와 torchvision을 먼저 설치합니다.

   ```powershell
   py -3.12 -m venv .venv-web
   $Py = ".\.venv-web\Scripts\python.exe"
   & $Py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   & $Py -m pip install -r backend/requirements.txt -r backend/requirements-worker.txt
   npm.cmd --prefix frontend ci
   npm.cmd --prefix frontend run build

   $env:CCTV_DATABASE_URL = 'postgresql://cctv_user:DB_PASSWORD@127.0.0.1:5432/cctv'
   & $Py -m backend.run_local --port 8000
   ```


   `DB_PASSWORD`를 앞에서 정한 실제 DB 비밀번호로 바꿉니다. 비밀번호에 `@`, `:` 등 URL 예약 문자가 있으면 URL 인코딩합니다. `psql`이 PATH에 없다면 PostgreSQL 설치 폴더의 `bin`에 있는 `psql.exe`를 사용합니다.



### macOS Terminal

먼저 가상환경과 프런트엔드 의존성을 설치합니다.

```bash
python3.12 -m venv .venv-web
source .venv-web/bin/activate
python -m pip install -r backend/requirements.txt -r backend/requirements-worker.txt
npm --prefix frontend ci
```

**기존 Mac 프로젝트 DB를 이어서 사용하는 경우**에는 아래 명령으로 시작합니다. 저장소에 기존 `.local-db/web.env`와 `.local-db/data`가 있어야 합니다. 스크립트는 해당 PostgreSQL 버전과 Unix 소켓의 포트 번호 `55432`를 사용하고, 웹 빌드와 워커 시작까지 처리합니다.

```bash
bash backend/run_local_mac.sh --port 8000
```

**새 Mac에서 PostgreSQL을 구성하는 경우**에는 설치한 PostgreSQL 서비스를 시작합니다. Homebrew PostgreSQL 18을 쓰는 예시는 아래와 같습니다.

```bash
brew services start postgresql@18
"$(brew --prefix postgresql@18)/bin/psql" -d postgres
```

`psql`에서 Windows 안내의 `CREATE ROLE`, `\password`, `CREATE DATABASE`, `\q`를 차례로 실행합니다. 그런 다음 프로젝트 루트의 터미널에서 다음과 같이 실행합니다.

```bash
source .venv-web/bin/activate
export CCTV_DATABASE_URL='postgresql://cctv_user:DB_PASSWORD@127.0.0.1:5432/cctv'
npm --prefix frontend run build
python -m backend.run_local --port 8000
```

### 첫 로그인

1. [로컬 관제 화면](http://127.0.0.1:8000/)을 열고 회원가입한 계정으로 로그인합니다.
2. 영상을 등록하기 전에 [모델 선택과 비교](#모델-선택과-비교)에서 기본 행동 모델의 등록 상태를 확인합니다.
3. **영상 파일**에서 MP4를 등록하고 타일의 분석 상태와 **사건 기록**을 확인합니다.

작업을 마친 뒤 서버를 종료하려면 실행 터미널에서 `Ctrl+C`를 누릅니다. PostgreSQL은 독립적으로 실행됩니다.

로컬에서 테스트 관리자 `admin / admin`이 필요하면 먼저 실제 DB 접속 설정을 불러옵니다. Windows는 위의 `CCTV_DATABASE_URL`을 사용합니다. 기존 Mac 소켓 환경에서는 `source .local-db/web.env`를 실행합니다.

```powershell
# Windows PowerShell
$env:CCTV_ENABLE_TEST_ADMIN = '1'
& $Py -m backend.manage migrate
& $Py -m backend.manage seed-test-admin
& $Py -m backend.run_local --port 8000
```


```bash
# macOS Terminal
export CCTV_ENABLE_TEST_ADMIN=1
python -m backend.manage migrate
python -m backend.manage seed-test-admin
bash backend/run_local_mac.sh --port 8000
```

### 설치 후 다시 실행

저장소 루트에서 실행합니다. TCP DB를 쓸 때는 새 터미널에서도 `CCTV_DATABASE_URL`을 설정합니다. Windows에서는 프런트엔드 코드가 바뀌었다면 `npm.cmd --prefix frontend run build`로 다시 빌드합니다.

```powershell
# Windows PowerShell
$Py = ".\.venv-web\Scripts\python.exe"
& $Py -m backend.run_local --port 8000
```

```bash
# macOS에서 기존 프로젝트 전용 DB 사용
bash backend/run_local_mac.sh --port 8000
```

Mac에서 TCP DB를 사용하면 `.venv-web/bin/python -m backend.run_local --port 8000`으로 실행합니다. 기본 실시간 슬롯은 3개입니다. 네 대를 동시에 분석하려면 위 실행 명령에 `--live-slots 4`를 추가합니다. [장치와 모델 설정](docs/technical-guide.md#4-네-채널-동시-분석)도 함께 확인하세요.

### API와 분석 워커를 별도로 실행하는 경우

대부분의 로컬 실행은 위의 통합 실행기를 사용합니다. 분리해서 실행할 때는 PostgreSQL과 프런트엔드 빌드를 먼저 준비하고, 두 터미널의 `CCTV_WORKER_TOKEN`에 동일한 32자 이상의 비밀값을 설정합니다. API를 먼저 시작하고 준비 상태를 확인한 뒤 워커를 시작합니다. 기존 Mac 소켓 DB에서 분리 실행할 때는 API 터미널에서 `.local-db/web.env`를 불러옵니다.

```powershell
# Windows PowerShell 첫 번째 터미널
$Py = ".\.venv-web\Scripts\python.exe"
$Token = Read-Host '워커 토큰' -AsSecureString
$env:CCTV_WORKER_TOKEN = [System.Net.NetworkCredential]::new('', $Token).Password
& $Py -m backend.manage migrate
& $Py -m uvicorn backend.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

```powershell
# Windows PowerShell 두 번째 터미널
$Token = Read-Host '같은 워커 토큰' -AsSecureString
$env:CCTV_WORKER_TOKEN = [System.Net.NetworkCredential]::new('', $Token).Password
& .\.venv-web\Scripts\python.exe -m backend.worker --serve --api-url http://127.0.0.1:8000
```

```bash
# macOS Terminal 첫 번째 터미널
printf '워커 토큰: '
read -rs CCTV_WORKER_TOKEN
printf '\n'
export CCTV_WORKER_TOKEN
.venv-web/bin/python -m backend.manage migrate
.venv-web/bin/python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

```bash
# macOS Terminal 두 번째 터미널
printf '같은 워커 토큰: '
read -rs CCTV_WORKER_TOKEN
printf '\n'
export CCTV_WORKER_TOKEN
.venv-web/bin/python -m backend.worker --serve --api-url http://127.0.0.1:8000
```

분리 실행에서도 모델은 최초 통합 실행에서 등록했거나 이미 첨부한 상태여야 합니다. 카카오 알림이 필요할 경우 같은 DB 설정에서 `python -m backend.kakao_notify serve`도 실행합니다.

## 영상 등록과 사건 확인

| 소스 | 화면에서 하는 일 |
| --- | --- |
| MP4 | **영상 파일**에서 개별 `.mp4` 파일을 선택합니다. 파일당 한도는 256 MiB입니다. |
| 웹캠 | **웹캠**에서 브라우저의 카메라 권한을 허용합니다. 외부 주소에서는 HTTPS가 필요합니다. |
| IP 카메라 | **IP 카메라**에서 ONVIF 검색, RTSP 직접 입력, 서버 등록 주소 중 하나를 선택합니다. |

소스를 등록하면 자동으로 분석이 대기열에 들어갑니다. **원본**은 영상 재생을, **AI 분석**은 사람 상자·트랙 ID·관절·행동 결과를 보여줍니다. 파일 영상의 오버레이는 재생 위치에 맞춰 표시됩니다. 처리 해상도, 검출 간격, 포즈·행동 신뢰도, DeepSORT 최대 소실 프레임은 **모델 설정**에서 조절합니다. 기존 소스에 새 설정을 쓰려면 **다시 분석**을 누릅니다.

**사건 기록**에서 감지 시점으로 이동하고 판정 방식을 확인하거나 검토 결과를 추가할 수 있습니다. 타일의 **×**는 소스를 관제 화면에서 빼고 분석을 중단합니다. 사건만 지우려면 **이 사건 삭제**, 업로드 원본과 분석 결과까지 정리하려면 **저장 공간 → 영상·기록 삭제**를 사용합니다.

RTSP·웹캠 사건은 감지 전후 클립을 **사건 기록**에 저장합니다. 웹캠과 대체 녹화는 감지 전 최대 10초와 감지 후 최대 5초를 H.264 MP4로 만듭니다. RTSP H.264는 같은 수신 연결의 압축 패킷을 이용해 첫 키프레임에서 시작하는 MP4를 만듭니다. 키프레임 간격에 따라 시작 시각이 달라집니다. 원본 복사가 어려운 코덱이나 클립 크기 제한에 걸린 경우에는 같은 수신기의 디코딩 프레임으로 녹화합니다. 대체 녹화에 필요한 `libx264` 지원은 macOS와 Windows 모두 `ffmpeg -encoders`에서 확인할 수 있습니다. 사건을 삭제하면 해당 클립도 정리합니다.

[AI-Hub 매장 이상행동 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71550)로 검증할 때는 `Validation`의 원천 영상을 사용합니다. Windows에서는 압축을 푼 개별 MP4를 선택합니다. macOS에서는 준비된 `combined_video_data`의 개별 MP4를 사용합니다. 원본이 분할 ZIP이면 조각을 숫자 순서대로 합쳐 압축을 푼 뒤 업로드합니다.

### RTSP 허용 주소 설정

서버를 시작할 터미널에서 웹 로그인 계정과 카메라 주소를 허용합니다. 카메라 인증이 필요하면 계정과 비밀번호가 포함된 주소는 서버 환경에만 설정합니다. 해당 IP에 승인된 스트림이 하나면 관제 화면에는 IP만 입력해도 됩니다. 여러 스트림을 등록한 IP는 인증 정보를 뺀 전체 RTSP 주소로 선택합니다.

```powershell
# Windows PowerShell
$env:CCTV_RTSP_USERS = 'myuser'
$env:CCTV_RTSP_URLS = '["rtsp://192.168.1.50:554/live"]'
```

```bash
# macOS Terminal
export CCTV_RTSP_USERS='myuser'
export CCTV_RTSP_URLS='["rtsp://192.168.1.50:554/live"]'
```

설정 후 통합 실행기를 재시작합니다. 서버가 카메라 네트워크에 연결되어 있어야 합니다. 같은 RTSP 주소와 카메라 계정은 FastAPI의 단일 공유 수신기로 집계합니다. 원본 보기와 AI 분석은 디코딩된 프레임을 함께 사용하고, 사건 녹화에는 같은 수신기가 받은 압축 패킷을 이용합니다. 관제 탭을 닫아도 분석 워커가 수신을 유지합니다. 브라우저 웹캠은 해당 탭에서 프레임을 전송합니다.

기존 설치는 Mac에서 `.venv-web/bin/python -m pip install -r backend/requirements.txt`, Windows PowerShell에서 `.\.venv-web\Scripts\python.exe -m pip install -r backend/requirements.txt`로 웹 의존성을 업데이트합니다. 통합 실행기는 RTSP 수신기를 공유하도록 FastAPI 프로세스 한 개를 시작합니다. 직접 배포할 때도 카메라당 API 수신 프로세스를 한 개로 둡니다. 분석 워커는 API를 통해 프레임을 받으며, 카메라의 기본 스트림과 서브스트림을 함께 열면 스트림마다 연결이 생깁니다.

### Mac RTSP 분석에서 Metal 가속 사용

Apple Silicon Mac에서 RTSP의 포즈, 가판대·결제기, 상품·가방 YOLO 연산을 Metal로 실행하려면 평소 서버 실행 전에 다음 변수를 설정합니다. DeepSORT는 안정적으로 이어지는 단일 인물의 외형 특징을 최대 두 분석 프레임까지 재사용하고, 행동 모델은 기존 장치에서 실행합니다.

한 워커에서 여러 카메라가 Metal을 쓰면 가중치와 검출 설정이 같은 YOLO 모델을 공유합니다. GPU 추론과 결과 복사를 요청한 뒤에는 다음 채널에 제출 차례를 넘깁니다. 결과가 CPU에 복사되기까지 기다리는 시간과 제출 차례를 기다리는 시간은 따로 측정합니다. 추적 ID와 행동 기록은 카메라별로 관리합니다. 실시간 워커의 DeepSORT는 인물 ID마다 최근 외형 특징을 최대 256개 보관합니다.

RTSP에서 짧은 프레임 공백 뒤 한 사람만 검출되면, DeepSORT가 직전 인물과 연결하지 못했을 때 마지막 검출의 위치와 외형을 한 번 더 비교합니다. 두 조건이 모두 맞으면 기존 ID의 행동 기록을 이어갑니다.
상품 검출은 정확히 같은 손목 영역의 예측을 재사용합니다. RTSP 분석 워커의 대기열은 5장입니다. 뒤에 새 표본이 있을 때 같은 연결의 일반 프레임은 약 1초, 상품 이동이나 도난 재확인 중인 프레임은 약 1.7초를 기준으로 교체를 판단합니다. 별도로 예약한 연속 관측은 약 2.7초까지 보호할 수 있습니다. API와 워커는 지원되는 카메라 프레임을 YUV420P로 전송하고 분석 직전에 BGR로 복원합니다. 원본 보기와 사건 녹화는 공유 수신기의 원본 영상과 압축 패킷을 사용합니다.

```bash
export CCTV_RTSP_YOLO_DEVICE=mps
export PYTORCH_ENABLE_MPS_FALLBACK=1
bash backend/run_local_mac.sh --port 8000
```

Metal을 사용할 수 없으면 기존 장치로 시작합니다. Mac에서 기본 장치로 돌아가려면 두 환경 변수를 `unset`으로 해제하고 재시작합니다. Windows는 평소 PowerShell 실행 명령을 그대로 사용합니다.

초기 Metal 성능 비교에서는 M1 8GB에서 동일한 FHD 15 FPS 영상 4편을 실시간 송출해 수정 전후 각각 세 번 측정했습니다. YOLO11m 포즈의 입력 크기는 480, 행동·사건 기준은 90%였고 포즈 배치는 껐습니다. 원본 영상 54초 동안 4채널 합산 평균 분석량은 7.72 FPS에서 8.58 FPS로 늘었습니다. 표시한 도난 12구간을 세 번씩 평가한 결과, 새 도난 사건이 저장된 구간은 총 36개 중 수정 전 2개, 수정 후 3개였습니다. 표시한 정상 구간의 도난 오탐은 전후 모두 0건이었습니다.

기본 실행에서는 카메라별 포즈 프레임을 한 장씩 처리합니다. 포즈 배치를 시험하려면 같은 터미널에서 `export CCTV_RTSP_POSE_BATCH=1`을 추가한 뒤 서버를 실행합니다. 같은 포즈 모델 파일을 사용하고 프레임 크기, 처리 해상도, 검출 신뢰도가 같은 요청을 최대 네 장까지 묶습니다. M1의 FHD 4채널 시험에서는 배치를 켰을 때 분석 FPS가 떨어졌습니다. 시험 후에는 `unset CCTV_RTSP_POSE_BATCH`로 해제하고 재시작합니다.

Apple Silicon에서 송출 중 GPU 메모리가 부족하면 `CCTV_MPS_MAX_INFLIGHT=2 bash backend/run_local_mac.sh --port 8000`으로 실행할 수 있습니다. 워커 프로세스별로 GPU 입력부터 CPU 결과 복사 완료까지 동시에 진행하는 작업 수를 제한합니다. `2`와 `3`만 지원하며 환경 변수를 생략하면 기존 제출 순서를 유지합니다. 고부하 4채널 시험에서 `2`는 드라이버 메모리 최대치를 줄였지만 도난 누락이 늘었고, `3`에서는 메모리 절감 효과를 확인하지 못했습니다. [반복 송출 시험 결과](docs/design/rtsp-soak-20261217.md)를 참고하세요.

Metal RTSP 포즈에 FP16을 적용하려면 `CCTV_RTSP_POSE_FP16=1`을 설정하고 서버를 다시 시작합니다. 기존 Mac 실행기를 쓸 때는 `.local-db/web.env`에 저장할 수 있습니다. 같은 포즈 가중치와 판정 기준을 사용하며, 정밀도 변경에 따라 관절 좌표나 모델 점수가 소폭 달라질 수 있습니다. 이 변수를 설정하지 않으면 Metal 포즈는 FP32로 실행됩니다.

RTSP에서 누락된 행동 추론을 다음 실제 관절 관측에서 재시도하는 기능은 `CCTV_RTSP_RETRY_BEHAVIOR=1`로 시험할 수 있습니다. 관절 수집 조건과 신뢰도 기준을 그대로 적용합니다. 실시간 FHD 4채널에서 도난 감지율 개선이 재현될 때까지 선택 설정으로 사용합니다.

RTSP의 시간 기반 행동 모델에서 도난 점수가 확인 기준을 충족해도 일반 판정이 나오지 않으면 정기 추론 예정 시점에서 세 슬롯 뒤를 기준으로 추가 확인을 예약합니다. 지연으로 예정 시점이 지나도 다음 실측을 기다립니다. 두 추론이 모두 기준을 충족하면 다음 정기 추론 전에도 사건을 저장할 수 있습니다.

추가 확인을 지원하는 실행에서는 도난이 최상위 예측이고 일반 판정이 정상일 때, 확인 기준보다 최대 8%p 낮은 점수도 다음 관측을 검사하는 데 사용합니다. 이 점수만으로 경보를 확정할 수 없습니다. [두 점수를 비교하는 실습](docs/learning-guide.md#실습-4-모델-점수와-규칙-후보-구분하기)에서 확인할 수 있습니다.

RTSP 입력 타임스탬프에 짧은 공백이 있어도 같은 인물의 첫 도난 점수가 이미 기준을 충족했다면 다음 정기 추론에서 확인할 수 있습니다. 빠진 프레임은 관절 미관측으로 기록하며, 실제 분석 프레임에서 인물이 사라지면 앞선 확인 근거를 폐기합니다.

### 4채널 연속 시험

2026년 12월 22일 복원 버전 `908fc71`을 Apple M1 8 GB에서 검증했습니다. FHD 15 fps 영상 네 편을 1배속으로 동시에 송출하고 포즈·상품 FP32, 포즈 배치 끔, 행동·사건 기준 90%, Redis 사용을 유지했습니다. 대시보드 부하는 클라이언트 12개로 만들었습니다.

| 측정 | 도난 구간 검출 | 누락 | 정상 구간 오탐 | 라벨 밖 경보 | 평가 프레임 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 복원 직후 2회 | 24/24 | 0 | 0 | 0 | 1,296/1,296 |
| 연속 8회, 약 11분 12초 | 68/96 | 28 | 0 | 9 | 4,505/5,184 |

90%는 모델 판정에 쓰는 임곗값입니다. 같은 도난 구간 12개를 8회 반복한 시험의 구간 검출률은 **70.8%**입니다. cam00에는 정상 라벨이 없으며, 라벨 밖 경보 9건의 오탐 여부는 미분류입니다. [선정 근거와 한계](docs/design/rtsp-experiments.md)와 [카메라별 누락 시각](docs/design/rtsp-restored-soak-20261222.md)을 함께 확인하세요.

영상 없이 저장된 경보와 라벨을 다시 대조하려면 `python docs/experiments/20261222/check_results.py`를 실행합니다.

### 관제 상태 조회와 Redis

웹 서버는 PostgreSQL 연결을 풀에서 재사용합니다. 관제 화면은 카메라별 상태를 한 요청에 묶고, 집중 보기에서는 선택한 영상만 분석 이미지를 받습니다. PostgreSQL은 사용자 권한, 작업 상태, 사건, 발송 이력을 계속 관리합니다.

이미지를 요청하지 않은 채널의 상태 요약만 Redis에 10초간 저장합니다. 이미지 요청에는 실행 ID와 파일 버전이 같을 때 API 프로세스 안에서 같은 미리보기를 재사용합니다. 캐시를 읽기 전에 소유권과 최신 실행을 확인합니다. [조회 순서와 장애 시 동작](docs/design/sequence-diagram.md#4-관제-화면과-redis-조회)을 참고하세요.

Windows와 macOS의 통합 실행기는 기본으로 `redis://127.0.0.1:6379/3`을 사용합니다. 같은 주소에 Redis가 실행 중이면 그대로 연결합니다. 기존 설치에서 Redis Python 패키지가 없다면 해당 가상환경에서 `python -m pip install -r backend/requirements.txt`로 의존성을 업데이트합니다.

**Windows PowerShell**에서는 Docker Desktop을 설치하고 Linux 컨테이너 모드로 실행해 둡니다. 통합 실행기는 처음 실행할 때 `deu-cctv-redis` 컨테이너를 만들고, 이후에는 같은 컨테이너를 다시 사용합니다. 첫 실행에는 Redis 이미지 다운로드 시간이 걸릴 수 있습니다. [Docker Desktop 설치 안내](https://docs.docker.com/desktop/setup/install/windows-install/)

```powershell
$Py = ".\.venv-web\Scripts\python.exe"
& $Py -m backend.run_local --port 8000
```

**macOS Terminal**에서는 Redis를 처음 한 번 설치합니다. 이후에는 통합 실행기가 필요할 때 Homebrew Redis 서비스를 시작합니다. [Redis 설치 안내](https://redis.io/docs/latest/install/install-stack/)

```bash
brew install redis
bash backend/run_local_mac.sh --port 8000
```

연결되면 터미널에 `Redis 관제 상태 캐시를 연결했습니다.`가 표시됩니다. Redis를 시작하거나 연결할 수 없으면 관제 API는 상태를 로컬 스냅샷에서 읽습니다. 영상과 사건 클립은 계속 파일에서 제공됩니다.

다른 Redis 서버를 쓰려면 Windows PowerShell에서 `$env:CCTV_REDIS_URL`을 설정하거나 Mac의 `.local-db/web.env`에 `CCTV_REDIS_URL`을 저장합니다. Uvicorn으로 API를 직접 실행할 때도 이 변수를 설정합니다. 통합 실행에서 캐시를 끄려면 기존 명령 뒤에 `--no-redis`를 붙입니다.

#### 관제 API 부하 시험

M1에서 격리된 PostgreSQL과 Redis를 사용해 가상 분석 실행 20개에 스냅샷을 채널당 초당 4회 목표로 게시했습니다. HTTP 부하 클라이언트로 관제 화면 8개와 16개의 요청을 만들고 구성별로 두 번 실행했습니다. p95는 화면 하나가 한 번의 갱신을 완료하는 데 걸린 시간입니다. 실제 브라우저의 연결 개수 제한, 모델 추론과 RTSP 송출은 시험에 포함하지 않았습니다.

| 화면 | 구성 | 갱신 p95 범위 | 전체 관제 갱신/초 | PostgreSQL 신규 세션/초 |
| --- | --- | --- | ---: | ---: |
| 집중 보기 | 기존 개별 조회 | 2,556–4,761 ms | 3.5 | 99.6 |
| 집중 보기 | 일괄 조회 + 연결 풀 | 22–34 ms | 64.6 | 1.6 |
| 집중 보기 | 일괄 조회 + 연결 풀 + Redis | 16–23 ms | 68.4 | 1.3 |
| 바둑판 보기 | 기존 개별 조회 | 2,750–3,860 ms | 3.5 | 102.5 |
| 바둑판 보기 | 일괄 조회 + 연결 풀 | 191–585 ms | 32.7 | 2.1 |
| 바둑판 보기 | 일괄 조회 + 연결 풀 + Redis | 136–196 ms | 36.5 | 1.9 |
| 집중 보기 16개 | 일괄 조회 + 연결 풀 | 100–276 ms | 89.8 | 1.1 |
| 집중 보기 16개 | 일괄 조회 + 연결 풀 + Redis | 40–95 ms | 122.5 | 1.1 |

패널 16개를 집중 보기로 열면 Redis 사용 시 완료 갱신 수가 약 36% 증가했습니다. 캐시 적중 시 반복되는 통계 파일의 읽기와 전체 JSON 해석을 피할 수 있습니다. 접근 권한과 최신 실행 확인은 PostgreSQL에서 하므로 갱신당 DB 조회 횟수는 동일합니다. 처리량이 늘면서 시험의 전체 SQL 실행 횟수도 초당 약 277회에서 344회로 증가했습니다. 시험의 바둑판 보기는 20채널 이미지를 모두 요청해 캐시 조회 경로를 사용하지 않았습니다. 이때 관측된 두 구성의 지연 차이는 Redis 효과로 해석할 수 없습니다.

### 카메라 여러 대 등록과 추가

1. **카메라 정보를 준비합니다.** 설치 위치와 표시 이름, 카메라의 고정 IP 또는 DHCP 예약 주소, RTSP 포트와 스트림 경로를 확인합니다. 서버에서 각 카메라의 영상이 열리는지 먼저 확인합니다. 벤더별로 경로가 다르므로 실제 카메라에서 확인한 경로를 사용합니다.
2. **서버 허용 목록을 설정합니다.** `CCTV_RTSP_URLS`는 카메라 주소를 하나씩 넣는 JSON 배열입니다. 처음에 여러 대를 설치한다면 각 카메라의 주소를 같은 배열에 넣습니다. `CCTV_RTSP_USERS`에는 카메라를 등록할 **관제 웹 로그인 아이디**를 쉼표로 구분해 지정합니다. 카메라 전용 계정은 필요한 경우 각 RTSP 주소에 넣고, 예약 문자가 포함된 아이디·비밀번호는 URL 인코딩합니다. 실제 인증 정보는 서버의 로컬 설정에 보관합니다.
3. **웹 관제에서 카메라를 등록합니다.** 서버를 재시작하고 허용된 관제 계정으로 로그인합니다. **영상 관제 → 영상 소스 추가 → IP 카메라 → 등록된 주소**에서 카메라의 IP와 표시 이름을 입력하고 **CCTV 연결**을 누릅니다. 등록할 카메라마다 반복합니다. 같은 IP로 스트림이 여러 개 승인돼 있으면 인증 정보를 제외한 전체 RTSP 주소로 원하는 스트림을 지정합니다.

아래는 두 대를 등록하는 예시입니다. 첫 번째 카메라는 이미 설정한 주소의 위치를 보여 주며, 두 번째는 추가 카메라입니다. 실제 운영 환경의 계정, IP와 제조사별 경로로 바꿉니다.

```powershell
# Windows PowerShell
$env:CCTV_RTSP_USERS = 'myuser'
$env:CCTV_RTSP_URLS = '["rtsp://CAM01_USER:CAM01_PASSWORD@172.30.1.61:554/stream1","rtsp://CAM02_USER:CAM02_PASSWORD@172.30.1.62:554/stream1"]'
& .\.venv-web\Scripts\python.exe -m backend.run_local --port 8000
```

```bash
# macOS 기존 소켓 DB를 쓰는 경우 .local-db/web.env에서 아래 두 값을 설정
export CCTV_RTSP_USERS='myuser'
export CCTV_RTSP_URLS='["rtsp://CAM01_USER:CAM01_PASSWORD@172.30.1.61:554/stream1","rtsp://CAM02_USER:CAM02_PASSWORD@172.30.1.62:554/stream1"]'
```

macOS는 설정 파일을 저장한 뒤 평소대로 `bash backend/run_local_mac.sh --port 8000`을 실행합니다. Windows와 macOS 모두 **추가로 들여온 카메라만** 기존 JSON 배열에 이어서 넣고, 기존 카메라 주소도 배열에 유지합니다. 재시작 후 관제 화면에서 새 카메라만 등록하면 됩니다. 이미 등록된 카메라의 표시 이름과 기존 사건은 PostgreSQL에 저장됩니다.

기존 허용 목록으로 20대를 등록하는 경우 20개 주소를 같은 배열에 넣고 관제 화면에서 각각 등록합니다. 카메라별 서버 설정을 줄이고 싶다면 아래의 **새 카메라 직접 추가**를 사용합니다. 통합 실행의 워커는 RTSP와 웹캠을 합쳐 기본 3개를 동시에 분석하므로, 나머지 소스는 분석 대기열에 표시될 수 있습니다.

### 웹에서 새 카메라 직접 추가

기관 관리자가 서버에서 **운영자와 카메라 네트워크를 한 번 설정**하면 이후 카메라를 추가할 때마다 환경 파일을 수정하거나 서버를 재시작할 필요가 없습니다. 운영자가 설치 위치별로 카메라를 한 대씩 등록합니다.

1. 서버에서 `CCTV_RTSP_USERS`에 등록을 허용할 관제 계정을, `CCTV_RTSP_NETWORKS`에 카메라 전용 사설 CIDR을 넣습니다. 여러 계정이나 CIDR은 쉼표로 구분합니다. 기본 RTSP 포트는 `554`이며 다른 포트가 필요한 경우 서버의 `CCTV_RTSP_PORTS`에서 허용할 포트만 지정합니다.

2. 카메라 계정이 필요한 경우 `CCTV_RTSP_CREDENTIAL_KEY`를 서버의 비밀 설정에 보관합니다. 키는 처음 한 번 생성하고 재시작이나 백업 복원 시에도 같은 키를 사용합니다. 아래의 `172.30.1.0/24`와 `myuser`는 예시입니다.
3. 의존성을 설치하고 통합 실행을 시작합니다. 통합 실행기가 암호화된 카메라 계정을 저장하는 DB 마이그레이션을 적용합니다.
4. **영상 관제 → 영상 소스 추가 → IP 카메라**에서 등록 방식을 선택합니다.
   - **ONVIF로 자동 찾기**에서 카메라 IP와 전용 계정을 입력하고 **스트림 찾기**를 누릅니다. 스트림을 선택하고 **영상 확인 및 등록**을 누르면 서버가 RTSP 첫 프레임을 확인한 뒤 분석 대기열에 등록합니다. 기본 ONVIF 포트는 `80,2020,443`입니다. 다른 포트는 서버의 `CCTV_ONVIF_PORTS`에 추가하고 웹의 **고급 설정**에서 지정합니다.
   - **RTSP 직접 입력**을 선택하면 카메라의 IP, RTSP 포트, 스트림 경로, 표시 이름과 필요한 카메라 계정을 입력한 뒤 **CCTV 연결**을 누릅니다.
5. 타일에서 **원본**과 **AI 분석**을 확인하고 카메라마다 반복합니다. 카메라 비밀번호는 서버 키로 암호화되어 PostgreSQL에 저장됩니다. 기관에서 브라우저를 통해 접근할 때는 관제 주소에 HTTPS를 적용합니다.

**Windows PowerShell**

```powershell
$Py = ".\.venv-web\Scripts\python.exe"
& $Py -m pip install -r backend/requirements.txt
$KeyDir = Join-Path $env:LOCALAPPDATA 'DeuCapstone26'
New-Item -ItemType Directory -Force -Path $KeyDir | Out-Null
$KeyFile = Join-Path $KeyDir 'rtsp-credential.key'
if (-not (Test-Path $KeyFile)) {
    & $Py -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())" |
        Set-Content -Encoding ASCII $KeyFile
}
$env:CCTV_RTSP_CREDENTIAL_KEY = (Get-Content -Raw $KeyFile).Trim()
$env:CCTV_RTSP_USERS = 'myuser'
$env:CCTV_RTSP_NETWORKS = '172.30.1.0/24'
$env:CCTV_RTSP_PORTS = '554'
npm.cmd --prefix frontend run build
& $Py -m backend.run_local --port 8000
```

**macOS Terminal · 기존 로컬 DB**

```bash
.venv-web/bin/python -m pip install -r backend/requirements.txt
mkdir -p .local-db
if [ ! -e .local-db/rtsp-credential.key ]; then
  (umask 077; .venv-web/bin/python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())' > .local-db/rtsp-credential.key)
fi
```

기존 `.local-db/web.env`에 아래 값을 추가하거나 같은 이름의 설정을 수정합니다. 카메라가 미리 등록된 `CCTV_RTSP_URLS` 값도 계속 사용할 수 있습니다.

```bash
export CCTV_RTSP_CREDENTIAL_KEY="$(cat .local-db/rtsp-credential.key)"
export CCTV_RTSP_USERS='myuser'
export CCTV_RTSP_NETWORKS='172.30.1.0/24'
export CCTV_RTSP_PORTS='554'
```

저장 후 평소대로 `bash backend/run_local_mac.sh --port 8000`으로 실행합니다. TCP DB를 쓰는 Mac은 같은 환경 값을 실행 터미널에 적용한 뒤 `python -m backend.run_local --port 8000`으로 시작합니다.

## 모델 선택과 비교

| 역할 | 모델과 파일 |
| --- | --- |
| 사람과 관절 검출 | 기본 `yolo11n-pose.pt`. **YOLO 포즈 모델 파일 첨부**에서는 프로젝트 매니페스트에 등록된 YOLO11n/s/m Pose 가중치를 받습니다. |
| 인물별 행동 분류 | 기본 `train/1_behavior/output/kpt_behavior.pth` (KeypointLSTM v2 + HandFusion). 다른 호환 `.pth`는 **행동 모델 파일 첨부**에서 선택합니다. |
| 장면 전체 행동 분류 | 매니페스트에 등록된 `model_final.pth`. ResNet50과 LSTM으로 장면을 분석하는 선택 모델입니다. |
| 가판대와 결제기 | `model/objects.pt`. 인물의 관절과 함께 가판대·결제기 규칙에 사용합니다. |
| 상품과 가방 | Windows와 macOS 모두 저장소의 `model/article-occlusion-expanded.pt`를 기본 상품 가중치로 사용합니다. 직접 지정한 `CCTV_ARTICLE_MODEL`이 우선합니다. 기본 가중치 파일이 없는 이전 체크아웃에서는 `.local-models/article.pt`, `.local-models/article-item.pt`를 차례로 찾습니다. 가방 가중치는 `.local-models/yolo11s-bag.pt`입니다. |

상품·가방 가중치가 있고 YOLO11m Pose가 등록돼 있으면 새 영상의 기본 포즈 모델로 YOLO11m을 선택합니다. 가방 추적은 상품 추적과 YOLO11m Pose를 함께 쓸 때 켜집니다. 직접 선택한 포즈 모델이나 `CCTV_DEFAULT_POSE_MODEL` 설정은 우선합니다. 장면 단위 행동 모델을 사용하면 상품·가방 추적은 적용되지 않습니다.

통합 실행기는 `train/1_behavior/output/kpt_behavior.pth`의 SHA-256을 검증해 기본 행동 모델로 등록합니다. 새 영상에서는 기본 모델이 자동 선택됩니다. 이전 소스에 이 가중치를 적용하려면 모델 설정에서 **KeypointLSTM v2 + HandFusion**을 선택하고 **다시 분석**을 누릅니다. 영상 타일에서 실제 가중치 파일명과 SHA-256 앞 12자리(`55c3c9e13bd2`)를 확인할 수 있습니다.

행동 분류와 모델 사건 저장의 기본 기준은 각각 90%입니다. 가판대와 상품·가방 규칙으로 기록된 사건에는 모델 점수 대신 규칙 근거가 표시됩니다.

Windows와 macOS의 결과를 비교할 때는 포즈·행동·상품·가방 가중치의 SHA-256과 실행 설정을 함께 맞춥니다. 가중치 해시는 Windows의 `Get-FileHash -Algorithm SHA256 파일경로`, macOS의 `shasum -a 256 파일경로`로 확인할 수 있습니다. 상품이 검출·손 연결·은닉 판정 중 어디에서 탈락했는지 보려면 `inference_runs.id`에서 실제 실행 UUID를 확인하고 아래 명령의 자리표시자를 바꿉니다.

```powershell
& $Py -m backend.article_trace 실행_UUID --from-sec 0 --to-sec 60
```

```bash
.venv-web/bin/python -m backend.article_trace 실행_UUID --from-sec 0 --to-sec 60
```

## 카카오톡 알림

1. 카카오 앱에서 카카오 로그인과 메시지 전송 동의 항목 `talk_message`를 활성화합니다. 로컬 실행은 콜백 `http://127.0.0.1:8000/kakao/callback`을 등록합니다.
2. 실행 환경에 `CCTV_KAKAO_REST_API_KEY`, `CCTV_KAKAO_REDIRECT_URI`, `CCTV_KAKAO_LINK_URL`을 설정합니다. 링크 주소는 앱의 제품 링크 관리에 등록한 관제 주소를 사용합니다. 카카오 앱에 클라이언트 시크릿을 설정했다면 `CCTV_KAKAO_CLIENT_SECRET`도 서버에 설정합니다. Windows는 `$env:변수명 = '값'`, macOS는 `export 변수명='값'` 형식으로 설정합니다.
3. 통합 실행기를 재시작하고 일반 관제 계정으로 로그인합니다. 상단 **카카오 로그인**에서 계정을 연결하고 메시지 전송에 동의합니다.
4. 이후 RTSP·웹캠에서 발생한 대상 사건이 **나와의 채팅**으로 발송됩니다. 파일과 샘플도 확인하려면 서버에 `CCTV_KAKAO_INCLUDE_FILES=1`을 설정하고 다시 시작합니다. 기존 사건은 소급 발송하지 않습니다.

상단에서 카카오톡 상태를 확인합니다. 연결 중이면 **카카오톡 로그아웃**, 연결이 없으면 **카카오톡 로그인** 버튼이 표시됩니다. 카카오톡에서 로그아웃하면 관제실 세션은 유지되고 해당 계정으로 보낼 대기 알림은 취소됩니다. 닉네임을 표시하려면 카카오디벨로퍼스의 **카카오 로그인 → 동의항목 → 개인정보 → 닉네임**을 활성화하고 서버에 `CCTV_KAKAO_PROFILE_SCOPE=profile_nickname`을 설정합니다. 기존 앱이 **프로필 정보(닉네임/프로필 사진)** 동의항목을 사용하면 값은 `profile`입니다. 서버 재시작 후 카카오톡에서 로그아웃하고 로그인하여 닉네임 제공에 동의하면 표시됩니다.

### 사건 사진 자동 시작

Mac과 Windows에서 ngrok을 설치하고 `ngrok config add-authtoken`으로 해당 PC의 ngrok 에이전트를 한 번 인증합니다. ngrok 대시보드에 표시된 본인의 HTTPS 도메인을 사용합니다. 두 PC를 동시에 실행할 때는 각 PC에 서로 다른 도메인을 지정합니다. 이미 수동으로 켠 사진 게이트웨이와 ngrok은 자동 시작으로 전환하기 전에 종료합니다.

기존 Mac 소켓 DB를 사용하는 경우 `.local-db/web.env`에 아래 값을 저장합니다. `CCTV_KAKAO_IMAGE_SECRET`이 이미 있으면 해당 값을 재사용합니다. 새 Mac의 TCP DB 환경에서는 같은 설정을 평소 서버 실행 셸에 불러옵니다.

```bash
export CCTV_KAKAO_NGROK=1
export CCTV_KAKAO_IMAGE_BASE_URL='https://your-domain.ngrok-free.dev'
# 최초 1회 생성한 값을 같은 설정 파일에 저장
.venv-web/bin/python -c 'import secrets; print(secrets.token_urlsafe(48))'
```

생성한 값을 `export CCTV_KAKAO_IMAGE_SECRET='생성한 값'`으로 저장한 뒤, 평소대로 실행합니다.

```bash
bash backend/run_local_mac.sh --port 8000
```

Windows PowerShell에서는 사용자 환경 변수에 한 번 저장한 뒤 새 터미널에서 평소 서버 실행 명령어를 사용합니다.

```powershell
$Py = '.\.venv-web\Scripts\python.exe'
[Environment]::SetEnvironmentVariable('CCTV_KAKAO_NGROK', '1', 'User')
[Environment]::SetEnvironmentVariable('CCTV_KAKAO_IMAGE_BASE_URL', 'https://your-domain.ngrok-free.dev', 'User')
if (-not [Environment]::GetEnvironmentVariable('CCTV_KAKAO_IMAGE_SECRET', 'User')) {
    $KakaoPhotoSecret = & $Py -c "import secrets; print(secrets.token_urlsafe(48))"
    [Environment]::SetEnvironmentVariable('CCTV_KAKAO_IMAGE_SECRET', $KakaoPhotoSecret, 'User')
}
```

```powershell
# 새 PowerShell에서 프로젝트 루트를 열고 실행
& .\.venv-web\Scripts\python.exe -m backend.run_local --port 8000
```

두 운영체제 모두 같은 통합 실행기가 사진 게이트웨이와 ngrok을 시작하고 서버 종료 시 함께 닫습니다. 출력에서 **카카오톡 사진 게이트웨이**와 **카카오톡 사진용 ngrok**을 확인할 수 있습니다. HTTPS에서는 유효한 서명이 있는 사건 사진만 제공되며, 링크 유효 기간은 최대 1시간입니다. 사진이 포함되는지는 변경 후 새로 감지된 RTSP 사건의 **나와의 채팅** 카드에서 확인합니다.

## 데이터베이스와 pgAdmin

PostgreSQL은 계정, 영상 소스, 작업 대기열, 분석 실행과 사용 모델, 사건·검토 및 알림 이력을 관리합니다. MP4와 모델 가중치는 로컬 파일에 보관하며, DB에서는 저장 키와 메타데이터를 관리합니다. 사건 알림용 JPEG는 보관 기한을 두고 DB에 저장합니다.

| 연결 항목 | 일반 TCP 연결 | 기존 Mac 소켓 연결 |
| --- | --- | --- |
| 호스트 | `127.0.0.1` | `/private/tmp/deu-cctv-local-db` |
| 포트 | `5432` | `55432` |
| 데이터베이스 | `cctv` | `cctv` |
| 사용자 | PostgreSQL에 만든 계정 | 이 Mac에서 발급한 pgAdmin용 계정 |

pgAdmin의 **객체 탐색기 → Servers → 서버 → 데이터베이스 → cctv → 스키마 → public**에서 테이블을 확인합니다. 속성에 한국어 설명이 보이지 않으면 객체를 새로고침합니다. 테이블 관계와 인덱스 설명은 [스키마 주석 마이그레이션](backend/migrations/012_schema_comments.sql)에 있으며 통합 실행 시 적용됩니다.

외부에서 접속할 때는 HTTPS를 적용하고 내부 워커 API 경로를 공개 프록시에서 제외합니다. DB 접속 정보, 카카오 키와 토큰, RTSP 인증 정보는 서버 환경에 보관합니다.

## 문제 해결

| 증상 | 확인할 항목 |
| --- | --- |
| 로그인·회원가입 503 | PostgreSQL 서비스와 `CCTV_DATABASE_URL`을 확인합니다. 기존 Mac 소켓 DB는 전용 실행 스크립트를 사용합니다. |
| 분석 워커 연결 끊김 | 단독 Uvicorn을 종료하고 `backend.run_local` 또는 Mac 실행 스크립트로 웹과 워커를 함께 시작합니다. `관제실 영상 분석 요청을 기다립니다.` 로그를 확인합니다. |
| 네 번째 실시간 카메라가 대기 중 | 기본 슬롯은 3개입니다. 실행기에 `--live-slots 4`를 추가하고 웹캠도 같은 슬롯을 쓰는지 확인합니다. |
| 상품이 손에 연결됐지만 경보가 없음 | [누락 분석 실습](docs/learning-guide.md)에서 실제 관절 관측, 상품 이동과 가림, 규칙 후보와 새 사건 판정을 순서대로 확인합니다. |
| 포트 8000 사용 중 | 기존 실행 터미널을 찾아 `Ctrl+C`로 종료합니다. 다른 포트를 쓸 경우 카카오 콜백과 관제 주소 설정도 맞춥니다. |
| 화면이 비어 있음 | 프런트엔드 빌드가 성공했는지 확인한 뒤 실행기를 다시 시작합니다. |
| 등록한 행동 모델이 적용되지 않음 | **모델 설정**에서 새 모델을 선택하고 **다시 분석**을 눌러 타일의 실제 모델명과 해시를 확인합니다. |
| 카톡은 오지만 사건 사진이 보이지 않음 | 사진 게이트웨이, 공개 HTTPS 주소, 서명 키와 사건의 사진 보관 기한을 확인합니다. |

API와 DB 준비 상태는 다음 명령으로 확인합니다.

```powershell
(Invoke-RestMethod http://127.0.0.1:8000/health/ready).status
```

```bash
curl -fsS http://127.0.0.1:8000/health/ready
```

## 학습과 검증

재학습 절차는 [AI-Hub 기반 재학습](train/behavior_repair/README.md)과 [TensorFlow 학습 및 변환](train/behavior_tf/README.md)에 있습니다. 학습 코드에서 출력한 호환 행동 가중치는 관제 화면에 첨부한 뒤, 학습에 사용하지 않은 원본 영상에서 평가합니다.

```powershell
# Windows PowerShell
& $Py -m pip install -r backend/requirements-test.txt
& $Py -m unittest discover -s backend/tests
npm.cmd --prefix frontend test
```

```bash
# macOS Terminal
.venv-web/bin/python -m pip install -r backend/requirements-test.txt
.venv-web/bin/python -m unittest discover -s backend/tests
npm --prefix frontend test
```

PostgreSQL 통합 테스트를 포함하려면 임시 스키마를 만들 수 있는 개발 DB의 접속 정보를 `CCTV_TEST_DATABASE_URL`에 설정합니다.

## 프로젝트 안내

학술 목적으로 제작된 프로젝트입니다.
