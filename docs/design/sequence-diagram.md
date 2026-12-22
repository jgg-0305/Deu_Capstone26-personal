# RTSP 분석 시퀀스 다이어그램

[기술 기본 가이드](../technical-guide.md) · [ER](er-diagram.md) · [클래스](class-diagram.md) · [실험과 결정](rtsp-experiments.md)

`908fc71`의 웹 관제 경로를 기준으로 한다. 브라우저 요청은 `/api/v1`, 워커 요청은 `/internal/v1` 아래에서 처리한다. 그림에서 `/runs/{id}`의 `id`는 카메라 ID와 별개인 실행 ID다.

## 1. 카메라 등록부터 실행 시작까지

```mermaid
sequenceDiagram
    autonumber
    actor U as 관제 사용자
    participant A as FastAPI
    participant D as PostgreSQL
    participant W as 분석 워커
    U->>A: POST /api/v1/cameras/rtsp
    A->>A: 로그인과 RTSP 허용 목록 확인
    A->>D: cameras 생성 및 모델 사용 권한 확인
    A->>D: analysis_jobs에 queued 요청 저장
    A-->>U: 201 등록 결과
    W->>A: POST /internal/v1/jobs/claim?kind=live
    A->>D: 대기 요청 한 건 선점, 잠긴 행은 건너뜀
    alt 처리할 요청 있음
        D-->>A: claimed 상태와 선점 토큰
        A-->>W: 작업 ID, 선점 토큰, 설정
        W->>A: GET /internal/v1/models
        W->>W: 로컬 모델 파일과 등록 해시 확인
        W->>A: POST /internal/v1/runs
        A->>D: 선점 검증, 실행과 모델 기록, 작업 연결
        A-->>W: 실행 ID와 임대 토큰
    else 대기 요청 없음
        A-->>W: 빈 결과
        W->>W: 다음 조회 주기까지 대기
    end
```

[`claim_job`](../../backend/api.py)은 한 요청을 여러 워커가 동시에 가져가지 않도록 `FOR UPDATE SKIP LOCKED`를 쓴다. 선점 유효 시간은 5분이다. 실행 시작 후에는 유효 시간이 60초인 별도의 임대를 사용한다. [워커](../../backend/worker.py)는 분석 루프에서 마지막 갱신 후 8초 이상 지났을 때 갱신을 요청한다. 워커 프로세스의 생존 보고와 개별 실행의 임대는 서로 다르다.

## 2. RTSP 표본 선택과 재연결

```mermaid
sequenceDiagram
    autonumber
    participant C as RTSP 카메라
    participant S as API 공유 수신기
    participant Q as 워커 수신 스레드
    participant W as 워커 분석 스레드
    Q->>S: GET /runs/{id}/frames 및 임대 토큰
    S->>C: URL별 연결 획득 또는 재사용
    loop 연결 유지
        C-->>S: 압축 패킷
        S->>S: 녹화 버퍼 갱신, 디코딩, 미리보기 갱신
        alt 새 분석 슬롯
            S-->>Q: 연결 세대, 영상 시각, 크기, 영상 바이트
            Q->>Q: 대기열에 추가, 초과 시 보호 범위 확인
            W->>Q: 다음 표본 꺼내기
            Q-->>W: 프레임과 수신 시각
            W->>W: 지연과 연속 관측 필요 여부 확인
            opt 첫 새 세대 표본
                W->>W: 이전 추적과 행동 및 사건 상태 초기화
            end
            W->>W: 남은 표본의 포즈와 행동 분석
        else 대기 시간 동안 표본 없음
            S-->>Q: 크기가 0인 헤더
            Note over Q,W: 워커 대기열도 비면 재연결 중 상태 표시
        end
    end
```

실제 대기열은 두 스레드가 공유하는 [`RtspFrameBacklog`](../../backend/worker.py)다. 수신 쪽은 초과를, 소비 쪽은 시간 초과를 기록한다. 시간 초과 시 뒤에 새 표본이 있고 보호 조건이 끝났는지 확인한다. 영상 시각은 관절·상품의 이동 간격 계산에, 단조 시계는 프레임이 대기열에서 기다린 시간 계산에 쓴다.

## 3. 도난 의심 사건과 후속 처리

```mermaid
sequenceDiagram
    autonumber
    participant W as 분석 워커
    participant E as EventEpisodes
    participant A as FastAPI
    participant D as PostgreSQL
    participant K as 알림 워커
    W->>W: 사람 ID, 행동 점수, 상품과 가방 궤적 확인
    W->>E: started 후보와 영상 시각 전달
    alt 새 사건 없음
        E-->>W: 빈 목록
        Note over W,E: 다음 관측에서 다시 평가
    else 새 사건 있음
        E-->>W: 사람 ID, 사건 종류, 판정 방식
        W->>A: POST /runs/{id}/events
        A->>D: 실행 잠금과 기존 사건 키 조회
        alt 같은 키와 같은 본문
            A-->>W: 기존 사건 ID 반환
        else 같은 키와 다른 본문
            A-->>W: 409 충돌
        else 새 키와 유효한 실행
            A->>D: 사건과 판정 근거 저장
            opt 알림 조건과 연결 계정 충족
                A->>D: 발송 요청 저장, 유효한 사진이 있으면 함께 저장
            end
            A-->>W: 201 사건 ID
            par 이후 영상 확보
                W->>A: GET /runs/{id}/recording
                opt 원본 클립 확보 성공
                    W->>A: POST /runs/{id}/events/{event_id}/clip
                    A->>D: media_assets 및 event_media 연결
                end
            and 발송 요청이 있고 알림 워커 실행 중
                K->>D: 요청 선점
                K->>K: 카카오 전송 시도
                K->>D: 결과와 시도 횟수 기록
            end
        end
    end
```

[`EventEpisodes.started`](../../backend/worker.py)는 연속된 프레임에서 같은 행동이 반복되는 경우를 다룬다. [`ingest`](../../backend/api.py)는 네트워크 재전송으로 같은 사건이 다시 접수되는 경우를 다룬다. 본문 비교에서 임대 토큰과 사진은 제외한다. 새 사건에는 실행 상태·임대와 규칙 버전 검사가 적용된다. [클립](../../backend/event_clips.py)과 [알림](../../backend/kakao_notify.py)은 서로의 완료를 기다리지 않는다.

## 4. 관제 화면과 Redis 조회

```mermaid
sequenceDiagram
    autonumber
    participant W as 워커
    participant A as FastAPI
    participant F as 스냅샷 파일
    participant B as React
    participant D as PostgreSQL
    participant R as Redis
    W->>A: POST /runs/{id}/snapshot
    A->>D: 실행 임대 확인
    A->>F: 임시 파일 작성 후 원자적 교체
    A-->>W: 204
    B->>A: GET /api/v1/cameras/snapshots
    A->>D: 소유권, 웹캠 세션, 최신 실행 조회
    D-->>A: 허용된 카메라와 실행 ID
    A->>F: 현재 파일 버전 확인
    opt 이미지 요청 채널
        A->>A: 같은 실행과 버전의 미리보기 캐시 조회
        opt 미적중 또는 캐시 미설정
            A->>F: 전체 스냅샷 읽기
        end
    end
    opt 요약만 요청한 채널
        opt Redis 사용 가능
            A->>R: MGET 카메라와 실행별 키
            R-->>A: 저장된 버전과 상태 요약
        end
        opt 미적중, 버전 변경 또는 Redis 장애
            A->>F: 파일에서 읽어 요약 생성
            opt 버전 유지 및 Redis 정상
                A->>R: 일괄 저장, 만료 10초
            end
        end
    end
    A-->>B: 카메라별 최신 상태
```

[`useSnapshots`](../../frontend/src/analysis.jsx)가 한 요청에 여러 카메라를 묶는다. [`read_statuses`](../../backend/latest_status.py)는 이미지와 요약 요청을 분리한다. Redis에 장애가 나면 5초 동안 요약을 파일에서 직접 만든다. 이미지 캐시는 API 프로세스 안에서 최대 8개 카메라에 대해 채널별 최신 한 장만 유지한다. 최신 실행이 없는 채널은 `null`로 응답한다.
