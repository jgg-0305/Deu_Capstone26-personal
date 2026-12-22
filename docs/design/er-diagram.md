# PostgreSQL ER 다이어그램

[기술 기본 가이드](../technical-guide.md) · [클래스](class-diagram.md) · [시퀀스](sequence-diagram.md)

카메라 하나에서 여러 번 분석을 실행할 수 있다. **카메라 → 실행 → 사건** 순서로 따라가면 어느 시점의 모델과 설정으로 경보가 발생했는지 찾을 수 있다.

기준은 복원 커밋 `908fc71`에서 [마이그레이션 001~013](../../backend/migrations)과 [관리 명령](../../backend/manage.py)을 적용한 PostgreSQL이다. 테이블 20개와 외래 키 제약 25개를 네 그림으로 나눴다. 같은 이름의 상자는 같은 테이블이다. 각 상자에는 관계를 읽는 데 필요한 열만 표시했다.

- `||`은 정확히 하나, `o|`은 0개 또는 1개, `o{`는 0개 이상이다. 선 양쪽의 기호를 각 테이블 쪽에서 읽는다.
- `PK`는 기본 키, `FK`는 외래 키, `UK`는 고유 키다. 복합 키는 아래 본문에서 열의 조합을 확인한다. 실선은 부모 키가 자식의 기본 키에 포함되는 관계다.

## 1. 사용자와 영상 소스

```mermaid
erDiagram
    users ||..o{ auth_sessions : "로그인"
    users ||..o{ cameras : "소유"
    auth_sessions |o..o{ cameras : "웹캠 세션"
    auth_sessions ||..o{ kakao_oauth_states : "인증 요청"
    cameras ||--o| rtsp_camera_registrations : "직접 등록"
    cameras ||..o{ storage_deletions : "정리 예약"

    users {
        uuid id PK
        text username UK
        text role
        bool is_active
    }
    auth_sessions {
        uuid id PK
        uuid user_id FK
        timestamptz expires_at
        timestamptz revoked_at
    }
    kakao_oauth_states {
        text state_hash PK
        uuid session_id FK
        timestamptz expires_at
    }
    cameras {
        uuid id PK
        uuid owner_id FK
        uuid webcam_session_id FK
        text source_type
        text name
        timestamptz deleted_at
    }
    rtsp_camera_registrations {
        uuid camera_id PK, FK
        text auth_token
    }
    storage_deletions {
        uuid id PK
        uuid camera_id FK
        text filename
        text status
    }
```

`cameras`에는 파일·샘플·웹캠·RTSP가 함께 들어간다. 삭제되지 않은 소스에만 소유자별 이름 중복 제한이 적용된다. 웹캠은 조회 시 로그인 세션까지 확인한다. 허용 목록으로 등록한 RTSP는 별도의 직접 등록 행이 없어도 된다. 파일의 삭제 요청과 물리 삭제 결과는 [저장 공간 관리 코드](../../backend/storage.py)에서 구분한다.

## 2. 분석 요청, 실행과 모델

```mermaid
erDiagram
    cameras ||..o{ analysis_jobs : "분석 요청"
    cameras ||..o{ inference_runs : "실행 이력"
    inference_runs |o..o| analysis_jobs : "시작 후 연결"
    inference_runs ||--o{ run_models : "실행별 역할"
    model_artifacts ||..o{ run_models : "등록된 가중치"
    users ||--o{ behavior_uploads : "업로드 소유"
    model_artifacts ||--o{ behavior_uploads : "행동 모델"

    analysis_jobs {
        uuid id PK
        uuid camera_id FK
        uuid run_id FK, UK
        text status
        float8 threshold
        jsonb settings
    }
    inference_runs {
        uuid id PK
        uuid camera_id FK
        text status
        jsonb config_snapshot
        timestamptz lease_expires_at
    }
    run_models {
        uuid run_id PK, FK
        text role PK, FK
        uuid model_artifact_id FK
    }
    model_artifacts {
        uuid id PK
        text role
        text name
        text sha256 UK
    }
    behavior_uploads {
        uuid owner_id PK, FK
        uuid artifact_id PK, FK
        text filename
    }
```

- `analysis_jobs`는 대기 요청이다. 실행 전에는 `run_id`가 비어 있다. 작업 큐를 거치지 않은 실행도 허용하므로 양쪽 모두 선택 관계다.
- 부분 고유 인덱스로 카메라당 `queued / claimed` 요청 하나와 `starting / running / stopping` 실행 하나를 각각 허용한다. 시작할 때 [API](../../backend/api.py)의 `start_run`이 요청과 카메라, 선점 토큰을 맞춘다.
- `run_models`의 기본 키는 `(run_id, role)`이다. `(model_artifact_id, role)`로 모델과 역할이 함께 맞는지 검사한다. 상품·가방 보조 모델의 해시는 워커 진단의 `auxiliary_models`에서도 확인한다.

## 3. 사건과 검토, 영상 근거

```mermaid
erDiagram
    inference_runs ||..o{ detection_events : "발생"
    run_models |o..o{ detection_events : "점수 출처"
    inference_runs ||..o{ media_assets : "영상 파일"
    detection_events ||--o{ event_media : "사건 링크"
    media_assets ||--o{ event_media : "영상 링크"
    detection_events ||..o{ event_reviews : "검토 이력"
    users ||..o{ event_reviews : "검토자"

    detection_events {
        uuid id PK
        uuid run_id FK
        text producer_event_key
        text event_type
        text detection_method
        text score_model_role FK
        float8 model_score
        text rule_code
        int8 source_time_ms
    }
    media_assets {
        uuid id PK
        uuid run_id FK
        text kind
        text storage_key UK
        text status
    }
    event_media {
        uuid event_id PK, FK
        uuid media_asset_id PK, FK
        uuid run_id FK
    }
    event_reviews {
        uuid id PK
        uuid event_id FK
        uuid reviewer_id FK
        text decision
    }
```

- `(run_id, producer_event_key)`가 고유하다. 같은 경보를 재전송하면 API가 본문 해시를 비교한다. 모델 점수의 출처는 `(run_id, score_model_role)`로 해당 실행의 `run_models`를 참조한다. 규칙 경보에는 모델 점수가 없을 수 있다.
- `event_media`의 두 외래 키는 각각 `(event_id, run_id)`와 `(media_asset_id, run_id)`다. 서로 다른 실행의 사건과 클립을 연결할 수 없다. 클립 생성이 늦거나 실패해도 사건 행은 남을 수 있다.
- 영상 내 시점은 `source_time_ms`, 워커가 감지한 시각은 `detected_at`, 서버 수신 시각은 `received_at`이다. RTSP 반복 시험은 영상 표본으로 원본 시각을 다시 맞춘다.

## 4. 알림과 인증 계정

```mermaid
erDiagram
    users ||..o{ oauth_accounts : "계정 연결"
    users ||..o{ notification_deliveries : "수신자"
    oauth_accounts ||..o{ notification_deliveries : "발송 계정"
    detection_events ||..o{ notification_deliveries : "발송 요청"
    detection_events ||--o| kakao_event_images : "임시 사진"

    oauth_accounts {
        uuid id PK
        uuid user_id FK
        text provider
        bool is_enabled
    }
    notification_deliveries {
        uuid id PK
        uuid event_id FK
        uuid recipient_user_id FK
        uuid oauth_account_id FK
        text channel FK
        text status
        int4 attempt_count
    }
    kakao_event_images {
        uuid event_id PK, FK
        bytea jpeg
        timestamptz expires_at
    }
```

발송 대상은 `(oauth_account_id, recipient_user_id, channel)`을 통해 계정 소유자와 제공자까지 일치해야 한다. `(event_id, recipient_user_id, channel)`의 고유 제약으로 같은 수신자에게 같은 사건의 발송 요청이 중복 등록되는 것을 막는다. [발송 프로세스](../../backend/kakao_notify.py)는 등록된 요청을 따로 처리한다. 사진에는 만료 시각이 있다.

## 독립 테이블과 확인 방법

외래 키가 없는 두 테이블도 운영에 쓰인다. `analysis_worker_presence`는 워커의 마지막 생존 보고를 한 행에 보관한다. `schema_migrations`는 적용한 파일명·SHA-256·적용 시각을 보관한다. Redis는 관제 요약을 빠르게 조회하는 데만 쓰이며 위 관계의 원본은 PostgreSQL에 있다.

아래 읽기 전용 쿼리를 마이그레이션한 개발 DB에서 실행하면 그림의 관계를 확인할 수 있다. 복합 외래 키도 한 행씩 나온다.

```sql
SELECT conrelid::regclass AS child_table,
       confrelid::regclass AS parent_table,
       pg_get_constraintdef(oid) AS definition
FROM pg_constraint
WHERE contype = 'f' AND connamespace = current_schema()::regnamespace
ORDER BY 1, 2, 3
```
