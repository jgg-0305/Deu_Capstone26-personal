# 영상 분석 클래스 다이어그램

[기술 기본 가이드](../technical-guide.md) · [ER](er-diagram.md) · [시퀀스](sequence-diagram.md)

웹 관제 워커의 실행 단위는 [`analyze()`](../../backend/worker.py)다. 이 함수가 검출기와 추적기를 만들고 매 프레임 결과를 전달한다. 그림의 ◆는 객체가 보관하는 상태, 점선 화살표는 호출 또는 사용, 방향 없는 점선은 워커나 API를 거친 간접 관계, 빈 삼각형은 상속을 뜻한다. 메서드의 인수는 생략했다.

## RTSP 수신과 분석 대기열

```mermaid
classDiagram
    direction TB
    class Sources {
        +acquire()
        +release()
        +recording()
        +close()
    }
    class Source {
        +generation
        +receive()
        +next_frame()
        +next_analysis_frame()
        +recording()
    }
    class AnalysisCadence {
        +take()
    }
    class Frame {
        +sequence
        +generation
        +pts
        +received
        +analysis_parts()
        +jpeg()
    }
    class Encoded {
        +pts
        +dts
        +keyframe
        +position
    }
    class RtspFrameBacklog {
        +reserve()
        +append()
        +pop()
        +peek()
    }
    Sources "1" *-- "0..*" Source : URL별 연결
    Source ..> AnalysisCadence : 분석 시각 선택
    Source "1" *-- "0..2" Frame : 미리보기와 분석 표본
    Source "1" *-- "0..*" Encoded : 녹화용 패킷
    RtspFrameBacklog .. Frame : 바이트 전송
```

1. [`Sources.acquire()`](../../backend/rtsp_shared.py)는 같은 URL의 미리보기와 분석 요청이 수신기를 공유하도록 한다. `release()` 후 이용자가 없어지면 유휴 시간까지 대기한다.
2. `Source.receive()`는 최신 미리보기와 `AnalysisCadence.take()`가 고른 분석 프레임을 구분한다. 같은 프레임을 두 곳에서 참조할 수도 있다. 녹화에는 압축 패킷 `Encoded`를 쓴다.
3. [`analysis_frames()`](../../backend/live.py)가 헤더와 영상 바이트를 전송한다. 워커의 [`rtsp_frames()`](../../backend/worker.py)는 이를 읽어 최대 5장까지 보관한다. 두 프로세스 사이에서 Python 객체를 직접 공유하지 않는다.

## 사람 ID와 관절 시계열

```mermaid
classDiagram
    direction LR
    class HumanDetector {
        +detect_live()
        +detect_batch()
    }
    class MetalSubmissionQueue {
        +turn()
    }
    class HumanTracker {
        +update()
        +warmup_live()
    }
    class LiveTracker {
        +predict()
        +torso_signature()
    }
    class TrackBehaviorBuffer {
        +update()
        +progress()
        +rule_candidates()
        +theft_recheck_slots()
        +reset()
    }
    class KeypointLSTM {
        +forward()
    }
    class KeypointLSTMv2 {
        +forward()
    }
    class HandFusion {
        +forward()
    }
    HumanDetector ..> MetalSubmissionQueue : Metal 제출
    HumanTracker ..> LiveTracker : 연속성 옵션
    Tracker <|-- LiveTracker
    TrackBehaviorBuffer ..> KeypointLSTM : 기본 구조
    TrackBehaviorBuffer ..> KeypointLSTMv2 : 주의 가중치
    TrackBehaviorBuffer ..> HandFusion : 손 주변 특징
```

| 순서 | 담당 코드 | 다음 단계로 보내는 값 |
| --- | --- | --- |
| 1 | [HumanDetector](../../core/detector.py) | 사람별 상자와 17개 관절. Metal에서는 검출 작업들이 제출 차례를 공유한다. |
| 2 | [HumanTracker](../../core/tracker.py) | DeepSORT의 확정 트랙, `track_id`, 실제 관측 여부. 연속성 옵션에서는 내부 추적기에 `LiveTracker`를 쓴다. |
| 3 | [match_keypoints](../../core/tracking_geometry.py) | 트랙 ID에 대응하는 관절. 인접한 사람의 관절이 섞이면 이후 행동 이력도 바뀐다. |
| 4 | [TrackBehaviorBuffer](../../core/kpt_behavior_classifier.py) | 트랙별 행동과 점수. 저장된 가중치의 구조에 맞는 모델 하나를 사용한다. |

`behavior_rgb`를 선택한 실행은 별도 [장면 분류기](../../core/rgb_behavior_classifier.py)를 사용한다. 이때 인물별 관절 버퍼와 상품 검출 경로는 사용하지 않는다.

## 손에 든 상품에서 사건 후보까지

```mermaid
classDiagram
    direction TB
    class ArticleDetector {
        +detect_with_compact_views()
        +recover_near_wrist()
    }
    class ArticleTracker {
        +needs_frame()
        +wrist_estimates()
        +update()
        +pocket_recheck_slots()
    }
    class Carry {
        +hits
        +observed_wrist
        +pocket_misses
    }
    class PocketRecheck {
        +observations
        +missing
    }
    class BagTransferTracker {
        +update()
        +initial_link_slots()
        +bag_recheck_slots()
    }
    class BagDetector {
        +detect()
    }
    class ArticleMotion {
        +observations
        +entered_bag
    }
    class RimDisappearance {
        +bag
        +slot
    }
    ArticleTracker "1" *-- "0..*" Carry : 운반 중인 상품
    Carry "1" *-- "0..1" PocketRecheck : 주머니 재확인
    BagTransferTracker "1" *-- "0..*" ArticleMotion : 가방 접근 궤적
    ArticleMotion "1" *-- "0..2" RimDisappearance : 입구 가림과 소실
    BagTransferTracker ..> BagDetector : 필요할 때 검출
    ArticleDetector .. ArticleTracker : 손목 예상 위치와 검출 상자
```

- [상품 추적](../../core/article_tracking.py)에서 손목 연결은 이동을 추적할 출발점이다. 골반 근처로 이동했는지, 재관측과 소실 조건을 충족했는지 별도로 검사한다.
- [가방 추적](../../core/bag_transfer.py)은 가방 접근·진입과 입구 가림을 별도 상태로 관리한다. 가방 모델과 상품 모델, 포즈 m이 준비된 경우에 이 경로를 구성한다.
- 워커는 `applicable_article_evidence()`로 다른 행동 후보와의 충돌을 검사한다. `article_trace.raw_suspects`와 `accepted_suspects`를 비교하면 이 단계에서 제외된 ID를 찾을 수 있다.

## 사건 저장과 관제 표시

```mermaid
classDiagram
    direction LR
    class TheftMonitor {
        +update()
        +theft_episodes()
    }
    class EventEpisodes {
        +started()
        +reset()
    }
    class WorkerClient {
        +request()
        +copy_clip()
        +upload_clip()
    }
    class LiveSnapshotPublisher {
        +submit()
        +run()
        +close()
    }
    class LiveEventClips {
        +push()
        +start()
        +save()
    }
    class LatestStatusCache {
        +read()
        +preview()
    }
    EventEpisodes .. TheftMonitor : 가판대 사건 시작값
    LiveSnapshotPublisher "1" *-- "1" WorkerClient : 전송 전용 세션
    LiveEventClips ..> WorkerClient : 클립 복사와 업로드 콜백
    LiveSnapshotPublisher .. LatestStatusCache : 스냅샷 파일
```

[가판대 규칙](../../core/theft_monitor.py), 상품 규칙, 모델 출력을 워커가 후보로 합친 뒤 `EventEpisodes.started()`가 새 사건을 추린다. 사건은 `WorkerClient.request()`로 API에 먼저 등록한다. [클립 처리](../../backend/event_clips.py)와 미리보기 전송은 별도 스레드에서 진행한다. 미리보기 대기열이 한 장으로 제한돼도 이미 등록한 사건은 유지된다.

[LatestStatusCache](../../backend/latest_status.py)는 API 프로세스 안에서 동작한다. `read()`는 이미지 없는 요약을 Redis에서 일괄 조회하고 `preview()`는 같은 버전의 미리보기 파일을 요청할 때 프로세스 메모리의 객체를 재사용한다.
