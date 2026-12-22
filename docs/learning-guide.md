# 기술 학습 실습

[기술 기본 가이드](technical-guide.md) · [실험과 선택 근거](design/rtsp-experiments.md) · [설치 절차](../README.md#설치와-실행)

**질문 하나로 시작한다.** cam03에서 상품이 손에 연결됐는데 왜 도난 의심 사건이 저장되지 않았을까? 먼저 기록만으로 확인할 수 있는 사실을 찾고, 원인을 구분하는 테스트를 실행한다. 마지막에 DB에서 사건과 클립을 따로 확인한다.

저장소 루트에서 실행한다. 실습 1은 Python 3.12 표준 라이브러리만 사용한다. 실습 2부터는 [웹·워커 설치](../README.md#설치와-실행)를 마치고 가상환경을 활성화한다. Windows PowerShell은 `.\.venv-web\Scripts\Activate.ps1`, macOS는 `source .venv-web/bin/activate`를 사용한다.

## 실습 1. 라벨에서 검출률 다시 계산하기

```bash
python docs/experiments/20261222/check_results.py
```

[원본 시각으로 정렬한 경보](experiments/20261222/theft_alarms.csv)에서 1회차 cam01을 찾는다. 31.400초와 33.067초 경보를 먼저 종이에 분류해 본다. [구간별 결과](experiments/20261222/intervals.csv)와 비교한다.

- 31.400초는 `26 ≤ t < 33`에 들어간다. 33.067초는 뒤 구간이 시작하는 34초보다 이르므로 라벨 밖이다.
- 2회차 cam00의 28.400초와 30.400초는 같은 구간에 있다. 경보를 두 번 기록해도 검출은 한 건이다.
- 8회 합계는 도난 구간 96개 중 68개 검출, 28개 누락, 정상 구간 오탐 0개, 라벨 밖 9개다. 정상 라벨이 없는 시간까지 오탐이 없다고 결론 내릴 수는 없다.

**스스로 확인하기** — 1회차 cam03 39–45초에는 몇 장이 빠졌을까? `target`과 `processed`가 모두 18이므로 0장이다. 이 사례에서 조사할 다음 단계는 사람 ID, 관절, 행동 점수와 상품 규칙이다. CSV만으로 어느 단계에서 탈락했는지는 알 수 없다.

## 실습 2. 15 fps 영상이 3 fps 분석으로 바뀌는 과정

```bash
python -m pip install -r backend/requirements-test.txt
python -m unittest -v backend.tests.test_rtsp_shared.SharedRtspTests.test_analysis_cadence_selects_every_fifth_frame_of_a_15_fps_source
python -m unittest -v backend.tests.test_analysis_regression.AnalysisRegressionTests.test_rtsp_overflow_evicts_unprotected_frames_before_active_evidence
```

[`AnalysisCadence.take`](../backend/rtsp_shared.py)는 영상의 표시 시각을 기준으로 초당 세 구간을 만든다. 15 fps의 첫 1초가 일정하게 도착하면 0번부터 세어 0·5·10번 인덱스가 선택된다. 나머지 열두 장은 처음부터 분석 대상에서 제외된다.

[`RtspFrameBacklog`](../backend/worker.py)는 선택된 프레임을 추론 직전까지 보관한다. 가득 찬 상태에서 새 표본이 들어오면 **대기열 초과**, 다음 프레임을 꺼낼 때 너무 오래 기다린 표본을 교체하면 **시간 초과**다. 보호 중인 표본과 연결 세대에 따라 버리는 위치가 달라진다.

[회차별 CSV](experiments/20261222/rounds.csv)에서 4회차를 읽는다. 목표 648장 중 워커가 648장을 받았고 대기열 초과 58장과 시간 초과 72장을 빼면 518장이다. `consecutive_missing`은 연이어 빠진 장수이므로 다시 빼면 이중 계산이 된다.

## 실습 3. 추적 유지와 실제 관절 관측 구분하기

```bash
python -m unittest -v backend.tests.test_tracking_continuity.TrackingContinuityTests.test_lost_person_produces_no_prediction_and_long_gap_requires_new_window
python -m unittest -v backend.tests.test_theft_confirmation.TheftConfirmationTests.test_live_theft_keeps_confirmation_across_missing_source_frames_only
```

1. [`HumanTracker.update`](../core/tracker.py)에서 확정된 ID와 `observed`를 확인한다. 한동안 같은 ID가 남아 있어도 이번 화면에서 실제로 관절이 보였다는 보장은 없다.
2. [`TrackBehaviorBuffer.update`](../core/kpt_behavior_classifier.py)에서 같은 시각의 중복 입력, 영상이 통째로 빠진 경우, 분석했지만 관절이 보이지 않는 경우를 나누어 읽는다. 빈 슬롯에는 이전 관절을 복제하지 않는다.
3. [`_encode`](../core/kpt_behavior_classifier.py)는 관절 17개의 x·y를 인물 상자 기준으로 정규화해 34개 값을 만든다. [HandFusion](../core/hand_behavior.py)은 손목 주변 영상과 움직임 특징도 사용한다. 3 fps에서 30슬롯은 약 10초 분량이다. 실제 수집률과 추론 주기에 따라 첫 판정 시각은 달라질 수 있다.

**점검 질문** — 여러 사람이 지나갈 때 외형이 비슷하다는 이유로 ID를 이어도 될까? 잘못 연결하면 앞사람의 행동 근거를 뒷사람에게 넘길 수 있다. `LiveTracker._match`에서 검출 수, 최근 미배정 트랙, 실측 위치를 확인하는 순서를 찾아본다.

## 실습 4. 모델 점수와 규칙 후보 구분하기

```bash
python -m unittest -v backend.tests.test_theft_confirmation.TheftConfirmationTests.test_near_threshold_theft_only_schedules_checks_and_cannot_confirm
```

테스트는 같은 입력에서 마지막 점수만 0.93과 0.89로 바꾼다. 이 조기 확인 경로에서는 직전 0.92와 새 점수 중 낮은 값이 0.90 이상이어야 한다. 0.89 분기는 재확인 기회가 생겨도 도난으로 확정되지 않는다.

상품 쪽은 [클래스 그림](design/class-diagram.md)과 함께 다음 순서로 읽는다.

| 질문 | 확인할 코드나 기록 |
| --- | --- |
| 손에 든 대상이 실제로 검출됐나? | `article_trace`의 `regular_detections`, `compact_detections`와 `trajectory` |
| 같은 사람과 연결됐나? | `track_id`, `observed`, 손목 좌표와 직전 실측 상품 상자 |
| 이동과 가림 조건을 통과했나? | [ArticleTracker](../core/article_tracking.py), [BagTransferTracker](../core/bag_transfer.py)와 `raw_suspects` |
| 흡연 등과 충돌했나? | `applicable_article_evidence` 전후의 `raw_suspects`와 `accepted_suspects` |
| 새 사건으로 인정됐나? | `EventEpisodes.started`의 직전 후보와 규칙별 시작값, [API의 ingest](../backend/api.py) |

여기서 모델 점수가 비어 있는 `rule` 경보는 `rule_code`와 `evidence`를 확인한다. 모델의 신뢰도와 상품 이동에 관한 규칙은 서로 다른 근거다.

### 손에 연결된 상품이 경보로 이어지지 않는 경우

아래 두 테스트는 손목 좌표와 상품 상자를 직접 지정한다. 실제 cam03 영상을 재생하지 않고도 한 번의 손목 연결과 가방 재확인이 판정에 어떤 영향을 주는지 확인할 수 있다.

```bash
python -m unittest -v backend.tests.test_analysis_regression.AnalysisRegressionTests.test_article_trace_distinguishes_detection_link_and_concealment
python -m unittest -v backend.tests.test_bag_transfer.BagTransferTests.test_open_bag_visible_at_disappearance_requires_a_second_bag_observation
```

[첫 번째 테스트](../backend/tests/test_analysis_regression.py)에서 손목과 골반은 모두 (40, 60)에 고정한다. [`ArticleTracker.update`](../core/article_tracking.py)의 `trace`가 아래 순서로 바뀌는 이유를 따라가 보자.

| 영상 시각 | 입력 | 기록과 해석 |
| --- | --- | --- |
| 0초 | 상품 중심 (90, 90) | `detections=1`이지만 손목에서 멀어 `linked=0`이다. `rejections.distance`가 1이 된다. |
| 1/3초 | 상품 중심 (40, 60) | `linked=1`이고 새 궤적의 `hits=1`이다. 아직 상품이 이동한 기록은 없다. |
| 2/3초 | 상품 상자 없음 | `carry_conditions=false`로 `concealment_rejected`가 남는다. 한 번 보인 뒤 사라진 상품에는 운반 근거가 부족하다. |

[두 번째 테스트](../backend/tests/test_bag_transfer.py)는 상품이 이동한 뒤 사라지는 순간 처음 열린 가방이 보이는 경우다. [`BagTransferTracker.update`](../core/bag_transfer.py)에서 `rim_disappearance`를 찾는다. 같은 시각에 가방 상자가 두 개 있어도 한 번의 관측이다. 다음 슬롯에 같은 가방의 검출 점수가 0.80이면 이 테스트는 ID 1을 반환하고, 0.25이면 후보가 비어 있다. 이 점수는 가방 검출에 쓰며 행동 모델 경보의 90% 기준은 그대로 유지된다.

실제 기록을 볼 때는 같은 실행에서 `track_id`와 손목 번호를 맞춰 본다. [워커](../backend/worker.py)의 `article_trace`에서 `trajectory.hands`의 결과가 `confirmed`라면 `raw_suspects`와 `accepted_suspects`를 차례로 확인한다. 두 목록에 모두 남은 ID는 `EventEpisodes.started`에서 직전 경보와 같은 동작으로 묶였는지 확인한다.

## 실습 5. DB와 캐시의 역할 확인하기

임시 스키마를 생성할 수 있는 별도 개발 DB의 접속 문자열을 `CCTV_TEST_DATABASE_URL`에 넣어야 다음 통합 테스트가 실행된다. 이 값이 없으면 `skipped`로 표시된다. Redis 장애와 카카오 전송은 테스트 대역으로 재현한다.

```bash
python -m unittest -v backend.tests.test_storage_cleanup.StorageCleanupTests.test_preview_reuses_only_current_file_and_run
python -m unittest -v backend.tests.test_storage_cleanup.StorageCleanupTests.test_batch_snapshot_checks_ownership_and_falls_back_when_redis_is_down
python -m unittest -v backend.tests.test_storage_cleanup.StorageCleanupTests.test_kakao_live_event_is_queued_once_and_sent_without_network
```

[ER 다이어그램](design/er-diagram.md)을 보면서 개발 DB의 pgAdmin 쿼리 도구에서 아래 SQL을 실행한다. 영상 분석 기록이 없는 새 DB는 결과가 비어도 정상이다.

```sql
SELECT r.id AS run_id, r.status, r.started_at,
       r.config_snapshot ->> 'behavior_threshold' AS behavior_threshold,
       r.config_snapshot ->> 'event_threshold' AS event_threshold,
       count(e.id) AS theft_alerts,
       count(e.id) FILTER (WHERE EXISTS (
           SELECT 1 FROM event_media em
           JOIN media_assets m ON m.id = em.media_asset_id AND m.run_id = em.run_id
           WHERE em.event_id = e.id AND m.kind = 'clip'
             AND m.status = 'ready' AND m.deleted_at IS NULL
       )) AS alerts_with_clip
FROM inference_runs r
LEFT JOIN detection_events e
  ON e.run_id = r.id AND e.deleted_at IS NULL AND e.event_type = 'theft_suspected'
GROUP BY r.id
ORDER BY r.started_at DESC
LIMIT 10
```

`LEFT JOIN`으로 사건이 없는 실행을 남기고 `EXISTS`로 클립을 확인하면 한 사건에 영상이 여럿 연결돼도 사건 수가 늘어나지 않는다. 결과의 `theft_alerts`는 경보 수다. 실습 1의 검출 수를 구하려면 원본 시각을 맞추고 라벨에 따라 다시 묶어야 한다.

## 심화 과제

- [시퀀스 그림](design/sequence-diagram.md)에서 Redis가 중단될 때 파일에서 다시 읽는 경로와 사건을 DB에 쓰는 경로를 표시한다.
- [실험 기록](design/rtsp-experiments.md)에서 24/24를 달성한 두 실행의 프레임 수와 재시험 결과를 비교한다. 다음 실험에서는 변경 조건 한 가지, 고정할 항목, 검출·오탐과 지연 지표를 먼저 정한다.
- [행동 모델 재학습](../train/behavior_repair/README.md)에서 학습·검증 촬영 묶음의 분리 방법을 읽는다. 재학습 결과를 비교할 때는 같은 추적 입력을 재생하는 검사와 실제 RTSP 부하 시험을 구분해 기록한다.
