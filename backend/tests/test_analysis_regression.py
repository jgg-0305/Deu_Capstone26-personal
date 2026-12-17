# 분석 워커의 기존 동작을 회귀 검증한다. 대체 검출기와 영상 프레임을 사용해 사건 기준, RTSP 시각, 상품 진단과 사건 중복 처리를
# 확인한다.
"""원본 GUI의 판정 기준과 웹 분석 상태 전달을 검증한다."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import Mock, patch
from weakref import ref

import numpy as np
from torch import nn

from backend.api import AnalysisInput
from backend import auxiliary_models
from backend.worker import (
    EventEpisodes, RtspFrameBacklog, RtspMediaClock, analyze, create_behavior_buffer,
    create_human_tracker, load_yolo_detector, rtsp_frames, publish_snapshot, snapshot_preview,
    _release_warmup_memory, _warm_frame_detector, _reacquire_slots,
)
from core.article_tracking import ArticleTracker, RepeatedPocketMotion, applicable_article_evidence
from core.bag_transfer import BagTransferTracker
from core.kpt_behavior_classifier import TrackBehaviorBuffer
from core.theft_monitor import TheftMonitor
from core.tracking_geometry import match_keypoints


class AnalysisRegressionTests(unittest.TestCase):
    def test_first_unobserved_track_saves_one_delayed_pose_frame(self):
        tracks = []
        pending = RtspFrameBacklog(5, 1 / 3)
        with patch("backend.worker.RtspFrameBacklog", return_value=pending), \
                patch("backend.worker.Thread"), patch("backend.worker.time.monotonic", return_value=10.):
            with rtsp_frames(Mock(), "/run/test", "lease", reserve_slots=lambda: _reacquire_slots(tracks)) as frames:
                pending.append(("miss", 1000, 8.18, 1))
                next(frames)
                tracks.append({"observed": False, "missing_frames": 1})
                pending.append(("next", 1333, 8.51, 1))
                pending.append(("late", 1667, 8.82, 1))
                pending.append(("fresh", 2000, 9.16, 1))
                self.assertEqual(next(frames), ("next", 1333))
                tracks[0]["missing_frames"] = 2
                self.assertEqual(next(frames), ("fresh", 2000))

    def test_shared_metal_warmup_retries_failure_and_skips_duplicate_camera_calls(self):
        detector = Mock()
        detector.detect.side_effect = [RuntimeError("warmup"), [], [], []]
        with self.assertRaises(RuntimeError):
            _warm_frame_detector(detector, None, True)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda _: _warm_frame_detector(detector, None, True), range(4)))
        self.assertEqual(detector.detect.call_count, 2)
        _warm_frame_detector(detector, None, False)
        _warm_frame_detector(detector, None, False)
        self.assertEqual(detector.detect.call_count, 4)

    def test_preview_releases_fhd_and_preserves_original_coordinates_and_jpeg(self):
        api = Mock()
        frame = np.random.default_rng(7).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
        original = ref(frame)
        args = ([{"track_id": 1, "bbox": [0, 0, 960, 540]}], {1: [(960, 540, .9)]}, {},
                [{"cls": 1, "bbox": [960, 540, 1920, 1080]}], set(), 1, 1234, 3., None, False, {"buffers": {}})
        publish_snapshot(api, "/run", {}, "id", frame, *args)
        expected = api.request.call_args.args[-1]["snapshot"]
        preview = snapshot_preview(frame)
        del frame
        self.assertIsNone(original())
        self.assertEqual(preview.shape, (360, 640, 3))
        self.assertIs(snapshot_preview(preview), preview)
        publish_snapshot(api, "/run", {}, "id", preview, *args, source_shape=(1080, 1920))
        actual = api.request.call_args.args[-1]["snapshot"]
        for key in ("image", "people", "objects", "width", "height"):
            self.assertEqual(actual[key], expected[key])
        self.assertEqual(actual["people"][0]["points"], [[.5, .5, .9]])

    def test_mac_warmup_releases_idle_pages_once_and_tolerates_missing_symbol(self):
        _release_warmup_memory.cache_clear()
        self.addCleanup(_release_warmup_memory.cache_clear)
        with patch("gc.collect"), patch("ctypes.CDLL") as library:
            _release_warmup_memory()
            _release_warmup_memory()
            library.return_value.malloc_zone_pressure_relief.assert_called_once_with(None, 0)
            _release_warmup_memory.cache_clear()
            library.side_effect = OSError()
            _release_warmup_memory()

    def test_metal_cameras_reuse_only_the_verified_behavior_weights(self):
        def create(index):
            return create_behavior_buffer("model.pt", "verified", metal=True, max_missing=10 + index)

        with patch.object(TrackBehaviorBuffer, "_build_and_load", side_effect=lambda _: nn.Identity()) as load:
            with ThreadPoolExecutor(max_workers=4) as pool:
                buffers = list(pool.map(create, range(4)))
            load.assert_called_once_with("model.pt")
            self.assertTrue(all(b.model is buffers[0].model for b in buffers))
            self.assertFalse(buffers[0].model.training)
            self.assertEqual([b.max_missing for b in buffers], [10, 11, 12, 13])
            buffers[0].update([{"track_id": 1, "bbox": [0, 0, 10, 10]}], {1: np.ones((17, 3))})
            self.assertEqual([b.progress(1)["valid"] for b in buffers], [1, 0, 0, 0])
            self.assertIsNot(buffers[0].model, create_behavior_buffer("model.pt", "new", metal=True).model)
            self.assertIsNot(buffers[0].model, create_behavior_buffer("model.pt", "verified", metal=False).model)
            previous = ref(buffers[0].model)
            del buffers
            gc.collect()
            self.assertIsNone(previous())

    def test_metal_cameras_reuse_embedder_but_keep_separate_track_ids(self):
        with patch("core.tracker.DeepSort", side_effect=lambda **kw: Mock(embedder=kw.get("embedder", Mock()))) as init:
            with ThreadPoolExecutor(max_workers=4) as pool:
                cameras = list(pool.map(lambda _: create_human_tracker(metal=True), range(4)))
            self.assertEqual(sum("embedder" not in call.kwargs for call in init.call_args_list), 1)
            self.assertEqual(len({id(c.tracker) for c in cameras}), 4)
            embedder = cameras[0].tracker.embedder
            self.assertTrue(all(c.tracker.embedder is embedder for c in cameras))
            self.assertIsNot(create_human_tracker(metal=False).tracker.embedder, embedder)

    def test_rtsp_pocket_frames_survive_a_backlog_only_in_the_current_connection(self):
        # 동일 연결의 보호·미보호 시간 만료와 새 연결로 바뀌는 경우를 함께 비교한다.
        for protected, generation, expected in ((True, 1, 1000), (False, 1, 1333), (True, 2, 2000)):
            with self.subTest(protected=protected, generation=generation):
                pending = RtspFrameBacklog(5, 1 / 3)
                with patch("backend.worker.RtspFrameBacklog", return_value=pending), patch("backend.worker.Thread"):
                    with rtsp_frames(Mock(), "/run/test", "lease", keep_pending=lambda _: protected) as frames:
                        pending.append(("first", 666, monotonic(), 1))
                        self.assertEqual(next(frames), ("first", 666))
                        now = monotonic()
                        for pts, age in ((1000, 1.40), (1333, .98), (1667, .74), (2000, .08), (2333, .02)):
                            pending.append(("frame", pts, now - age, generation))
                        if generation != 1:
                            self.assertEqual(next(frames), (None, expected))
                        self.assertEqual(next(frames), ("frame", expected))

    def test_rtsp_overflow_evicts_unprotected_frames_before_active_evidence(self):
        for generation, time, expected, dropped in (
                (1, 1.65, [667, 1000, 1667, 2000, 2333], 1333),
                (1, 1.80, [1000, 1333, 1667, 2000, 2333], 667),
                (2, 1.65, [2333], None)):
            with self.subTest(generation=generation, time=time):
                pending = RtspFrameBacklog(5, 1 / 3)
                for tick, pts in enumerate((667, 1000, 1333, 1667, 2000)):
                    pending.append(("frame", pts, tick / 3, 1))
                replaced, discarded, preserved = pending.append(("frame", 2333, time, generation), (1, 1000))
                self.assertEqual(replaced, 5 if generation == 2 else 0)
                self.assertEqual(discarded, dropped)
                self.assertEqual(preserved, dropped == 1333)
                self.assertEqual([pending.pop()[1] for _ in expected], expected)
                self.assertIsNone(pending.peek())

    def test_rtsp_backlog_drops_an_unprotected_arrival_when_all_pending_frames_are_protected(self):
        pending = RtspFrameBacklog(5, 1 / 3)
        for tick, pts in enumerate((333, 667, 1000, 1333, 1667)):
            pending.append(("frame", pts, tick / 3, 1))
        self.assertEqual(pending.append(("frame", 2000, 1.65, 1), (1, 1667)), (0, 2000, True))
        self.assertEqual([pending.pop()[1] for _ in range(5)], [333, 667, 1000, 1333, 1667])

    def test_rtsp_reserves_consecutive_pocket_observations_during_slow_inference(self):
        pending = RtspFrameBacklog(5, 1 / 3)
        slots = Mock(return_value=0)
        with patch("backend.worker.RtspFrameBacklog", return_value=pending), \
                patch("backend.worker.Thread"), patch("backend.worker.time.monotonic", return_value=10.) as clock:
            with rtsp_frames(Mock(), "/run/test", "lease", reserve_slots=slots) as frames:
                pending.append(("first", 1000, 8., 1))
                self.assertEqual(next(frames), ("first", 1000))
                slots.return_value = 5
                for step in range(1, 6):
                    pending.append((step, 1000 + round(step * 1000 / 3), 8.2 + step / 3, 1))
                self.assertEqual(next(frames), (1, 1333))
                # 1.23초간 두 번째 상품을 분석하는 사이에도 다음 실측은 수신 대기열에 남는다.
                for step in range(6, 10):
                    pending.append((step, 1000 + round(step * 1000 / 3), 8.2 + step / 3, 1))
                clock.return_value = 11.23
                slots.return_value = 4
                self.assertEqual(next(frames), (2, 1667))
                self.assertEqual([pending.pop()[0] for _ in range(4)], [3, 4, 5, 9])

    def test_rtsp_pocket_reservation_expires_and_cannot_cross_connections(self):
        pending = RtspFrameBacklog(5, 1 / 3)
        for step in range(1, 6):
            pending.append((step, step * 1000 / 3, step / 3, 1))
        pending.reserve(1, 0, 5)
        self.assertEqual(pending.append((6, 2000, 3.1, 1))[1], 1000 / 3)
        pending.append(("new", 0, 3.2, 2))
        self.assertFalse(pending.reserved(1, 1000))
        self.assertFalse(pending.reserved(2, 0))

    def test_rtsp_keeps_fresh_frames_in_order_even_if_more_frames_are_waiting(self):
        pending = RtspFrameBacklog(5, 1 / 3)
        stats = {}
        with patch("backend.worker.RtspFrameBacklog", return_value=pending), patch("backend.worker.Thread"):
            with rtsp_frames(Mock(), "/run/test", "lease", frame_stats=stats) as frames:
                pending.append(("frame", 333, monotonic(), 1))
                self.assertEqual(next(frames), ("frame", 333))
                now = monotonic()
                for pts, age in ((666, 1.12), (1000, .91), (1333, .48), (1667, .15)):
                    pending.append(("frame", pts, now - age, 1))
                self.assertEqual([next(frames) for _ in range(3)],
                                 [("frame", 1000), ("frame", 1333), ("frame", 1667)])
        self.assertEqual(stats["stale_dropped"], 1)

    def test_rtsp_rescues_the_first_of_two_late_consecutive_source_slots(self):
        pending = RtspFrameBacklog(5, 1 / 3)
        stats = {}
        with patch("backend.worker.RtspFrameBacklog", return_value=pending), patch("backend.worker.Thread"):
            with rtsp_frames(Mock(), "/run/test", "lease", frame_stats=stats) as frames:
                now = monotonic()
                pending.append(("first", 333, now - 1.90, 1))
                self.assertEqual(next(frames), ("first", 333))
                # 666ms 프레임은 이미 수신 대기열에서 유실됐다.
                for pts, age in ((1000, 1.58), (1333, 1.24), (1667, .89)):
                    pending.append(("frame", pts, now - age, 1))
                self.assertEqual(next(frames), ("frame", 1000))
                self.assertEqual(next(frames), ("frame", 1667))
        self.assertEqual(stats["stale_kept_continuity"], 1)
        self.assertEqual(stats["stale_dropped"], 1)

    def test_rtsp_keeps_first_new_article_after_a_stalled_bag_approach(self):
        # 이동 중 가방을 본 뒤 상품이 두 슬롯 동안 검출되지 않은 상태를 재현한다.
        for saw_bag in (True, False):
            with self.subTest(saw_bag=saw_bag):
                transfer = BagTransferTracker(recover_compressed=True)
                detector = Mock()
                detector.detect.return_value = {1: [((20, 40, 60, 90), .8)]} if saw_bag else {}
                points = np.zeros((17, 3))
                person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
                appearance = np.array([1., 0.], np.float32)
                for slot, x in enumerate((90, 78, None, None)):
                    items = []
                    if x is not None:
                        points[9] = (x, 45, .95)
                        items = [((x - 2, 43, x + 2, 47), .5, appearance)]
                    self.assertFalse(transfer.update([person], items, slot / 3, None, detector))

                self.assertFalse(transfer.waiting_for_bag_observation(4 / 3))
                self.assertEqual(transfer.waiting_for_bag_observation(5 / 3), saw_bag)
                self.assertFalse(transfer.waiting_for_bag_observation(2.))
                pending = RtspFrameBacklog(5, 1 / 3)
                stats = {}
                with patch("backend.worker.RtspFrameBacklog", return_value=pending), \
                        patch("backend.worker.Thread"), patch("backend.worker.time.monotonic", return_value=10.):
                    with rtsp_frames(Mock(), "/run/test", "lease", frame_stats=stats,
                                     keep_pending=transfer.waiting_for_bag_observation) as frames:
                        pending.append(("last", 1000, 8., 1))
                        self.assertEqual(next(frames), ("last", 1000))
                        # 같은 연결에서 두 장이 연달아 일반 보관 시간 1초를 넘었다.
                        for pts, age in ((1334, 1.501), (1667, 1.140), (2000, .828), (2334, .503)):
                            pending.append(("frame", pts, 10. - age, 1))
                        self.assertEqual(next(frames), ("frame", 1667 if saw_bag else 2000))
                self.assertEqual(stats["stale_dropped"], 1 if saw_bag else 2)
                if saw_bag:
                    # 이전 궤적의 관측 수를 물려받지 않고 새 실측으로 시작한다.
                    points[9] = (48, 45, .95)
                    self.assertFalse(transfer.update([person], [((46, 43, 50, 47), .5, appearance)],
                                                     1.667, None, detector))
                    self.assertEqual(transfer.items[1].observations, 1)
                    self.assertEqual(transfer.trace["seeded"], [1])

    def test_metal_model_sharing_is_scoped_to_the_artifact_and_settings(self):
        factory = Mock(side_effect=lambda *args, **kwargs: Mock())

        def load(size, artifact="model-1", metal=True, metal_fp16=False):
            return load_yolo_detector(factory, "local.pt", artifact, metal=metal,
                                      metal_fp16=metal_fp16, imgsz=size)

        with ThreadPoolExecutor(max_workers=4) as pool:
            cameras = list(pool.map(load, [480] * 4))
        self.assertTrue(all(detector is cameras[0] for detector in cameras))
        factory.assert_called_once_with("local.pt", imgsz=480)
        self.assertEqual(cameras[0].model.add_callback.call_count, 2)
        self.assertIsNot(cameras[0], load(640))
        self.assertIsNot(cameras[0], load(480, artifact="model-2"))
        self.assertIsNot(cameras[0], load(480, metal=False))
        half = load(480, metal_fp16=True)
        self.assertIsNot(cameras[0], half)
        self.assertTrue(half.half)
        self.assertIs(half, load(480, metal_fp16=True))
        previous = ref(cameras[0])
        del cameras
        gc.collect()
        self.assertIsNone(previous())

    def test_article_model_prefers_the_bundled_default_and_respects_explicit_override(self):
        expected = auxiliary_models.ROOT / "model" / "article-occlusion-expanded.pt"
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"CCTV_ARTICLE_MODEL": ""}):
            old = Path(directory) / "article.pt"
            old.touch()
            with patch.object(auxiliary_models, "MODEL_DIR", Path(directory)):
                self.assertEqual(auxiliary_models.article_model_path(), expected)
                with patch.dict(os.environ, {"CCTV_ARTICLE_MODEL": str(old)}):
                    self.assertEqual(auxiliary_models.article_model_path(), old)
                with patch.dict(os.environ, {"CCTV_ARTICLE_MODEL": str(old.with_name("missing.pt"))}):
                    self.assertIsNone(auxiliary_models.article_model_path())

    def test_article_trace_distinguishes_detection_link_and_concealment(self):
        points = np.zeros((17, 3), dtype=np.float32)
        points[9] = (40, 60, 1)
        points[11] = (40, 60, 1)
        people = [{"track_id": 1, "bbox": (0, 0, 100, 100), "keypoints": points}]
        appearance = np.ones(8, dtype=np.float32)
        tracker = ArticleTracker(strict_concealment=True)

        self.assertEqual(tracker.update(people, [((85, 85, 95, 95), .8, appearance)], 0), {})
        self.assertEqual(tracker.trace["detections"], 1)
        self.assertEqual(tracker.trace["linked"], 0)
        self.assertEqual(tracker.trace["rejections"]["distance"], 1)

        self.assertEqual(tracker.update(people, [((35, 55, 45, 65), .8, appearance)], 1 / 3), {})
        self.assertEqual(tracker.trace["linked"], 1)
        self.assertEqual(tracker.trace["hands"][0]["result"], "linked")

        self.assertEqual(tracker.update(people, [], 2 / 3), {})
        self.assertEqual(tracker.trace["hands"][0]["result"], "concealment_rejected")
        self.assertFalse(tracker.trace["hands"][0]["carry_conditions"])

    def test_live_vandalism_needs_two_new_predictions_at_the_same_threshold(self):
        model = nn.Identity()
        model.behavior_input_config = {"sample_fps": 3}
        with patch.object(TrackBehaviorBuffer, "_build_and_load", return_value=model):
            buffer = TrackBehaviorBuffer("unused", seq_len=1, stride=1, device="cpu",
                                         abn_conf_thr=.9, theft_confirmation_threshold=.9,
                                         verify_live_vandalism=True)
        track = {"track_id": 1, "bbox": [0, 0, 100, 100]}
        features = {1: np.ones(34, np.float32)}
        damage = np.array([.03, 0., .97, 0., 0., 0., 0., 0.], np.float32)
        normal = np.array([.99, 0., .01, 0., 0., 0., 0., 0.], np.float32)
        with patch.object(buffer, "_infer", side_effect=[damage, normal, damage, damage]):
            self.assertEqual(buffer.update([track], {}, 0., features=features)[1][0], 0)
            self.assertEqual(buffer.progress(1)["state"], "uncertain")
            self.assertEqual(buffer.update([track], {}, 0., features=features)[1][0], 0)
            self.assertEqual(buffer.update([track], {}, 1 / 3, features=features)[1][0], 0)
            self.assertEqual(buffer.update([track], {}, 2 / 3, features=features)[1][0], 0)
            self.assertEqual(buffer.update([track], {}, 1., features=features)[1][0], 2)

    def test_rtsp_capture_bursts_keep_the_encoder_frame_spacing(self):
        clock = RtspMediaClock(3)
        actual = [clock.timestamp(tick, 0, arrival) for tick, arrival in
                  ((8, 1200), (9, 1210), (10, 1212), (10, 2200), (12, 2530))]
        for i, timestamp in enumerate(actual):
            self.assertAlmostEqual(timestamp, 1200 + i * 1000 / 3)

    def test_bag_rule_resumes_display_without_creating_another_event(self):
        episodes = EventEpisodes()
        rule = (1, "theft_suspected", "rule")
        self.assertEqual(episodes.started([rule], 1000, {1: 3.0}), [rule])
        self.assertEqual(episodes.started([], 1333, {1: 3.0}), [])
        self.assertEqual(episodes.started([rule], 3000, {1: 3.0}), [])
        self.assertEqual(episodes.started([], 3333), [])
        self.assertEqual(episodes.started([rule], 5000, {1: 7.0}), [rule])

    def test_confirmed_bag_transfer_survives_only_unsupported_smoking_scores(self):
        points = np.zeros((17, 3))
        points[0] = (50, 10, .99)
        points[9] = (50, 70, .99)
        track = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
        args = ({1: (4, .88)}, {1}, [track])
        self.assertEqual(applicable_article_evidence(*args), {1})
        self.assertFalse(applicable_article_evidence(*args, supported_smoking=set()))
        self.assertEqual(applicable_article_evidence(*args, supported_smoking=set(), conventional_active={1}), {1})
        self.assertEqual(applicable_article_evidence(*args, supported_smoking=set(), bag_suspects={1}), {1})
        self.assertFalse(applicable_article_evidence(*args, supported_smoking={1}, bag_suspects={1}))
        points[9] = (50, 11, .99)
        self.assertFalse(applicable_article_evidence(*args, supported_smoking=set(), bag_suspects={1}))

    def test_a_new_bag_transfer_is_reported_once_during_an_older_theft_prediction(self):
        episodes = EventEpisodes()
        track = {"track_id": 1}
        predictions = {1: (6, .95)}
        self.assertEqual(applicable_article_evidence(predictions, {1}, [track]), set())
        self.assertEqual(applicable_article_evidence(predictions, {1}, [track], bag_suspects={1}), {1})
        rule = (1, "theft_suspected", "rule")
        model = (1, "theft_suspected", "model")
        self.assertEqual(episodes.started([model], 1000), [model])
        for timestamp in (1500, 2000, 2500, 3000):
            self.assertEqual(episodes.started([model], timestamp), [])
        self.assertEqual(episodes.started([rule], 3500, {1: 5.5}), [rule])
        self.assertEqual(episodes.started([rule], 4000, {1: 5.5}), [])

    def test_bag_evidence_close_to_the_first_alert_does_not_create_a_duplicate(self):
        episodes = EventEpisodes()
        rule = (1, "theft_suspected", "rule")
        model = (1, "theft_suspected", "model")
        self.assertEqual(episodes.started([model], 1000), [model])
        self.assertEqual(episodes.started([rule], 1500, {1: 3.5}), [])
        self.assertEqual(episodes.started([rule], 3200, {1: 3.5}), [])

    def test_a_new_reach_with_an_article_can_restart_a_continuous_theft_event(self):
        motion = RepeatedPocketMotion()
        episodes = EventEpisodes()
        model = (1, "theft_suspected", "model")
        points = np.zeros((17, 3))
        points[11:13] = [(45, 55, .9), (55, 55, .9)]
        track = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
        self.assertEqual(episodes.started([model], 1000), [model])
        points[9] = (82, 48, .9)
        self.assertFalse(motion.update([track], [], {1}, 4.))
        self.assertFalse(motion.update([track], [], {1}, 13 / 3))
        points[9] = (55, 55, .9)
        self.assertFalse(motion.update([track], [], {1}, 14 / 3))
        article = [((53, 53, 59, 59), .45, None)]
        repeat = motion.update([track], article, {1}, 5.)
        self.assertEqual(episodes.started([model], 5000, repeated_pockets=repeat), [model])
        self.assertFalse(motion.update([track], article, {1}, 16 / 3))
        self.assertEqual(episodes.started([model], 5333), [])

    def test_stand_timeout_is_saved_once_when_the_same_track_reappears(self):
        monitor = TheftMonitor()
        episodes = EventEpisodes()
        rule = (2, "theft_suspected", "rule")
        points = np.zeros((17, 3), dtype=np.float32)
        points[9] = [10, 10, .9]
        objects = [{"cls": 0, "bbox": [0, 0, 20, 20]}, {"cls": 1, "bbox": [50, 0, 70, 20]}]

        def update(seconds, visible=True):
            tracks = [{"track_id": 2}] if visible else []
            suspects = monitor.update(tracks, {2: points}, objects, source_seconds=seconds, include_lost=True)
            candidates = {rule: {"rule_code": "stand_pos"}} if suspects else {}
            return suspects, episodes.started(candidates, round(seconds * 1000), stand_episodes=monitor.theft_episodes)

        self.assertEqual(update(0), ({}, []))
        self.assertEqual(update(.33), ({}, []))
        points[9, 0] = 35
        self.assertEqual(update(5), ({2: True}, [rule]))
        self.assertEqual(update(6, visible=False), ({}, []))
        self.assertEqual(update(12), ({2: True}, []))
        self.assertEqual(monitor.theft_episodes, {2: 5})

        article = {rule: {"rule_code": "article_trajectory"}}
        episodes.started({}, 13000, stand_episodes=monitor.theft_episodes)
        self.assertEqual(episodes.started(article, 14000, stand_episodes=monitor.theft_episodes), [rule])

    def test_live_stand_timeout_does_not_confirm_from_disappearance(self):
        objects = [{"cls": 0, "bbox": [0, 0, 20, 20]}, {"cls": 1, "bbox": [50, 0, 70, 20]}]
        for confirm_on_loss in (True, False):
            monitor = TheftMonitor(confirm_on_loss=confirm_on_loss)
            points = np.zeros((17, 3), dtype=np.float32)
            points[9] = [10, 10, .9]
            person = {"track_id": 3}

            def update(seconds, tracks):
                return monitor.update(tracks, {3: points}, objects, source_seconds=seconds, include_lost=True)

            with self.subTest(confirm_on_loss=confirm_on_loss):
                self.assertEqual(update(46., [person]), {})
                self.assertEqual(update(46.5, [person]), {})
                points[9, 0] = 35
                self.assertEqual(update(49., [person]), {})
                for i in range(15):
                    self.assertEqual(update(49.5 + .4 * i, []), {})
                expected = {3: True} if confirm_on_loss else {}
                self.assertEqual(update(56., []), expected)
                self.assertEqual(update(56.5, [person]), expected)

    def test_theft_handoff_keeps_one_incident_per_track(self):
        episodes = EventEpisodes()
        rule = (1, "theft_suspected", "rule")
        model = (1, "theft_suspected", "model")
        other = (2, "theft_suspected", "model")
        self.assertEqual(episodes.started([rule, model], 1000), [rule])
        self.assertEqual(episodes.started([rule], 1333), [])
        self.assertEqual(episodes.started([], 1667), [])
        self.assertEqual(episodes.started([model, other], 2000), [other])
        self.assertEqual(episodes.started([model], 2333), [])
        self.assertEqual(episodes.started([rule], 4000), [rule])
        episodes.reset()
        self.assertEqual(episodes.started([model], 100), [model])

    def test_overlapping_tracks_keep_original_keypoint_mapping(self):
        points = np.ones((17, 3))
        tracks = [{"track_id": i, "bbox": [0, 0, 40, 60]} for i in (1, 2)]
        result = match_keypoints(tracks, [{"bbox": [0, 0, 40, 60], "keypoints": points}])
        self.assertIs(result[1], points)
        self.assertIs(result[2], points)

    def run_video(self, probability, sample_fps=None, threshold=.50, event_threshold=.60):
        calls = []
        frames = 40
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        tracks = [{"track_id": 1, "bbox": [0, 0, 40, 60]}]
        points = np.ones((17, 3), dtype=np.float32)

        @contextmanager
        def source(run, camera_id, api, path, lease):
            run['total_frames'] = frames
            yield ((frame, i * 40) for i in range(frames))

        def request(method, path, body=None):
            calls.append((path, body))
            if path == '/runs':
                return {'id': 'test-run', 'lease_token': 'test-lease', 'source_type': 'sample'}

        api = Mock(request=request)
        if np.ndim(probability):
            probabilities = np.asarray(probability, dtype=np.float32)
        else:
            probabilities = np.zeros(8, dtype=np.float32)
            probabilities[0], probabilities[6] = 1 - probability, probability
        pose = Mock(is_pose=True)
        pose.detect.return_value = [{'bbox': tracks[0]['bbox'], 'keypoints': points}]
        detector = Mock(names={0: 'stand', 1: 'pos'})
        detector.detect.return_value = []
        tracker = Mock()
        tracker.update.return_value = tracks
        rule = Mock()
        rule.update.return_value = set()
        behavior_model = nn.Identity()
        if sample_fps is not None:
            behavior_model.behavior_input_config = {'sample_fps': sample_fps}
        model_paths = {'pose': '', 'object': '', 'behavior': ''}
        model_ids = {role: f'test-{role}' for role in model_paths}
        with patch('backend.worker.verified_models', return_value=(model_paths, model_ids)), \
             patch('backend.worker.source_frames', source), \
             patch('backend.worker.HumanDetector', return_value=pose), \
             patch('backend.worker.ObjectDetector', return_value=detector), \
             patch('backend.worker.HumanTracker', return_value=tracker), \
             patch('backend.worker.TheftMonitor', return_value=rule), \
             patch.object(TrackBehaviorBuffer, '_build_and_load', return_value=behavior_model), \
             patch.object(TrackBehaviorBuffer, '_infer', return_value=probabilities):
            analyze(api, 'test-camera', threshold, {'id': 'test-job', 'claim_token': 'test-claim',
                                                   'settings': {'event_threshold': event_threshold}})
        self.assertEqual(detector.detect.call_count, frames)
        return calls

    def test_eighty_percent_anomaly_is_visible_and_saved(self):
        calls = self.run_video(.8)
        snapshots = [body['snapshot'] for path, body in calls if path.endswith('/snapshot')]
        final = snapshots[-1]
        self.assertEqual(final['phase'], 'completed')
        self.assertEqual(final['people'][0]['label'], 6)
        self.assertAlmostEqual(final['people'][0]['score'], .8, places=6)
        self.assertEqual(final['inference_count'], 3)
        self.assertEqual(final['pose_count'], 40)
        self.assertEqual(final['people'][0]['buffer']['collected'], 30)
        self.assertEqual(final['people'][0]['buffer']['state'], 'classified')
        events = [body for path, body in calls if path.endswith('/events')]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['event_type'], 'theft_suspected')
        self.assertEqual(events[0]['source_frame_index'], 29)
        self.assertAlmostEqual(events[0]['model_score'], .8, places=6)

    def test_display_and_recording_thresholds_are_separate(self):
        calls = self.run_video(.55)
        final = [body['snapshot'] for path, body in calls if path.endswith('/snapshot')][-1]
        self.assertEqual(final['people'][0]['label'], 6)
        self.assertFalse(any(path.endswith('/events') for path, _ in calls))
        self.assertEqual(AnalysisInput().detection_interval, 1)
        self.assertEqual(AnalysisInput().detection_confidence, .4)

    def test_worker_respects_checkpoint_sample_fps(self):
        calls = self.run_video(.8, sample_fps=3)
        final = [body['snapshot'] for path, body in calls if path.endswith('/snapshot')][-1]
        self.assertEqual(final['inference_count'], 0)
        self.assertEqual(final['pose_count'], 40)
        self.assertEqual(final['behavior_sample_fps'], 3)
        self.assertEqual(final['people'][0]['buffer']['collected'], 5)
        self.assertFalse(any(path.endswith('/events') for path, _ in calls))

    def test_worker_does_not_publish_weak_normal_as_confirmed_normal(self):
        calls = self.run_video([.4, 0, 0, 0, .3, 0, .3, 0])
        final = [body['snapshot'] for path, body in calls if path.endswith('/snapshot')][-1]
        person = final['people'][0]
        self.assertIsNone(person['label'])
        self.assertIsNone(person['score'])
        self.assertEqual(person['buffer']['state'], 'uncertain')
        self.assertEqual(person['buffer']['candidate']['label'], 0)
        self.assertFalse(any(path.endswith('/events') for path, _ in calls))

    def test_defaults_require_ninety_percent_for_model_events(self):
        defaults = AnalysisInput()
        self.assertEqual((defaults.threshold, defaults.event_threshold), (.9, .9))
        calls = self.run_video(.8, threshold=defaults.threshold, event_threshold=defaults.event_threshold)
        final = [body['snapshot'] for path, body in calls if path.endswith('/snapshot')][-1]
        self.assertIsNone(final['people'][0]['label'])
        self.assertAlmostEqual(final['people'][0]['buffer']['theft_score'], .8, places=6)
        self.assertFalse(any(path.endswith('/events') for path, _ in calls))


if __name__ == '__main__':
    unittest.main()
