"""새 추론 창에서 도난을 다시 확인하는 절차와 보조 규칙을 검증한다. 상품과 손 연결, 검출이 잠시 끊긴 경우, 근거 만료와 다른 행동의 확인
조건을 함께 검사한다.
"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from core.article_tracking import (
    ArticleDetector, ArticleTracker, SmokingMotionEvidence, article_appearance, merge_article_views,
)
from core.kpt_behavior_classifier import TrackBehaviorBuffer


def distribution(theft):
    return np.array([1. - theft, 0., 0., 0., 0., 0., theft, 0.], dtype=np.float32)


class TheftConfirmationTests(unittest.TestCase):
    def test_post_gap_probe_needs_two_consecutive_live_scores(self):
        model = torch.nn.Identity()
        model.behavior_input_config = {"sample_fps": 3}
        track = {"track_id": 1, "bbox": [0, 0, 100, 100]}
        features = {1: np.ones(34, dtype=np.float32)}
        for first, second, skip, expected in ((.94, .96, False, 6), (.89, .96, False, 0),
                                               (.94, .89, False, 0), (.94, .96, True, 0)):
            with patch.object(TrackBehaviorBuffer, "_build_and_load", return_value=model):
                buffer = TrackBehaviorBuffer("unused", seq_len=10, stride=5, device="cpu", abn_conf_thr=.9,
                                             theft_confirmation_threshold=.9, fast_theft_confirmation=True,
                                             max_source_gap_seconds=2.)
            with patch.object(buffer, "_infer", side_effect=map(distribution, [0., first, second])):
                for slot in [*range(6), 9, 10, 11]:
                    out = buffer.update([track], {}, slot / 3, features=features)
                self.assertEqual(out[1][0], 0)
                self.assertEqual(buffer.theft_recheck_slots(), int(first >= .9))
                result = buffer.update([track], {}, (13 if skip else 12) / 3, features=features)
                self.assertEqual(result[1][0], expected)
                self.assertEqual(buffer.theft_recheck_slots(), 0)

    def test_delayed_high_theft_keeps_original_check_time_and_requires_two_scores(self):
        model = torch.nn.Identity()
        model.behavior_input_config = {"sample_fps": 3}
        track = {"track_id": 1, "bbox": [0, 0, 100, 100]}
        features = {1: np.ones(34, dtype=np.float32)}
        for score in (.89, .92):
            with patch.object(TrackBehaviorBuffer, "_build_and_load", return_value=model):
                buffer = TrackBehaviorBuffer("unused", seq_len=10, stride=5, device="cpu", abn_conf_thr=.9,
                                             theft_confirmation_threshold=.9, fast_theft_confirmation=True)
            # 정상 창에서 시작해 EMA가 단일 후보만으로 확정되지 않게 한다.
            with patch.object(buffer, "_infer", side_effect=map(distribution, [0., .938, score])) as infer:
                for slot in range(14):
                    buffer.update([track], {}, slot / 3, features=features)
                # 14, 15번 슬롯 유실 후 16번에서 정기 추론을 보충한다.
                for _ in range(2):
                    self.assertEqual(buffer.update([track], {}, 16 / 3, features=features)[1][0], 0)
                    self.assertEqual(buffer.theft_recheck_slots(), 1)
                self.assertEqual(infer.call_count, 2)
                result = buffer.update([track], {}, 17 / 3, features=features)
                self.assertEqual(result[1][0], 6 if score >= .9 else 0)
                self.assertEqual(buffer.theft_recheck_slots(), 0)

    def test_metal_article_warmup_runs_once_for_both_hands(self):
        with patch("ultralytics.YOLO") as load, patch.object(ArticleDetector, "_predict") as predict:
            load.return_value.overrides = {"imgsz": 256}
            load.return_value.predictor = None
            detector = ArticleDetector("article.pt")
            detector.device = "mps"
            detector.warmup_live()
            detector.model.predictor = object()
            detector.warmup_live()
            self.assertEqual([len(call.args[0]) for call in predict.call_args_list], [1, 2, 3, 6])
            for call in predict.call_args_list:
                self.assertTrue(call.kwargs["fast"])
                self.assertTrue(all(crop.shape == (256, 256, 3) for crop in call.args[0]))

    def test_live_dropped_stride_recovers_once_and_keeps_original_schedule(self):
        model = torch.nn.Identity()
        model.behavior_input_config = {"sample_fps": 3}
        track = {"track_id": 1, "bbox": [0, 0, 100, 100]}
        features = {1: np.ones(34, dtype=np.float32)}
        for missing_person in (False, True):
            with self.subTest(missing_person=missing_person):
                with patch.object(TrackBehaviorBuffer, "_build_and_load", return_value=model):
                    buffer = TrackBehaviorBuffer("unused", seq_len=5, stride=5, device="cpu",
                                                 theft_confirmation_threshold=.9, fast_theft_confirmation=True)
                with patch.object(buffer, "_infer", return_value=distribution(.1)) as infer:
                    for slot in range(4):
                        buffer.update([track], {}, slot / 3, features=features)
                    if missing_person:
                        buffer.update([], {}, 4 / 3)
                    for slot in range(5, 9):
                        buffer.update([track], {}, slot / 3, features=features)
                        self.assertEqual(infer.call_count, 0 if missing_person else 1)
                    buffer.update([track], {}, 9 / 3, features=features)
                    self.assertEqual(infer.call_count, 1 if missing_person else 2)

    def test_rtsp_early_theft_check_survives_a_dropped_source_slot(self):
        model = torch.nn.Identity()
        model.behavior_input_config = {"sample_fps": 3}
        with patch.object(TrackBehaviorBuffer, "_build_and_load", return_value=model):
            buffer = TrackBehaviorBuffer("unused", seq_len=5, stride=5, device="cpu", abn_conf_thr=.9,
                                         theft_confirmation_threshold=.9, fast_theft_confirmation=True)
        track = {"track_id": 1, "bbox": [0, 0, 100, 100]}
        features = {1: np.ones(34, dtype=np.float32)}
        with patch.object(buffer, "_infer", side_effect=map(distribution, [0., .95, .94])) as infer:
            for slot in range(10):
                buffer.update([track], {}, slot / 3, features=features)
            self.assertTrue(buffer.waiting_for_theft_confirmation(10 / 3))
            self.assertEqual(buffer.update([track], {}, 11 / 3, features=features)[1][0], 0)
            self.assertEqual(buffer.update([track], {}, 12 / 3, features=features)[1][0], 6)
            self.assertEqual(infer.call_count, 3)

    def test_live_theft_keeps_confirmation_across_missing_source_frames_only(self):
        for saw_absence, expected in ((False, 6), (True, 0)):
            with self.subTest(saw_absence=saw_absence):
                model = torch.nn.Identity()
                model.behavior_input_config = {"sample_fps": 3}
                with patch.object(TrackBehaviorBuffer, "_build_and_load", return_value=model):
                    buffer = TrackBehaviorBuffer("unused", seq_len=10, stride=5, device="cpu",
                                                 abn_conf_thr=.9, theft_confirmation_threshold=.9,
                                                 fast_theft_confirmation=True)
                person = {"track_id": 1, "bbox": [0, 0, 100, 100]}
                features = {1: np.ones(34, dtype=np.float32)}
                with patch.object(buffer, "_infer", side_effect=map(distribution, [0., .96, .97])):
                    for slot in range(15):
                        buffer.update([person], {}, slot / 3, features=features)
                    if saw_absence:
                        self.assertEqual(buffer.update([], {}, 15 / 3), {})
                    buffer.update([person], {}, 18 / 3, features=features)
                    result = buffer.update([person], {}, 19 / 3, features=features)
                    self.assertEqual(result[1][0], expected)

    def test_near_threshold_theft_only_schedules_checks_and_cannot_confirm(self):
        for confidence, expected in ((.93, 6), (.89, 0)):
            with self.subTest(confidence=confidence):
                model = torch.nn.Identity()
                model.behavior_input_config = {"sample_fps": 3}
                with patch.object(TrackBehaviorBuffer, "_build_and_load", return_value=model):
                    buffer = TrackBehaviorBuffer("unused", seq_len=5, stride=5, device="cpu",
                                                 abn_conf_thr=.9, theft_confirmation_threshold=.9,
                                                 fast_theft_confirmation=True)
                track = {"track_id": 1, "bbox": [0, 0, 100, 100]}
                features = {1: np.ones(34, dtype=np.float32)}
                scores = [.834, .78, .79, .92, confidence]
                with patch.object(buffer, "_infer", side_effect=map(distribution, scores)) as infer:
                    for slot in range(8):
                        result = buffer.update([track], {}, slot / 3, features=features)
                        self.assertEqual(result.get(1, (0, 0.))[0], 0)
                    self.assertEqual(infer.call_count, 4)
                    self.assertEqual(buffer.update([track], {}, 8 / 3, features=features)[1][0], expected)
                    self.assertEqual(infer.call_count, 5)

    def test_rtsp_theft_checks_a_new_window_early_without_lowering_the_threshold(self):
        for early_score, missed, expected_calls in ((.94, False, 3), (.89, False, 3), (.94, True, 2)):
            with self.subTest(early_score=early_score, missed=missed):
                model = torch.nn.Identity()
                model.behavior_input_config = {"sample_fps": 3}
                with patch.object(TrackBehaviorBuffer, "_build_and_load", return_value=model):
                    buffer = TrackBehaviorBuffer("unused", seq_len=5, stride=5, device="cpu",
                                                 abn_conf_thr=.9, theft_confirmation_threshold=.9,
                                                 fast_theft_confirmation=True)
                track = {"track_id": 1, "bbox": [0, 0, 100, 100]}
                features = {1: np.ones(34, dtype=np.float32)}
                with patch.object(buffer, "_infer",
                                  side_effect=[distribution(0.), distribution(.95),
                                               distribution(early_score), distribution(.93)]) as infer:
                    for slot in range(10):
                        result = buffer.update([track], {}, slot / 3, features=features)
                    self.assertEqual(result[1][0], 0)
                    self.assertEqual(buffer.update([track], {}, 9 / 3, features=features)[1][0], 0)
                    buffer.update([] if missed else [track], {}, 10 / 3, features=features)
                    buffer.update([track], {}, 11 / 3, features=features)
                    result = buffer.update([track], {}, 12 / 3, features=features)
                    self.assertEqual(infer.call_count, expected_calls)
                    self.assertEqual(result[1][0], 6 if early_score >= .9 and not missed else 0)
                    if not missed and early_score < .9:
                        buffer.update([track], {}, 13 / 3, features=features)
                        self.assertEqual(buffer.update([track], {}, 14 / 3, features=features)[1][0], 6)

    def test_early_theft_evidence_is_used_when_the_next_check_is_also_regular(self):
        for final_score, expected in ((.92, 6), (.89, 0)):
            with self.subTest(final_score=final_score):
                model = torch.nn.Identity()
                model.behavior_input_config = {"sample_fps": 3}
                with patch.object(TrackBehaviorBuffer, "_build_and_load", return_value=model):
                    buffer = TrackBehaviorBuffer("unused", seq_len=10, stride=5, device="cpu", abn_conf_thr=.9,
                                                 theft_confirmation_threshold=.9, fast_theft_confirmation=True)
                track = {"track_id": 1, "bbox": [0, 0, 100, 100]}
                features = {1: np.ones(34, dtype=np.float32)}
                with patch.object(buffer, "_infer", side_effect=map(distribution, [.834, .94, final_score])):
                    for slot in range(10):
                        buffer.update([track], {}, slot / 3, features=features)
                    self.assertTrue(buffer.waiting_for_theft_confirmation(10 / 3))
                    self.assertEqual(buffer.update([track], {}, 13 / 3, features=features)[1][0], 0)
                    result = buffer.update([track], {}, 14 / 3, features=features)[1]
                    self.assertEqual(result[0], expected)
                    if expected:
                        self.assertAlmostEqual(result[1], final_score)

    def test_live_inference_resumes_on_the_next_real_observation_after_a_missed_stride(self):
        model = torch.nn.Identity()
        model.behavior_input_config = {"sample_fps": 3}
        with patch.object(TrackBehaviorBuffer, "_build_and_load", return_value=model):
            buffer = TrackBehaviorBuffer("unused", seq_len=3, stride=2, device="cpu",
                                         abn_conf_thr=.9, theft_confirmation_threshold=.9,
                                         retry_missed_stride=True)
        track = {"track_id": 1, "bbox": [0, 0, 100, 100]}
        features = {1: np.ones(34, dtype=np.float32)}
        with patch.object(buffer, "_infer", return_value=distribution(.98)) as infer:
            for slot in (0, 1, 2):
                buffer.update([track], {}, slot / 3, features=features)
            buffer.update([], {}, 3 / 3)
            infer.assert_not_called()
            buffer.update([track], {}, 4 / 3, features=features)
            buffer.update([track], {}, 5 / 3, features=features)
            infer.assert_called_once()
            buffer.update([track], {}, 6 / 3, features=features)
            self.assertEqual(infer.call_count, 2)

    def test_product_tracker_skips_grayscale_when_there_is_nothing_to_follow(self):
        tracker = ArticleTracker()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        with patch("core.article_tracking.cv2.cvtColor") as convert:
            self.assertEqual(tracker.update([], [], 0., frame=frame), {})
        convert.assert_not_called()

    def test_product_detector_reuses_identical_pixels_and_keeps_both_views(self):
        detector = ArticleDetector.__new__(ArticleDetector)
        detector.size = 160
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        points = np.tile([100., 100., .9], (17, 1))
        tracks = [{"bbox": [60, 60, 140, 140], "keypoints": points} for _ in range(2)]
        boxes = SimpleNamespace(data=torch.tensor([[32., 32., 96., 96., .8, 0.]]))
        with patch.object(detector, "_predict", return_value=[SimpleNamespace(boxes=boxes)]) as predict:
            regular, compact = detector.detect_with_compact_views(image, tracks)
        self.assertEqual(len(predict.call_args.args[0]), 1)
        self.assertEqual(len(regular), 1)
        self.assertEqual(len(compact), 1)
        self.assertEqual(regular[0][:2], compact[0][:2])

    def test_extended_hand_zoom_uses_the_existing_batch_and_rejects_background(self):
        detector = ArticleDetector.__new__(ArticleDetector)
        detector.size = 160
        image = np.zeros((480, 480, 3), dtype=np.uint8)
        image[213:227, 185:199] = 235
        points = np.zeros((17, 3))
        points[9], points[7], points[11] = (220, 220, .98), (300, 220, .98), (375, 220, .98)
        tracks = [{"bbox": [140, 20, 400, 420], "keypoints": points}]
        empty = SimpleNamespace(boxes=SimpleNamespace(data=torch.empty((0, 6))))
        # 중심 상품 한 개, 영역 가장자리의 배경 검출 한 개, 약한 검출 한 개.
        detail = SimpleNamespace(boxes=SimpleNamespace(data=torch.tensor([
            [64., 64., 96., 96., .6, 0.], [0., 0., 25., 25., .7, 0.], [32., 72., 50., 88., .3, 0.],
        ])))
        with patch.object(detector, "_predict", return_value=[empty] * 2 + [detail]) as predict:
            regular, compact = detector.detect_with_compact_views(image, tracks, near_transfer=True)
            predict.assert_called_once()
            self.assertEqual(len(predict.call_args.args[0]), 3)
            self.assertEqual(regular, [])
            self.assertEqual(len(compact), 1)
            self.assertEqual(compact[0][0], (183, 211, 201, 229))
            points[11] = (240, 230, .98)
            predict.return_value = [empty] * 3
            detector.detect_with_compact_views(image, tracks, near_transfer=True)
            self.assertEqual(len(predict.call_args.args[0]), 3)

    def test_requires_two_fresh_windows_and_clears_confirmation_on_gap(self):
        model = torch.nn.Identity()
        model.behavior_input_config = {"sample_fps": 3}
        with patch.object(TrackBehaviorBuffer, "_build_and_load", return_value=model):
            buffer = TrackBehaviorBuffer("unused", seq_len=3, stride=2, device="cpu",
                                         abn_conf_thr=.9, theft_confirmation_threshold=.9)
        track = {"track_id": 1, "bbox": [0, 0, 100, 100]}
        features = {1: np.ones(34, dtype=np.float32)}

        def update(index):
            return buffer.update([track], {}, index / 3, features=features)

        with patch.object(buffer, "_infer", side_effect=[distribution(v) for v in (0., .98, .99, .99)]):
            for i in range(5):
                update(i)
            self.assertEqual(update(5)[1][0], 0)
            self.assertEqual(update(5)[1][0], 0)
            update(6)
            label, score = update(7)[1]
            self.assertEqual(label, 6)
            self.assertAlmostEqual(score, .98)
            self.assertEqual(buffer.progress(1)["state"], "classified")
            buffer.update([], {}, 8 / 3)
            self.assertEqual(update(9)[1][0], 0)


    def test_abandonment_confirmation_requires_an_opt_in_and_two_distinct_windows(self):
        for enabled, low_reach in ((False, True), (True, False), (True, True)):
            with self.subTest(enabled=enabled, low_reach=low_reach):
                model = torch.nn.Identity()
                model.behavior_input_config = {"sample_fps": 3, "confirm_abandonment": enabled}
                with patch.object(TrackBehaviorBuffer, "_build_and_load", return_value=model):
                    buffer = TrackBehaviorBuffer("unused", seq_len=3, stride=2, device="cpu",
                                                 abn_conf_thr=.9, theft_confirmation_threshold=.9)
                track = {"track_id": 1, "bbox": [0, 0, 100, 100]}
                pose = np.full((17, 2), .5, dtype=np.float32)
                if low_reach:
                    pose[9, 1] = .7
                features = {1: pose.flatten()}
                abandon = np.array([.02, 0., 0., 0., 0., .98, 0., 0.], dtype=np.float32)
                with patch.object(buffer, "_infer", side_effect=[distribution(0.), abandon, abandon]):
                    for i in range(5):
                        buffer.update([track], {}, i / 3, features=features)
                    for i in (5, 5, 6):
                        self.assertEqual(buffer.update([track], {}, i / 3, features=features)[1][0], 0)
                    self.assertEqual(buffer.update([track], {}, 7 / 3, features=features)[1][0],
                                     5 if enabled and low_reach else 0)
                    self.assertAlmostEqual(buffer.progress(1)["theft_score"], 0.)


    def test_early_assault_requires_an_observed_nearby_person(self):
        for nearby in (False, True):
            with self.subTest(nearby=nearby):
                model = torch.nn.Identity()
                model.behavior_input_config = {"sample_fps": 3, "confirm_assault": True}
                with patch.object(TrackBehaviorBuffer, "_build_and_load", return_value=model):
                    buffer = TrackBehaviorBuffer("unused", seq_len=3, stride=2, device="cpu",
                                                 abn_conf_thr=.9, theft_confirmation_threshold=.9)
                person = {"track_id": 1, "bbox": [0, 0, 100, 100]}
                other = {"track_id": 2, "bbox": [45, 0, 145, 100], "observed": nearby}
                features = {1: np.ones(34, dtype=np.float32), 2: np.zeros(34, dtype=np.float32)}
                assault = np.array([.04, 0., 0., 0., 0., 0., 0., .96], dtype=np.float32)
                with patch.object(buffer, "_infer", side_effect=[distribution(0.), assault, assault]):
                    for i in range(8):
                        result = buffer.update([person, other], {}, i / 3, features=features)
                self.assertEqual(result[1][0], 7 if nearby else 0)

    def test_arson_specialist_requires_main_model_agreement(self):
        model = torch.nn.Identity()
        model.arson_specialist = torch.nn.Identity()
        model.behavior_input_config = {"sample_fps": 3}
        with patch.object(TrackBehaviorBuffer, "_build_and_load", return_value=model):
            buffer = TrackBehaviorBuffer("unused", seq_len=1, stride=1, device="cpu",
                                         abn_conf_thr=.9, theft_confirmation_threshold=.9)
        track = {"track_id": 1, "bbox": [0, 0, 100, 100]}
        features = {1: np.ones(34, dtype=np.float32)}
        arson = np.array([.35, 0., 0., .65, 0., 0., 0., 0.], dtype=np.float32)
        specialist = np.array([.07, 0., 0., .93, 0., 0., 0., 0.], dtype=np.float32)
        with patch.object(buffer, "_infer_model", return_value=specialist), \
             patch.object(buffer, "_infer", side_effect=[distribution(0.), arson]):
            self.assertEqual(buffer.update([track], {}, 0., features=features)[1][0], 0)
            buffer.reset()
            label, score = buffer.update([track], {}, 1 / 3, features=features)[1]
            self.assertEqual(label, 3)
            self.assertAlmostEqual(score, .93)


class ArticleContinuationTests(unittest.TestCase):
    def test_matching_views_count_once_and_continue_the_same_hand(self):
        points = np.zeros((17, 3))
        points[9] = [48, 50, .82]
        points[10] = [52, 50, .95]
        person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
        hist = np.ones(32, dtype=np.float32) / 32
        tracker = ArticleTracker(pocket_recovery=True, continuous_carry=True, include_conventional=True)
        regular = ((46, 44, 58, 56), .8, hist)
        compact = ((47, 44, 58, 56), .7, hist)
        detections, views = merge_article_views([], [compact])
        tracker.update([person], detections, 0., views=views)
        carry = tracker.tracks[(1, 10)]

        detections, views = merge_article_views([regular], [])
        tracker.update([person], detections, 1 / 3, views=views)
        self.assertIs(tracker.tracks[(1, 10)], carry)
        self.assertEqual(carry.hits, 2)

        detections, views = merge_article_views([regular], [compact])
        self.assertEqual(len(detections), 1)
        self.assertEqual(views, [{"regular", "compact"}])
        for _ in range(2):
            tracker.update([person], detections, 2 / 3, views=views)
        self.assertEqual(carry.hits, 3)
        self.assertEqual(set(tracker.tracks), {(1, 10)})

    def test_other_item_does_not_extend_carry_when_the_view_changes(self):
        points = np.zeros((17, 3))
        points[10] = [50, 50, .95]
        person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
        hist = np.ones(32, dtype=np.float32) / 32
        tracker = ArticleTracker(pocket_recovery=True, continuous_carry=True, include_conventional=True)
        compact = ((46, 46, 54, 54), .8, hist)
        regular = ((59, 46, 67, 54), .9, hist)
        detections, views = merge_article_views([], [compact])
        tracker.update([person], detections, 0., views=views)
        detections, views = merge_article_views([regular], [compact])
        self.assertEqual(len(detections), 2)
        detections, views = merge_article_views([regular], [])
        tracker.update([person], detections, 1 / 3, views=views)
        carry = tracker.tracks[(1, 10)]
        self.assertEqual((carry.hits, carry.observed_box), (1, compact[0]))
        self.assertEqual(tracker.trace["rejections"]["continuity"], 1)

    def test_wrist_projection_expires_without_renewing_product_evidence(self):
        points = np.zeros((17, 3))
        points[10] = [60, 50, .95]
        points[12] = [50, 65, .95]
        person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
        box = (55, 45, 65, 55)
        hist = np.ones(32, dtype=np.float32) / 32
        tracker = ArticleTracker(pocket_recovery=True, continuous_carry=True, strict_concealment=True)
        tracker.update([person], [(box, .8, hist)], 0.)
        tracker.update([person], [(box, .8, hist)], 1 / 3)

        for slot, wrist_x in ((2, 55), (3, 50)):
            points[10, 0] = wrist_x
            [(estimated, _)] = tracker.wrist_estimates([person], slot / 3, (100, 100, 3))
            self.assertEqual(estimated, (wrist_x - 5, 45, wrist_x + 5, 55))
            self.assertFalse(tracker.update([person], [], slot / 3))
            state = tracker.tracks[(1, 10)]
            self.assertEqual((state.hits, state.last, state.box), (2, 1 / 3, box))

        self.assertEqual(tracker.wrist_estimates([person], 4 / 3, (100, 100, 3)), [])
        self.assertFalse(tracker.update([person], [], 4 / 3))

    def test_wrist_region_requires_an_actual_detection_of_the_same_appearance(self):
        detector = ArticleDetector.__new__(ArticleDetector)
        detector.size = 48
        frame = np.full((100, 100, 3), [0, 0, 255], dtype=np.uint8)
        box = (45, 45, 55, 55)
        reference = article_appearance(frame, box)
        # 48픽셀 크롭의 중앙 좌표가 원본의 예상 상자로 다시 변환된다.
        output = torch.tensor([[19, 19, 29, 29, .8, 0]])
        prediction = SimpleNamespace(boxes=SimpleNamespace(data=output))
        with patch.object(detector, "_predict", return_value=[prediction]):
            self.assertEqual(detector.recover_near_wrist(frame, [(box, reference)], [])[0][0], box)
            other = np.full_like(frame, [255, 0, 0])
            self.assertEqual(detector.recover_near_wrist(other, [(box, reference)], []), [])
        with patch.object(detector, "_predict", return_value=[
                SimpleNamespace(boxes=SimpleNamespace(data=torch.empty((0, 6))))]):
            self.assertEqual(detector.recover_near_wrist(frame, [(box, reference)], []), [])

    def test_weak_detection_bridges_existing_carry_without_adding_a_hit(self):
        points = np.zeros((17, 3))
        points[10] = [50, 50, 1]
        points[12] = [50, 70, 1]
        person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
        hist = np.ones(32, dtype=np.float32) / 32
        detection = (45, 45, 55, 55)
        tracker = ArticleTracker()

        self.assertFalse(tracker.update([person], [(detection, .32, hist)], 0.))
        self.assertFalse(tracker.tracks)
        tracker.update([person], [(detection, .75, hist)], 1 / 3)
        tracker.update([person], [], 2 / 3)
        self.assertFalse(tracker.update([person], [(detection, .32, hist)], 1.))
        state = tracker.tracks[(1, 10)]
        self.assertEqual((state.hits, state.last, tracker.weak_bridged_frames), (1, 1 / 3, 1))
        tracker.update([person], [(detection, .75, hist)], 4 / 3)
        self.assertEqual(tracker.tracks[(1, 10)].hits, 2)
        self.assertEqual(tracker.reacquired_tracks, 1)


    def test_pocket_recovery_requires_same_item_after_a_short_gap(self):
        hist = np.eye(2, dtype=np.float32)[0]
        other_hist = np.eye(2, dtype=np.float32)[1]
        for recovered_hist, expected in ((hist, True), (other_hist, False)):
            with self.subTest(same_item=expected):
                points = np.zeros((17, 3))
                points[10] = [80, 40, 1]
                points[12] = [50, 65, 1]
                person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
                tracker = ArticleTracker(pocket_recovery=True)

                for slot in range(3):
                    tracker.update([person], [((81, 40, 93, 48), .65, hist)], slot / 3)
                for slot in (3, 4):
                    self.assertFalse(tracker.update([person], [], slot / 3))

                points[10] = [51, 55, 1]
                partial = ((52, 59, 58, 63), .55, recovered_hist)
                self.assertFalse(tracker.update([person], [partial], 5 / 3))
                self.assertEqual(1 in tracker.update([person], [], 2.), expected)


    def test_extended_bridge_requires_visible_item_appearance(self):
        red = np.full((100, 100, 3), [0, 0, 255], dtype=np.uint8)
        blue = np.full_like(red, [255, 0, 0])
        for final_frame, continued in ((red, True), (blue, False)):
            with self.subTest(continued=continued):
                points = np.zeros((17, 3))
                points[12] = [50, 65, 1]
                person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
                tracker = ArticleTracker()
                for slot, (x, y) in enumerate(((80, 45), (70, 50), (60, 55), (54, 60))):
                    points[10] = [x, y, 1]
                    box = (x-4, y-4, x+4, y+4)
                    tracker.update([person], [(box, .65, article_appearance(red, box))], slot / 3, frame=red)

                with patch("core.article_tracking.follow_box", return_value=box):
                    for slot in (4, 5):
                        self.assertFalse(tracker.update([person], [], slot / 3, frame=red))
                    events = tracker.update([person], [], 2., frame=final_frame)
                self.assertEqual(1 in events, not continued)
                if continued:
                    carry = tracker.tracks[(1, 10)]
                    self.assertEqual((carry.hits, carry.last, carry.bridge_frames), (4, 1., 3))


    def test_live_compact_carry_can_conceal_without_an_intermediate_redetection(self):
        points = np.zeros((17, 3))
        points[12] = [50, 65, 1]
        person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
        hist = np.ones(32, dtype=np.float32) / 32
        tracker = ArticleTracker(pocket_recovery=True, continuous_carry=True)
        for slot, x in enumerate((72, 70, 67, 64, 56)):
            points[10] = [x, 64, 1]
            box = (x-4, 60, x+4, 68)
            self.assertFalse(tracker.update([person], [(box, .65, hist)], slot / 3))
        self.assertFalse(tracker.update([person], [], 5 / 3))
        self.assertIn(1, tracker.update([person], [], 2.))


    def test_strict_carry_checks_the_item_near_the_hip_instead_of_only_the_wrist(self):
        hist = np.ones(32, dtype=np.float32) / 32
        for strict in (False, True):
            with self.subTest(strict=strict):
                points = np.zeros((17, 3))
                points[12] = [50, 65, 1]
                person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
                tracker = ArticleTracker(strict_concealment=strict)
                for slot, (x, y) in enumerate(((80, 45), (70, 50), (60, 55), (54, 60))):
                    points[10] = [x, y, 1]
                    box = (x+7, y-10, x+15, y-2)
                    tracker.update([person], [(box, .65, hist)], slot / 3)
                tracker.update([person], [], 4 / 3)
                self.assertEqual(1 in tracker.update([person], [], 5 / 3), not strict)

    def test_strict_compact_carry_requires_a_reliable_wrist_at_the_hip(self):
        for wrist_x, confidence, expected in ((56, .95, True), (56, .39, False), (68, .95, False)):
            with self.subTest(wrist_x=wrist_x, confidence=confidence):
                points = np.zeros((17, 3))
                points[12] = [50, 65, 1]
                person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
                hist = np.ones(32, dtype=np.float32) / 32
                tracker = ArticleTracker(pocket_recovery=True, continuous_carry=True, strict_concealment=True)
                for slot, x in enumerate((72, 70, 67, 64, 56)):
                    points[10] = [x, 64, 1]
                    tracker.update([person], [((x-4, 60, x+4, 68), .65, hist)], slot / 3)
                tracker.update([person], [], 5 / 3)
                points[10] = [wrist_x, 64, confidence]
                self.assertEqual(1 in tracker.update([person], [], 2.), expected)

    def test_strict_compact_carry_recovers_a_visible_item_after_a_long_detection_gap(self):
        first_item = np.array([1., 0.], dtype=np.float32)
        for same_item in (True, False):
            with self.subTest(same_item=same_item):
                points = np.zeros((17, 3))
                points[12] = [50, 65, 1]
                person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
                tracker = ArticleTracker(pocket_recovery=True, continuous_carry=True, strict_concealment=True)
                for slot, x in enumerate((82, 83, 81, 82, 81)):
                    points[10] = [x, 65, .95]
                    tracker.update([person], [((x-4, 61, x+4, 69), .8, first_item)], slot / 3)
                for slot in range(5, 16):
                    self.assertFalse(tracker.update([person], [], slot / 3))
                visible_item = first_item if same_item else first_item[::-1].copy()
                for slot, x in enumerate((62, 60, 56), 16):
                    points[10] = [x, 65, .95]
                    box = (x-4, 61, x+4, 69)
                    self.assertFalse(tracker.update([person], [(box, .8, visible_item)], slot / 3))
                self.assertFalse(tracker.update([person], [], 19 / 3))
                self.assertEqual(1 in tracker.update([person], [], 20 / 3), same_item)

    def test_rtsp_carry_recovers_when_a_confirmed_sample_was_dropped(self):
        points = np.zeros((17, 3))
        points[12] = [50, 65, 1]
        person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
        appearance = np.array([1., 0.], dtype=np.float32)
        tracker = ArticleTracker(pocket_recovery=True, continuous_carry=True, strict_concealment=True,
                                 recover_compressed=True)
        for slot, x in enumerate((82, 81, 80)):
            points[10] = [x, 65, .98]
            tracker.update([person], [((x-4, 61, x+4, 69), .8, appearance)], slot / 3)
        for slot in range(3, 18):
            tracker.update([person], [], slot / 3)
        for slot, x in enumerate((64, 60, 56), 18):
            points[10] = [x, 65, .98]
            tracker.update([person], [((x-4, 61, x+4, 69), .44 if slot == 18 else .70, appearance)], slot / 3)
        self.assertFalse(tracker.update([person], [], 21 / 3))
        self.assertIn(1, tracker.update([person], [], 22 / 3))


    def test_rtsp_withdrawal_reserves_only_matching_views_after_a_reliable_reach(self):
        for case in ("match", "single_view", "gap", "new_id", "stationary", "weak_pose", "file"):
            with self.subTest(case=case):
                tracker = ArticleTracker(pocket_recovery=True, continuous_carry=True,
                                         strict_concealment=True, recover_compressed=case != "file")
                points = np.zeros((17, 3))
                points[12] = (50, 60, 1)
                points[10] = (80 if case == "stationary" else 95, 60, .6 if case == "weak_pose" else 1)
                person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
                tracker.update([person], [], 0.)
                self.assertEqual(tracker.pocket_recheck_slots(), 0)
                points[10] = (80, 60, 1)
                person["track_id"] = 2 if case == "new_id" else 1
                views = [{"regular"} if case == "single_view" else {"regular", "compact"}]
                item = ((87, 56, 95, 64), .32, np.ones(32, np.float32) / 32)
                slot = 2 if case == "gap" else 1
                self.assertFalse(tracker.update([person], [item], slot / 3, views=views))
                self.assertEqual(tracker.pocket_recheck_slots(), 5 if case == "match" else 0)
                if case == "match":
                    for step in range(1, 6):
                        self.assertFalse(tracker.update([person], [], (slot + step) / 3))
                        self.assertEqual(tracker.pocket_recheck_slots(), 5 - step)
                tracker.reset()
                self.assertEqual(tracker.pocket_recheck_slots(), 0)

    def test_rtsp_pocket_recheck_requires_three_matches_then_two_visible_changes(self):
        for case in ("hidden", "lost_tail", "lost_start", "wrong_offset", "too_short", "different", "visible", "put_down",
                     "two_samples", "gap", "new_id", "file"):
            with self.subTest(case=case):
                tracker = ArticleTracker(pocket_recovery=True, continuous_carry=True,
                                         strict_concealment=True, recover_compressed=case != "file")
                points = np.zeros((17, 3))
                points[12] = [50, 65, 1]
                person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
                empty = np.full((100, 100, 3), (255, 0, 0), np.uint8)
                item = empty.copy()
                item[53:61, 48:56] = (0, 0, 255)
                pocket = (48, 53, 56, 61)
                appearance = article_appearance(item, pocket)
                # 같은 손으로 상품을 옮긴 뒤 4초 이상 검출이 끊긴다.
                # 이동 끝의 두 슬롯이 빠지면 원래 재연결 기한의 마지막 슬롯에서 재검사가 시작된다.
                path = (88, 80, 72, 64, 56)
                if case in ("lost_start", "wrong_offset"):
                    path = (75, 70, 65)
                elif case in ("lost_tail", "too_short"):
                    path = path[:3 if case == "lost_tail" else 2]
                for slot, x in enumerate(path):
                    points[10] = [x - 15 if case == "wrong_offset" else x, 30, .98]
                    box = (x-4, 26, x+4, 34)
                    self.assertFalse(tracker.update([person], [(box, .7, appearance)], slot / 3))
                for slot in range(5, 18):
                    self.assertFalse(tracker.update([person], [], slot / 3))
                points[10] = [52, 57, .98]
                for slot, score in enumerate((.34, .33, .26), 18):
                    observed = empty if case == "different" and slot == 19 else item
                    detections = [(pocket, score, article_appearance(observed, pocket))]
                    if case == "two_samples" and slot == 20:
                        detections = []
                    self.assertFalse(tracker.update([person], detections, slot / 3, observed))
                    if case == "hidden":
                        self.assertEqual(tracker.pocket_recheck_slots(), 5 - (slot - 18))
                if case == "new_id":
                    person["track_id"] = 2
                if case == "put_down":
                    points[10] = [41, 59, .98]
                after = item if case in ("visible", "put_down") else empty
                self.assertFalse(tracker.update([person], [], 7., after))
                result = tracker.update([person], [], (23 if case == "gap" else 22) / 3, after)
                expected = {1} if case in ("hidden", "lost_tail", "lost_start") else set()
                self.assertEqual(set(result), expected)
                if expected:
                    self.assertEqual(tracker.pocket_recheck_slots(), 0)

    def test_rtsp_pocket_pose_preserves_next_sample_before_item_redetection(self):
        tracker = ArticleTracker(pocket_recovery=True, strict_concealment=True, recover_compressed=True)
        points = np.zeros((17, 3))
        points[9], points[10], points[11] = [62, 51, .95], [48, 50, .95], [70, 65, .95]
        person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
        self.assertFalse(tracker.update([person], [], 1.))
        self.assertTrue(tracker.waiting_for_pocket_observation(1.5))
        self.assertFalse(tracker.waiting_for_pocket_observation(1.8))
        tracker.reset()
        self.assertFalse(tracker.waiting_for_pocket_observation(1.5))

    def test_rtsp_pocket_transfer_requires_matching_item_and_two_disappearance_observations(self):
        # 양손을 번갈아 시작점으로 사용하고, 다른 물건과 여전히 보이는 상품이 사건으로 잡히지 않는지 확인한다.
        for first_wrist, same_item, remains in ((10, True, False), (9, True, False),
                                                (10, False, False), (10, True, True)):
            with self.subTest(first_wrist=first_wrist, same_item=same_item, remains=remains):
                points = np.zeros((17, 3))
                points[11], points[12] = [70, 65, 1], [40, 65, 1]
                points[first_wrist], points[19 - first_wrist] = [47, 50, .95], [60, 51, .95]
                person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
                tracker = ArticleTracker(pocket_recovery=True, continuous_carry=True, strict_concealment=True,
                                         recover_compressed=True, include_conventional=True)
                frame = np.full((100, 100, 3), (255, 0, 0), dtype=np.uint8)
                before, pocket = (43, 46, 51, 54), (64, 58, 72, 66)
                frame[46:54, 43:51] = (0, 0, 255)
                color = article_appearance(frame, before)
                self.assertFalse(tracker.update([person], [(before, .55, color)], 0., frame=frame))
                self.assertTrue(tracker.waiting_for_pocket_observation(1 / 3))
                self.assertFalse(tracker.waiting_for_pocket_observation(2.))
                points[9], points[10] = [68, 62, .95], [45, 50, .95]
                at_pocket = frame.copy()
                if same_item:
                    at_pocket[58:66, 64:72] = (0, 0, 255)
                self.assertFalse(tracker.update([person], [(pocket, .28, article_appearance(at_pocket, pocket))],
                                                1 / 3, frame=at_pocket))
                after = at_pocket if remains else frame
                points[9] = [76, 69, .95]
                self.assertFalse(tracker.update([person], [], 2 / 3, frame=after))
                self.assertEqual(1 in tracker.update([person], [], 3 / 3, frame=after),
                                 same_item and not remains)


class SmokingMotionTests(unittest.TestCase):
    def test_same_frame_cannot_confirm_and_evidence_expires(self):
        points = np.zeros((17, 3))
        points[0] = [50, 10, 1]
        points[10] = [51, 12, 1]
        person = {"track_id": 1, "bbox": [0, 0, 100, 100], "keypoints": points}
        other = {**person, "track_id": 2}
        evidence = SmokingMotionEvidence()
        self.assertFalse(evidence.update([person], 0.))
        self.assertFalse(evidence.update([person], .1))
        self.assertFalse(evidence.update([other], 1 / 3))
        self.assertEqual(set(evidence.update([other], 2 / 3)), {2})
        points[10] = [50, 50, 1]
        self.assertEqual(set(evidence.update([other], 1.)), {2})
        self.assertFalse(evidence.update([other], 4.))
