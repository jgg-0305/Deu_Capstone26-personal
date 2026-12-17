"""상품이 가방으로 옮겨지는 판정과 사건 근거를 검증한다. 손목 누락, 가방 위치, 상품의 실제 가려짐을 서로 다른 입력으로 비교한다.
"""

import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import cv2

from backend.api import EventInput
from core.bag_transfer import ArticleMotion, BagDetector, BagTransferTracker


class BagTransferTests(unittest.TestCase):
    def test_initial_product_reservation_expires_without_fresh_observations(self):
        tracker = BagTransferTracker(recover_compressed=True)
        item = ArticleMotion((0, 0), (0, 0, 5, 5), None, 10, 9, (1, 1))
        tracker.items[2] = item
        tracker.slot = 10
        self.assertEqual(tracker.initial_link_slots(), 2)
        tracker.slot = 11
        self.assertEqual(tracker.initial_link_slots(), 0)
        item.slot, item.observations = 11, 2
        self.assertEqual(tracker.initial_link_slots(), 1)
        item.observations = 3
        self.assertEqual(tracker.initial_link_slots(), 0)

    def test_entered_bag_reserves_only_remaining_concealment_checks(self):
        tracker = BagTransferTracker(recover_compressed=True)
        item = ArticleMotion((0, 0), (0, 0, 5, 5), None, 101, 9, (1, 1))
        tracker.items[2] = item
        tracker.slot = 101
        self.assertEqual(tracker.bag_recheck_slots(), 0)
        item.entered_bag = (0, 0, 50, 50)
        for slot, expected in [(101, 2), (102, 1), (103, 0), (104, 0)]:
            tracker.slot = slot
            self.assertEqual(tracker.bag_recheck_slots(), expected)

    def test_metal_bag_views_keep_batch_padding_order_and_original_coordinates(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        person = {"track_id": 3, "bbox": [100, 100, 200, 200]}
        detector = BagDetector.__new__(BagDetector)
        detector.model, detector.classes = Mock(), [24]
        row = [(1, 2, 10, 11, .95, 24)]
        with patch("core.detector.predict_yolo", side_effect=lambda model, images, **kw: [row] * len(images)) as predict, \
                patch("core.detector.detection_rows", side_effect=lambda results: results):
            detector.device = "cpu"
            expected = detector.detect(frame, [person])
            self.assertEqual(len(predict.call_args.args[1]), 2)
            self.assertEqual(expected[3][0][0], (66, 84, 75, 93))
            predict.reset_mock()
            detector.device = "mps"
            self.assertEqual(detector.detect(frame, [person]), expected)
            predict.assert_called_once()
            crops = predict.call_args.args[1]
            self.assertEqual(len(crops), 2)
            self.assertNotEqual(crops[0].shape, crops[1].shape)
            self.assertTrue(all(not np.shares_memory(frame, crop) for crop in crops))

    def test_shared_bag_detector_warms_up_only_once_on_metal(self):
        with patch("ultralytics.YOLO") as load, patch("core.detector.predict_yolo") as predict:
            load.return_value.names = {24: "backpack"}
            load.return_value.predictor = None
            detector = BagDetector("test.pt")
            detector.device = "mps"
            detector.warmup_live()
            detector.model.predictor = Mock()
            detector.warmup_live()
            predict.assert_called_once()
            self.assertEqual(len(predict.call_args.args[1]), 1)
            self.assertEqual(predict.call_args.kwargs["device"], "mps")

    def test_wrist_color_recovery_requires_absence_and_two_views_of_the_held_bag(self):
        for reappears, same_bag, expected in ((False, True, {1}), (True, True, set()), (False, False, set())):
            with self.subTest(reappears=reappears, same_bag=same_bag):
                tracker = BagTransferTracker(recover_compressed=True)
                detector = Mock()
                first_bag = (75, 85, 126, 155)
                next_bag = first_bag if same_bag else (93, 85, 160, 155)
                detector.detect.side_effect = [{1: [(first_bag, .80)]}, {1: [(next_bag, .80)]}]
                points = np.zeros((17, 3))
                person = {"bbox": [40, 0, 215, 160], "track_id": 1, "keypoints": points}
                for slot, (x, y) in enumerate(((180, 80), (153, 80), (130, 80), (110, 95), (107, 96))):
                    points[7], points[9], points[10] = (x + 25, y, .97), (x, y, .98), (105, 89, .98)
                    hsv = np.zeros((170, 230, 3), np.uint8)
                    if slot < 3 or (slot == 4 and reappears):
                        hsv[y-5:y+5, x-15:x-5] = (132, 220, 175)
                    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                    detections = [((163, 73, 178, 88), .31, np.ones(32, np.float32))] if slot == 0 else []
                    alert = tracker.update([person], detections, slot / 3, frame, detector)
                    if slot == 0:
                        self.assertTrue(tracker.waiting_for_bag_observation(1 / 3))
                        self.assertFalse(tracker.waiting_for_bag_observation(2 / 3))
                    self.assertEqual(alert, expected if slot == 4 else set())

    def test_small_bright_article_requires_motion_a_real_detection_and_same_bag(self):
        for case in ("hidden", "no_detection", "stationary", "still_visible", "different_bag",
                     "weak_bag", "outside", "lost_wrist", "gap", "file"):
            with self.subTest(case=case):
                tracker = BagTransferTracker(recover_compressed=case != "file")
                detector = Mock()
                points = np.zeros((17, 3))
                points[11] = (150, 155, .98)
                person = {"track_id": 1, "bbox": [90, 20, 280, 220], "keypoints": points}
                for slot, x in enumerate((250, 233, 216, 199, 180, 166)):
                    points[7] = (x + 28, 120, .97)
                    points[9] = (x + 6, 120, .98)
                    if slot == 5 and case == "lost_wrist":
                        points[9, 2] = .25
                    frame = np.zeros((240, 320, 3), np.uint8)
                    if slot < 4 or (case == "still_visible" and slot == 5):
                        cv2.circle(frame, (250 if case == "stationary" else x, 120), 4, (235, 235, 235), -1)
                    detections = []
                    if slot == 0 and case != "no_detection":
                        detections = [((244, 114, 256, 126), .55, np.array([1., 0.], np.float32))]
                    bag = (138, 110, 193, 180)
                    if case == "outside":
                        bag = (90, 100, 155, 180)
                    if case == "different_bag" and slot == 5:
                        bag = (110, 108, 174, 150)
                    detector.detect.return_value = {1: [(bag, .25 if case == "weak_bag" else .8)]}
                    time_slot = slot + int(case == "gap" and slot == 5)
                    result = tracker.update([person], detections, time_slot / 3, frame, detector)
                    self.assertEqual(result, {1} if case == "hidden" and slot == 5 else set())
                    if case in ("hidden", "stationary", "no_detection"):
                        reserved = (0, 0, 0, 3, 2, 0)[slot] if case == "hidden" else 0
                        self.assertEqual(tracker.bag_recheck_slots(), reserved)
                if case == "hidden":
                    self.assertEqual(detector.detect.call_args.kwargs["wrist_views"], {1: 9})

    def test_first_bag_view_can_cover_an_item_deeper_than_the_rim_band(self):
        for opposite_wrist, expected in (((36, 24, .95), {1}), ((15, 60, .95), set())):
            with self.subTest(opposite_wrist=opposite_wrist):
                tracker = BagTransferTracker(recover_compressed=True)
                appearance = np.array([1., 0.], dtype=np.float32)
                tracker.items[1] = ArticleMotion((84, 70), (46, 65, 54, 73), appearance, 0, 9, (50, 70),
                                                 observations=3, projected_path=True)
                points = np.zeros((17, 3))
                points[9], points[10] = (50, 70, .99), opposite_wrist
                person = {"bbox": [10, 0, 90, 100], "track_id": 1, "keypoints": points}
                bag = (30, 25, 70, 85)
                detector = Mock()
                detector.detect.side_effect = [{1: [(bag, .34)]}, {1: [(bag, .78)]}]
                with patch("core.bag_transfer.article_appearance", return_value=appearance[::-1].copy()):
                    self.assertFalse(tracker.update([person], [], 1 / 3, None, detector))
                    self.assertEqual(tracker.update([person], [], 2 / 3, None, detector), expected)

    def test_web_event_accepts_the_bag_transfer_evidence(self):
        event = EventInput(lease_token=uuid4(), producer_event_key="item-into-bag",
                           event_type="theft_suspected", detection_method="rule",
                           rule_code="article_trajectory", rule_version="article-trajectory-v16",
                           detected_at=datetime.now(timezone.utc),
                           evidence={"reason": "article_disappeared_inside_bag"})
        self.assertEqual(event.evidence.reason, "article_disappeared_inside_bag")

    def play(self, *, bag_seen_twice=True, move_inside=True, hide_wrist=True, article_visible=False):
        tracker = BagTransferTracker()
        detector = Mock()
        bag = (42, 32, 70, 79)
        detector.detect.side_effect = [{}, {1: [(bag, .25)]},
                                       {1: [(bag, .40)]} if bag_seen_twice else {}]
        points = np.zeros((17, 3))
        person = {"bbox": [25, 0, 80, 100], "track_id": 1, "keypoints": points}
        appearance = np.array([1., 0.], dtype=np.float32)
        for slot, x in enumerate((82, 68, 60 if move_inside else 72)):
            points[10] = (x, 55, .2 if hide_wrist and slot else .95)
            detections = [((x - 3, 51, x + 3, 59), .62 if not slot else .31, appearance)]
            self.assertFalse(tracker.update([person], detections, slot / 3, None, detector))
        remaining = appearance if article_visible else appearance[::-1].copy()
        with patch("core.bag_transfer.article_appearance", return_value=remaining):
            return tracker.update([person], [], 1., None, detector)

    def test_accepts_a_visible_transfer_when_the_wrist_becomes_unreliable(self):
        self.assertEqual(self.play(), {1})

    def test_requires_bag_to_remain_visible_after_the_article_disappears(self):
        self.assertFalse(self.play(bag_seen_twice=False))

    def test_ignores_an_article_that_disappears_outside_the_bag(self):
        self.assertFalse(self.play(move_inside=False))

    def test_detector_miss_is_not_a_transfer_if_the_item_still_looks_visible(self):
        self.assertFalse(self.play(article_visible=True))

    def test_rtsp_transfer_can_start_above_the_rim_of_a_moving_bag(self):
        tracker = BagTransferTracker(recover_compressed=True)
        detector = Mock()
        detector.detect.side_effect = [{1: [(bag, .8)]} for bag in (
            (22, 40, 62, 90), (24, 40, 64, 90), (25, 40, 65, 90), (26, 40, 66, 90),
        )]
        points = np.zeros((17, 3))
        person = {"bbox": [20, 0, 80, 100], "track_id": 1, "keypoints": points}
        appearance = np.array([1., 0.], dtype=np.float32)
        for slot, (x, y) in enumerate(((52, 44), (43, 46), (34, 54))):
            points[9] = (x + 12, y, .95)
            detections = [((x - 2, y - 2, x + 2, y + 2), .52, appearance)]
            self.assertFalse(tracker.update([person], detections, slot / 3, None, detector))
        self.assertFalse(tracker.waiting_for_bag_observation(2 / 3))
        self.assertTrue(tracker.waiting_for_bag_observation(1.))
        self.assertTrue(tracker.waiting_for_bag_observation(4 / 3))
        self.assertFalse(tracker.waiting_for_bag_observation(5 / 3))
        # 첫 검출 누락에서는 상품 외관이 남아 있고 다음 슬롯에서만 외관이 달라지는 상황을 재현한다.
        with patch("core.bag_transfer.article_appearance", side_effect=[appearance, appearance[::-1].copy()]):
            self.assertFalse(tracker.update([person], [], 1., None, detector))
            self.assertEqual(tracker.update([person], [], 4 / 3, None, detector), {1})
        self.assertFalse(tracker.waiting_for_bag_observation(5 / 3))

    def test_rtsp_rim_cover_requires_the_bag_to_cover_the_last_article_box(self):
        for left, expected in ((30, {1}), (50, set())):
            with self.subTest(left=left):
                tracker = BagTransferTracker(recover_compressed=True)
                detector = Mock()
                detector.detect.side_effect = [
                    {1: [((30, 47, 70, 95), .8)]},
                    {1: [((30, 47, 70, 95), .8)]},
                    {1: [((left, 30, 70, 95), .8)]},
                ]
                points = np.zeros((17, 3))
                person = {"bbox": [20, 0, 100, 100], "track_id": 1, "keypoints": points}
                appearance = np.array([1., 0.], dtype=np.float32)
                for slot, x in enumerate((78, 63, 51)):
                    points[9] = (x, 45, .95)
                    detections = [((x - 2, 43, x + 2, 47), .52, appearance)]
                    self.assertFalse(tracker.update([person], detections, slot / 3, None, detector))
                changed = np.array([.54, .46], dtype=np.float32)
                with patch("core.bag_transfer.article_appearance", return_value=changed):
                    self.assertEqual(tracker.update([person], [], 1., None, detector), expected)

    def test_rim_cover_combines_consecutive_observations_of_the_same_bag(self):
        for next_left, next_appearance, expected in ((30, .58, {1}), (50, .58, set()), (30, .81, set())):
            with self.subTest(next_left=next_left, next_appearance=next_appearance):
                tracker = BagTransferTracker(recover_compressed=True)
                detector = Mock()
                detector.detect.side_effect = [
                    {1: [((30, 47, 70, 95), .8)]},
                    {1: [((30, 47, 70, 95), .8)]},
                    {1: [((30, 30, 70, 95), .52)]},
                    {1: [((next_left, 30, 70, 95), .80)]},
                ]
                points = np.zeros((17, 3))
                person = {"bbox": [20, 0, 100, 100], "track_id": 1, "keypoints": points}
                appearance = np.array([1., 0.], dtype=np.float32)
                for slot, x in enumerate((78, 63, 51)):
                    points[9] = (x, 45, .95)
                    self.assertFalse(tracker.update([person], [((x - 2, 43, x + 2, 47), .52, appearance)],
                                                    slot / 3, None, detector))
                observations = [[.50, .50], [next_appearance, 1 - next_appearance]]
                with patch("core.bag_transfer.article_appearance", side_effect=np.array(observations, np.float32)):
                    self.assertFalse(tracker.update([person], [], 1., None, detector))
                    self.assertEqual(tracker.update([person], [], 4 / 3, None, detector), expected)

    def test_open_bag_visible_at_disappearance_requires_a_second_bag_observation(self):
        for score, duplicate, expected in ((.8, False, {1}), (.25, False, set()), (.8, True, {1})):
            with self.subTest(score=score, duplicate=duplicate):
                tracker = BagTransferTracker(recover_compressed=True)
                detector = Mock()
                bag = (42, 38, 70, 88)
                first_observation = [(bag, .8), (bag, .65)] if duplicate else [(bag, .37)]
                detector.detect.side_effect = [{}, {}, {1: first_observation}, {1: [(bag, score)]}]
                points = np.zeros((17, 3))
                person = {"bbox": [20, 0, 90, 100], "track_id": 1, "keypoints": points}
                appearance = np.array([1., 0.], dtype=np.float32)
                for slot, x in enumerate((82, 72, 60)):
                    points[9] = (x, 55, .95)
                    detections = [((x - 2, 53, x + 2, 57), .5, appearance)]
                    self.assertFalse(tracker.update([person], detections, slot / 3, None, detector))
                with patch("core.bag_transfer.article_appearance", return_value=appearance[::-1].copy()):
                    self.assertFalse(tracker.update([person], [], 1., None, detector))
                    self.assertEqual(tracker.update([person], [], 4 / 3, None, detector), expected)

    def test_projected_article_does_not_alert_while_the_bag_was_already_visible(self):
        tracker = BagTransferTracker(recover_compressed=True)
        bag = (42, 38, 70, 88)
        detector = Mock()
        detector.detect.return_value = {1: [(bag, .8)]}
        points = np.zeros((17, 3))
        person = {"bbox": [20, 0, 90, 100], "track_id": 1, "keypoints": points}
        appearance = np.array([1., 0.], dtype=np.float32)
        for slot, x in enumerate((82, 72, 60)):
            points[9] = (x + 15, 55, .95)
            points[7] = (x + 35, 55, .95)
            detections = [((x - 2, 53, x + 2, 57), .35, appearance)]
            self.assertFalse(tracker.update([person], detections, slot / 3, None, detector))
        self.assertTrue(tracker.items[1].bag_seen_during_carry)
        with patch("core.bag_transfer.article_appearance", return_value=appearance[::-1].copy()):
            self.assertFalse(tracker.update([person], [], 1., None, detector))
            self.assertFalse(tracker.update([person], [], 4 / 3, None, detector))

    def test_rtsp_keeps_a_linked_article_when_the_same_pose_briefly_disappears(self):
        tracker = BagTransferTracker(recover_compressed=True)
        points = np.zeros((17, 3))
        person = {"bbox": [20, 0, 100, 100], "track_id": 1, "keypoints": points}
        appearance = np.array([1., 0.], dtype=np.float32)
        detector = Mock()
        detector.detect.return_value = {}
        for slot, x in enumerate((80, 72)):
            points[9] = (x, 50, .95)
            tracker.update([person], [((x - 2, 48, x + 2, 52), .5, appearance)], slot / 3, None, detector)
        self.assertFalse(tracker.update([], [], 2 / 3, None, detector))
        self.assertEqual(tracker.items[1].observations, 2)
        points[9] = (59, 50, .95)
        detection = ((57, 48, 61, 52), .5, appearance)
        self.assertFalse(tracker.update([person], [detection], 1., None, detector))
        self.assertEqual(tracker.items[1].observations, 3)
        self.assertFalse(tracker.update([{**person, "track_id": 2}], [], 4 / 3, None, detector))
        self.assertNotIn(2, tracker.items)
        tracker.update([], [], 7 / 3, None, detector)
        self.assertNotIn(1, tracker.items)

    def test_rtsp_uses_recent_appearance_only_when_the_item_follows_its_wrist(self):
        for wrist, expected_hits in ((58, 3), (70, 2)):
            with self.subTest(wrist=wrist):
                tracker = BagTransferTracker(recover_compressed=True)
                points = np.zeros((17, 3))
                person = {"bbox": [20, 0, 100, 100], "track_id": 1, "keypoints": points}
                detector = Mock()
                detector.detect.return_value = {}
                for slot, x, hand, color in ((0, 82, 82, (1., 0.)), (1, 70, 70, (.75, .25)),
                                            (2, 58, wrist, (.45, .55))):
                    points[9] = (hand, 50, .95)
                    detection = ((x - 2, 48, x + 2, 52), .45, np.array(color, dtype=np.float32))
                    tracker.update([person], [detection], slot / 3, None, detector)
                self.assertEqual(tracker.items[1].observations, expected_hits)
