"""상품이 가방으로 옮겨지는 판정과 사건 근거를 검증한다. 손목 누락, 가방 위치, 상품의 실제 가려짐을 서로 다른 입력으로 비교한다.
"""

import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

from backend.api import EventInput
from core.bag_transfer import BagTransferTracker


class BagTransferTests(unittest.TestCase):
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
