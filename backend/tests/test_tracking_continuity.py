# 사람 ID와 관절 연결이 끊기거나 서로 섞이는 상황을 검증한다. 짧은 미관측 유지, 장기 미검출 초기화와 겹친 사람의 관절 연결을 검사한다.
"""짧은 관절 검출 누락과 추적 연결이 행동 입력을 훼손하지 않는지 검증한다."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
import torch
from torch import nn

from core.detector import HumanDetector, configure_metal_predictor, detection_rows, enable_metal_pipeline, predict_yolo
from core.tracker import HumanTracker
from core.kpt_behavior_classifier import TrackBehaviorBuffer
from core.tracking_geometry import match_keypoints


class TrackingContinuityTests(unittest.TestCase):
    def test_metal_models_take_turns_while_cpu_prediction_can_run(self):
        in_pose, requested_article, release = Event(), Event(), Event()
        pose, article, cpu = Mock(), Mock(), Mock()

        def hold_pose(frame, **options):
            in_pose.set()
            release.wait()
            raise ValueError("pose failed")

        def run_article():
            requested_article.set()
            return predict_yolo(article, "wrist", device="mps")

        pose.predict.side_effect = hold_pose
        article.predict.return_value = "wrist"
        with ThreadPoolExecutor(max_workers=3) as pool:
            first = pool.submit(predict_yolo, pose, "person", device="mps")
            try:
                self.assertTrue(in_pose.wait(2))
                second = pool.submit(run_article)
                self.assertTrue(requested_article.wait(2))
                pool.submit(predict_yolo, cpu, "scene", device="cpu").result(timeout=2)
                with self.assertRaises(TimeoutError):
                    second.result(timeout=.05)
                article.predict.assert_not_called()
            finally:
                release.set()
            with self.assertRaisesRegex(ValueError, "pose failed"):
                first.result(timeout=2)
            self.assertEqual(second.result(timeout=2), "wrist")

    def test_metal_pipeline_overlaps_cpu_work_but_preserves_gpu_order(self):
        first_forward, second_prepared, second_forward = Event(), Event(), Event()
        release_forward, first_postprocess, release_postprocess = Event(), Event(), Event()
        frame = np.zeros((8, 8, 3), dtype=np.uint8)

        def make_model(forward, prepared=None, postprocess=None):
            predictor = SimpleNamespace(
                device=SimpleNamespace(type="mps"), model=SimpleNamespace(fp16=False), done_warmup=True,
                preprocess=Mock(), pre_transform=lambda images: images, inference=forward,
            )
            configure_metal_predictor(predictor)

            def predict(image, **options):
                pixels = predictor.preprocess([image])
                if prepared:
                    prepared.set()
                output = predictor.inference(SimpleNamespace(to=lambda _: pixels))
                if postprocess:
                    postprocess()
                return output

            model = SimpleNamespace(predictor=predictor, predict=predict, add_callback=Mock())
            enable_metal_pipeline(model)
            return model

        def run_first(tensor):
            first_forward.set()
            self.assertTrue(release_forward.wait(2))
            return (tensor,)

        def run_second(tensor):
            second_forward.set()
            return tensor

        def postprocess_first():
            first_postprocess.set()
            self.assertTrue(release_postprocess.wait(2))

        pose = make_model(run_first, postprocess=postprocess_first)
        article = make_model(run_second, prepared=second_prepared)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(predict_yolo, pose, frame, device="mps")
            try:
                self.assertTrue(first_forward.wait(2))
                second = pool.submit(predict_yolo, article, frame, device="mps")
                self.assertTrue(second_prepared.wait(2))
                self.assertFalse(second_forward.is_set())
                release_forward.set()
                self.assertTrue(first_postprocess.wait(2))
                self.assertEqual(second.result(timeout=2).shape, (1, 3, 8, 8))
                self.assertFalse(first.done())
            finally:
                release_forward.set()
                release_postprocess.set()
            self.assertEqual(first.result(timeout=2).shape, (1, 3, 8, 8))

    def test_packed_detector_results_keep_input_order_and_empty_groups(self):
        groups = [torch.full((1, 6), 2.), torch.empty((0, 6)), torch.full((2, 6), 7.)]
        results = [SimpleNamespace(boxes=SimpleNamespace(data=boxes)) for boxes in groups]
        self.assertEqual(detection_rows(results), [[[2.] * 6], [], [[7.] * 6, [7.] * 6]])

    def test_live_pose_overlaps_cameras_without_sharing_result_state(self):
        first_in_postprocess, release_first = Event(), Event()
        first_frame = np.zeros((8, 8, 3), dtype=np.uint8)
        second_frame = np.ones_like(first_frame)

        class Predictor(SimpleNamespace):
            def pre_transform(self, images):
                return images

            def inference(self, pixels):
                return (pixels,)

            def postprocess(self, predictions, pixels, images):
                if images[0] is first_frame:
                    first_in_postprocess.set()
                    if not release_first.wait(3):
                        raise TimeoutError("second camera did not complete")
                return [(self.batch[1][0], float(predictions[0, 0, 0, 0]))]

        shared = Predictor(
            _cctv_metal_forward=True, done_warmup=True, source_type=SimpleNamespace(tensor=False),
            args=SimpleNamespace(conf=.6, imgsz=480, augment=False, embed=None, visualize=False),
            device="cpu", model=SimpleNamespace(fp16=False, end2end=False), batch=None,
        )
        pose = HumanDetector.__new__(HumanDetector)
        pose.model = SimpleNamespace(predictor=shared, _cctv_predict_lock=Lock())
        pose.is_pose, pose.conf_threshold, pose.imgsz = True, .6, 480
        with patch.object(pose, "_people", side_effect=lambda results: results):
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(pose.detect_live, first_frame)
                try:
                    self.assertTrue(first_in_postprocess.wait(2))
                    image, pixel = pool.submit(pose.detect_live, second_frame).result(timeout=2)
                    self.assertIs(image, second_frame)
                    self.assertAlmostEqual(pixel, 1 / 255)
                finally:
                    release_first.set()
                image, pixel = first.result(timeout=2)
        self.assertIs(image, first_frame)
        self.assertEqual(pixel, 0.)
        self.assertIsNone(shared.batch)

    def make_buffer(self):
        with patch.object(TrackBehaviorBuffer, '_build_and_load', return_value=nn.Identity()):
            model = TrackBehaviorBuffer('unused', max_missing=8, max_gap=3)
        probabilities = np.zeros(8, dtype=np.float32)
        probabilities[0], probabilities[6] = .2, .8
        model._infer = Mock(return_value=probabilities)
        return model

    def test_one_missing_frame_does_not_restart_thirty_frame_collection(self):
        model = self.make_buffer()
        tracks = [{'track_id': 1, 'bbox': [0, 0, 40, 60], 'observed': True}]
        points = {1: np.ones((17, 3))}
        for _ in range(29):
            model.update(tracks, points)
        self.assertEqual(model.update([], {}), {})
        self.assertEqual(model.progress(1)['collected'], 30)
        self.assertEqual(model.progress(1)['state'], 'tracking_gap')
        for _ in range(5):
            result = model.update(tracks, points)
        self.assertEqual(model.inference_count, 1)
        self.assertEqual(result[1][0], 6)
        self.assertEqual(model.reset_count, 0)

    def test_lost_person_produces_no_prediction_and_long_gap_requires_new_window(self):
        model = self.make_buffer()
        tracks = [{'track_id': 1, 'bbox': [0, 0, 40, 60], 'observed': True}]
        points = {1: np.ones((17, 3))}
        for _ in range(30):
            model.update(tracks, points)
        for _ in range(4):
            self.assertEqual(model.update([], {}), {})
        self.assertEqual(model.update(tracks, points), {})
        self.assertEqual(model.progress(1)['collected'], 1)
        self.assertEqual(model.reset_count, 1)
        for _ in range(9):
            model.update([], {})
        self.assertNotIn(1, model._bufs)

    def test_missing_detections_preserve_confirmed_track_without_borrowed_keypoints(self):
        track = Mock()
        track.is_confirmed.return_value = True
        track.time_since_update = 1
        track.track_id = '7'
        track.to_ltrb.return_value = [1, 2, 50, 90]
        with patch('core.tracker.DeepSort') as deep:
            deep.return_value.update_tracks.return_value = [track]
            tracker = HumanTracker()
            result = tracker.update([], np.zeros((100, 100, 3), dtype=np.uint8))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['track_id'], 7)
        self.assertFalse(result[0]['observed'])
        self.assertIsNone(result[0]['keypoints'])
        self.assertEqual(match_keypoints(result, [{'bbox': [1, 2, 50, 90], 'keypoints': np.ones((17, 3))}]), {7: None})

    def test_appearance_reuse_refreshes_and_stops_when_another_person_enters(self):
        embedder = Mock()
        embedder.predict.side_effect = lambda crops: [np.ones(128, dtype=np.float32) for _ in crops]
        tracker = HumanTracker(embedder=embedder, reuse_appearance=True)
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        person = {"bbox": [10, 10, 45, 100], "conf": .95, "keypoints": np.ones((17, 3))}
        tracker.update([person], frame)
        first = tracker.update([person], frame)[0]["track_id"]
        for _ in range(2):
            self.assertEqual(tracker.update([person], frame)[0]["track_id"], first)
        self.assertEqual(embedder.predict.call_count, 2)
        self.assertEqual(tracker.reused_embeddings, 2)

        tracker.update([person], frame)
        self.assertEqual(embedder.predict.call_count, 3)
        tracker.update([person, {**person, "bbox": [70, 10, 110, 100]}], frame)
        self.assertEqual(embedder.predict.call_count, 4)
        self.assertEqual(len(embedder.predict.call_args.args[0]), 2)

    def test_appearance_reuse_ignores_only_old_tracks_away_from_the_detection(self):
        tracker = HumanTracker(embedder=Mock(), reuse_appearance=True)
        appearance = np.ones(128, dtype=np.float32)
        box = [10, 10, 30, 80]
        active = Mock(time_since_update=0, original_ltwh=np.array(box), features=[appearance])
        stale = Mock(time_since_update=5, **{"to_ltwh.return_value": np.array([100, 10, 30, 80])})
        tracker.tracker.tracker.tracks = [active, stale]
        raw = [(box, .95, 0)]
        self.assertIs(tracker._reuse_embedding(raw)[0], appearance)
        stale.to_ltwh.return_value = np.array([15, 10, 30, 80])
        self.assertIsNone(tracker._reuse_embedding(raw))
        stale.to_ltwh.return_value = np.array([100, 10, 30, 80])
        stale.time_since_update = 2
        self.assertIsNone(tracker._reuse_embedding(raw))

    def test_bounded_appearance_history_keeps_recent_features_and_track_id(self):
        tracker = HumanTracker(embedder=Mock(), max_appearance_samples=4)
        person = {"bbox": [10, 10, 45, 100], "conf": .95}
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        ids = set()
        for i in range(20):
            feature = np.array([1., i / 100], dtype=np.float32)
            ids.update(t["track_id"] for t in tracker.update([person], frame, embeds=[feature]))
        self.assertEqual(ids, {1})
        samples = tracker.tracker.tracker.metric.samples["1"]
        self.assertEqual(len(samples), 4)
        np.testing.assert_array_equal(samples[-1], feature)
        tracker.update([], frame)
        recovered = tracker.update([person], frame, embeds=[feature])
        self.assertEqual([(t["track_id"], t["observed"]) for t in recovered], [(1, True)])

    def test_live_tracker_recovers_a_short_jump_with_matching_appearance(self):
        frame = np.zeros((240, 240, 3), dtype=np.uint8)
        person = {"bbox": [10, 10, 110, 210], "conf": .95}
        appearance = np.array([1., 0.], dtype=np.float32)
        different = np.array([0., 1.], dtype=np.float32)
        for time, feature, enabled, continued in (
                (5 / 3, appearance, True, True), (5 / 3, different, True, False),
                (3., appearance, True, False), (5 / 3, appearance, False, False)):
            with self.subTest(time=time, feature=feature, enabled=enabled):
                tracker = HumanTracker(embedder=Mock(), live_continuity=enabled)
                for slot in range(4):
                    tracker.update([person], frame, embeds=[appearance], source_seconds=slot / 3)
                shifted = {**person, "bbox": [80, 10, 120, 210]}
                result = tracker.update([shifted], frame, embeds=[feature], source_seconds=time)
                self.assertEqual([t["track_id"] for t in result if t["observed"]], [1] if continued else [])

    def test_live_tracker_keeps_an_id_during_a_short_sideways_turn(self):
        frame = np.zeros((320, 320, 3), dtype=np.uint8)
        source = {"bbox": [120, 20, 230, 250], "conf": .95}
        earlier = np.array([1., 0.], dtype=np.float32)
        for bounds, cosine, expected in (
            ([50, 22, 160, 252], .88, [1]),
            ([50, 22, 160, 252], .76, []),
            ([55, 57, 165, 287], .88, []),
        ):
            with self.subTest(bounds=bounds, cosine=cosine):
                tracker = HumanTracker(embedder=Mock(), live_continuity=True)
                for slot in range(4):
                    tracker.update([source], frame, embeds=[earlier], source_seconds=slot / 3)
                turned = {**source, "bbox": bounds}
                feature = np.array([cosine, (1. - cosine ** 2) ** .5], dtype=np.float32)
                tracks = tracker.update([turned], frame, embeds=[feature], source_seconds=5 / 3)
                self.assertEqual([t["track_id"] for t in tracks if t["observed"]], expected)

    def test_live_tracker_uses_recent_motion_after_a_source_frame_gap(self):
        frame = np.zeros((320, 320, 3), dtype=np.uint8)
        appearance = np.array([1., 0.], dtype=np.float32)
        for x, expected in ((50, [1]), (220, [])):
            with self.subTest(x=x):
                tracker = HumanTracker(embedder=Mock(), live_continuity=True)
                for slot, left in enumerate((147, 130, 113, 96)):
                    person = {"bbox": [left, 20, left + 100, 220], "conf": .95}
                    tracker.update([person], frame, embeds=[appearance], source_seconds=slot / 3)
                person = {"bbox": [x, 21, x + 100, 221], "conf": .95}
                tracks = tracker.update([person], frame, embeds=[appearance], source_seconds=2.)
                self.assertEqual([t["track_id"] for t in tracks if t["observed"]], expected)

    def test_uncertain_anomaly_preserves_the_actual_candidate(self):
        model = self.make_buffer()
        probabilities = np.zeros(8, dtype=np.float32)
        probabilities[0], probabilities[4], probabilities[6] = .3, .25, .45
        model._infer.return_value = probabilities
        for _ in range(30):
            model.update([{'track_id': 1, 'bbox': [0, 0, 40, 60]}], {1: np.ones((17, 3))})
        progress = model.progress(1)
        self.assertEqual(progress['state'], 'uncertain')
        self.assertEqual(progress['candidate']['label'], 6)
        self.assertAlmostEqual(progress['candidate']['score'], .45, places=6)

    def test_insufficient_observation_does_not_reuse_old_confident_prediction(self):
        model = self.make_buffer()
        track = [{'track_id': 1, 'bbox': [0, 0, 40, 60]}]
        points = {1: np.ones((17, 3))}
        for _ in range(30):
            model.update(track, points)
        for _ in range(9):
            model.update([], {})
            model.update([], {})
            result = model.update(track, points)
        self.assertEqual(model.progress(1)['state'], 'insufficient_keypoints')
        self.assertEqual(result, {})

    def test_low_confidence_normal_remains_uncertain(self):
        model = self.make_buffer()
        probabilities = np.zeros(8, dtype=np.float32)
        probabilities[0], probabilities[4], probabilities[6] = .4, .3, .3
        model._infer.return_value = probabilities
        for _ in range(30):
            model.update([{'track_id': 1, 'bbox': [0, 0, 40, 60]}], {1: np.ones((17, 3))})
        progress = model.progress(1)
        self.assertEqual(progress['state'], 'uncertain')
        self.assertEqual(progress['candidate']['label'], 0)
        self.assertAlmostEqual(progress['candidate']['score'], .4, places=6)

    def test_keypoints_follow_the_trackers_association_in_overlapping_people(self):
        first, second = np.ones((17, 3)), np.ones((17, 3)) * 2
        tracks = [{'track_id': 1, 'bbox': [0, 0, 40, 60], 'keypoints': first},
                  {'track_id': 2, 'bbox': [0, 0, 40, 60], 'keypoints': second}]
        result = match_keypoints(tracks, [{'bbox': [0, 0, 40, 60], 'keypoints': second}])
        self.assertIs(result[1], first)
        self.assertIs(result[2], second)


if __name__ == '__main__':
    unittest.main()
