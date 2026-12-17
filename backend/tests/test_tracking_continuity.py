# 사람 ID와 관절 연결이 끊기거나 서로 섞이는 상황을 검증한다. 짧은 미관측 유지, 장기 미검출 초기화와 겹친 사람의 관절 연결을 검사한다.
"""짧은 관절 검출 누락과 추적 연결이 행동 입력을 훼손하지 않는지 검증한다."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import ref
import numpy as np
import torch
from torch import nn

from core.detector import (
    HumanDetector, configure_metal_predictor, detection_rows, enable_metal_pipeline, metal_forward, predict_yolo,
    MetalSubmissionQueue, prepare_metal_images, predict_metal_detection, _metal_slot_limit, _reuse_metal_weights,
)
from core.tracker import HumanTracker
from core.kpt_behavior_classifier import TrackBehaviorBuffer
from core.tracking_geometry import match_keypoints


class TrackingContinuityTests(unittest.TestCase):
    def test_explicit_metal_warmup_only_replaces_supported_dummy_pass(self):
        for device, fmt, half, end2end, task, expected in (
                ("mps", "pt", False, False, "pose", True),
                ("mps", "pt", False, False, "detect", True),
                ("cpu", "pt", False, False, "pose", False),
                ("mps", "pt", True, False, "pose", False),
                ("mps", "pt", False, True, "detect", False),
                ("mps", "torchscript", False, False, "pose", False),
                ("mps", "pt", False, False, "classify", False)):
            with self.subTest(device=device, fmt=fmt, half=half, end2end=end2end, task=task):
                predictor = SimpleNamespace(
                    device=torch.device(device), args=SimpleNamespace(task=task),
                    model=SimpleNamespace(format=fmt, fp16=half, end2end=end2end),
                    preprocess=Mock(), inference=Mock(), done_warmup=False)
                configure_metal_predictor(predictor)
                self.assertEqual(predictor.done_warmup, expected)

    def test_bag_predictor_releases_guard_and_preserves_class_filter_and_padding(self):
        from ultralytics.models.yolo.detect import DetectionPredictor

        shared = DetectionPredictor.__new__(DetectionPredictor)
        shared.args = SimpleNamespace(classes=[24], conf=.18, imgsz=480, augment=False,
                                      embed=None, visualize=False, rect=False)
        shared.done_warmup = True
        shared.source_type = SimpleNamespace(tensor=False)
        shared.device = torch.device("mps")
        shared.model = SimpleNamespace(end2end=False)
        shared.batch = None
        configure_metal_predictor(shared, sequential_views=True)
        guard = Lock()
        model = SimpleNamespace(predictor=shared, _cctv_predict_lock=guard)
        crops = [np.zeros((16, 24, 3), dtype=np.uint8) for _ in range(2)]
        pixels = torch.arange(2).reshape(2, 1)

        def forward(fn, view, device):
            self.assertFalse(guard.locked())
            self.assertTrue(fn.__self__.args.rect)
            self.assertEqual(fn.__self__.args.classes, [24])
            self.assertEqual(len(view), 1)
            return view

        with patch("core.detector.prepare_metal_images", return_value=pixels), \
                patch("core.detector.metal_forward", side_effect=forward), \
                patch.object(DetectionPredictor, "postprocess", side_effect=lambda raw, *_: raw), \
                patch.object(DetectionPredictor, "finalize_results", None, create=True), \
                patch("core.detector.predict_yolo") as fallback:
            actual = predict_metal_detection(model, crops, conf=.18, imgsz=480, classes=[24])
            torch.testing.assert_close(actual, pixels)
            fallback.assert_not_called()
            self.assertIsNone(shared.batch)
            self.assertFalse(shared.args.rect)
            predict_metal_detection(model, crops, conf=.18, imgsz=480, classes=[26])
            self.assertEqual(fallback.call_args.kwargs["classes"], [26])

    @unittest.skipUnless(torch.backends.mps.is_available(), "Metal 장치가 필요합니다.")
    def test_metal_wrapper_releases_only_the_duplicate_cpu_model_after_warmup(self):
        original = nn.Linear(3, 2).eval()
        source = ref(original)
        loaded = nn.Linear(3, 2).eval().to("mps")
        backend = SimpleNamespace(model=loaded)
        predictor = SimpleNamespace(done_warmup=False, model=SimpleNamespace(backend=backend))
        wrapper = SimpleNamespace(model=original, predictor=predictor, ckpt={"ema": original, "epoch": 7})
        del original
        _reuse_metal_weights(wrapper)
        self.assertIs(wrapper.model, source())
        predictor.done_warmup = True
        loaded.half()
        _reuse_metal_weights(wrapper)
        self.assertIs(wrapper.model, source())
        loaded.float()
        _reuse_metal_weights(wrapper)
        self.assertIsNone(source())
        self.assertIs(wrapper.model, loaded)
        self.assertEqual(wrapper.ckpt, {"epoch": 7})
        _reuse_metal_weights(wrapper)
        self.assertIs(wrapper.model, loaded)

    def test_live_single_person_after_delay_requires_independent_torso_evidence(self):
        points = np.zeros((17, 3), dtype=np.float32)
        points[[5, 6, 11, 12]] = [[45, 50, .95], [75, 50, .95], [45, 120, .95], [75, 120, .95]]
        first = {"bbox": [10, 10, 110, 240], "conf": .95, "keypoints": points}
        image = np.full((250, 360, 3), (90, 45, 30), np.uint8)
        for case in ("same", "color", "appearance", "hidden", "expired", "absent", "multiple", "far"):
            with self.subTest(case=case):
                tracker = HumanTracker(embedder=Mock(), live_continuity=True)
                for i in range(4):
                    tracker.update([first], image, embeds=[np.array([1., 0.])], source_seconds=i / 3)
                if case == "absent":
                    tracker.update([], image, embeds=[], source_seconds=1.33)
                shift = 220 if case == "far" else 125
                moved = points.copy()
                moved[:, 0] += shift
                if case == "hidden":
                    moved[5, 2] = .1
                people = [{"bbox": [10 + shift, 10, 110 + shift, 165], "conf": .68, "keypoints": moved}]
                if case == "multiple":
                    people.append({**people[0], "bbox": [245, 15, 345, 200]})
                frame = image[:, :, ::-1] if case == "color" else image
                feature = np.array([0., 1.]) if case == "appearance" else np.array([.72, .69])
                tracks = tracker.update(people, frame, embeds=[feature] * len(people),
                                        source_seconds=4. if case == "expired" else 2.5)
                visible = [t["track_id"] for t in tracks if t["observed"]]
                self.assertEqual(visible, [1] if case == "same" else [])

    def test_metal_slot_limit_is_opt_in(self):
        with patch.dict(os.environ):
            os.environ.pop("CCTV_MPS_MAX_INFLIGHT", None)
            self.assertIsNone(_metal_slot_limit())
            for value in ("", "0", "-1", "invalid", "1"):
                os.environ["CCTV_MPS_MAX_INFLIGHT"] = value
                self.assertIsNone(_metal_slot_limit())
            for value in ("2", "3"):
                os.environ["CCTV_MPS_MAX_INFLIGHT"] = value
                slots = _metal_slot_limit()
                for _ in range(int(value)):
                    self.assertTrue(slots.acquire(blocking=False))
                self.assertFalse(slots.acquire(blocking=False))

    @patch.dict(os.environ, CCTV_MPS_MAX_INFLIGHT="3")
    def test_metal_fourth_upload_waits_for_copy_and_failed_copy_releases_slot(self):
        waiting = [Event() for _ in range(3)]
        release = [Event() for _ in range(3)]
        copies = [Mock() for _ in range(4)]

        def wait(index):
            waiting[index].set()
            self.assertTrue(release[index].wait(5))
            if index == 0:
                raise RuntimeError("copy failed")

        for index in range(3):
            copies[index].synchronize.side_effect = lambda i=index: wait(i)
        output = Mock(spec=torch.Tensor, device=torch.device("mps"))
        started, uploaded = Event(), Event()

        def fourth_upload():
            pixels = Mock()
            pixels.to.side_effect = lambda *a, **kw: uploaded.set()
            started.set()
            return metal_forward(lambda _: output, pixels, "mps")

        with patch("core.detector._metal_slots", _metal_slot_limit()), \
                patch("torch.mps.Event", side_effect=copies, create=True), \
                ThreadPoolExecutor(max_workers=4) as pool:
            jobs = []
            try:
                for signal in waiting:
                    jobs.append(pool.submit(metal_forward, lambda _: output, Mock(), "mps"))
                    self.assertTrue(signal.wait(2))
                last = pool.submit(fourth_upload)
                self.assertTrue(started.wait(2))
                self.assertFalse(uploaded.wait(0.1))
                release[0].set()
                with self.assertRaisesRegex(RuntimeError, "copy failed"):
                    jobs[0].result(timeout=2)
                last.result(timeout=2)
                self.assertTrue(uploaded.is_set())
                self.assertFalse(any(job.done() for job in jobs[1:]))
            finally:
                for signal in release:
                    signal.set()
            for job in jobs[1:]:
                job.result(timeout=2)

    def test_metal_result_wait_allows_next_submission_but_blocks_early_cpu_access(self):
        waiting, completed = Event(), Event()
        first_event, second_event = Mock(), Mock()

        def wait_for_copy():
            first_event.record.assert_called_once_with()
            waiting.set()
            self.assertTrue(completed.wait(3))

        first_event.synchronize.side_effect = wait_for_copy
        pixels = Mock()
        output = Mock(spec=torch.Tensor, device=torch.device("mps"))
        output.to.side_effect = ["first", "second"]
        with patch("torch.mps.Event", side_effect=[first_event, second_event], create=True), \
                ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(metal_forward, lambda _: (output,), pixels, "mps")
            try:
                self.assertTrue(waiting.wait(2))
                second = pool.submit(metal_forward, lambda _: output, Mock(), "mps")
                self.assertEqual(second.result(timeout=2), "second")
                second_event.synchronize.assert_called_once_with()
                self.assertFalse(first.done())
            finally:
                completed.set()
            self.assertEqual(first.result(timeout=2), "first")
            pixels.to.assert_called_once_with("mps", non_blocking=True)
            output.to.assert_called_with("cpu", non_blocking=True)

    @unittest.skipUnless(torch.backends.mps.is_available(), "Metal 장치가 필요합니다.")
    def test_metal_concurrent_copies_return_each_channels_own_fp32_results(self):
        def check(channel):
            for index in range(8):
                x = torch.arange(8192, dtype=torch.float32) + 10000 * (channel * 8 + index)
                result = metal_forward(lambda v: (v * 2 + 1, v), x, "mps")
                torch.testing.assert_close(result, x * 2 + 1, rtol=0, atol=0)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(check, range(4)))

    def test_metal_submissions_alternate_and_recover_from_nested_errors(self):
        queue = MetalSubmissionQueue()
        order = []
        waiting = Event()
        wait = queue.ready.wait

        def signal_wait(*args, **kwargs):
            waiting.set()
            return wait(*args, **kwargs)

        def submit(name):
            with queue.turn(pose=name.startswith("pose")):
                order.append(name)

        with ThreadPoolExecutor(4) as pool:
            with queue.turn(), patch.object(queue.ready, "wait", side_effect=signal_wait):
                with self.assertRaises(ValueError), queue.turn(pose=True):
                    raise ValueError("warmup")
                tasks = []
                for name in ("bag", "article", "pose1", "pose2"):
                    waiting.clear()
                    tasks.append(pool.submit(submit, name))
                    self.assertTrue(waiting.wait(2))
            for task in tasks:
                task.result(timeout=3)
        self.assertEqual(order, ["pose1", "bag", "pose2", "article"])
        with self.assertRaises(ValueError), queue.turn():
            raise ValueError("inference")
        self.assertIsNone(queue.owner)

    def test_metal_crops_match_stacked_rgb_for_strided_images(self):
        pixels = np.arange(2 * 16 * 16 * 3, dtype=np.uint8).reshape(2, 16, 16, 3)
        crops = [frame[:, ::2] for frame in pixels]
        expected = np.stack(crops)[..., ::-1].transpose(0, 3, 1, 2).astype(np.float32) / np.float32(255)
        predictor = SimpleNamespace(model=SimpleNamespace(fp16=False), pre_transform=lambda images: images)
        actual = prepare_metal_images(predictor, crops)
        self.assertTrue(actual.is_contiguous())
        np.testing.assert_array_equal(actual.numpy(), expected)

    def test_bag_copy_wait_does_not_block_another_pose_submission(self):
        waiting, release = Event(), Event()
        bag = SimpleNamespace(device=torch.device("mps"), preprocess=Mock(), inference=Mock())
        configure_metal_predictor(bag, sequential_views=True)
        def simulate_copy(fn, view, device):
            waiting.set()
            self.assertTrue(release.wait(4))
            return view

        pixels = torch.arange(6).reshape(2, 3)
        with patch("core.detector.metal_forward", side_effect=simulate_copy), ThreadPoolExecutor(2) as pool:
            task = pool.submit(bag.inference, pixels)
            try:
                self.assertTrue(waiting.wait(2))
                # 가져온 원래 함수를 호출해 실제 공용 잠금에 다른 스레드가 들어가는지 확인한다.
                pose = pool.submit(metal_forward, lambda x: x, pixels, "cpu")
                torch.testing.assert_close(pose.result(timeout=2), pixels)
                self.assertFalse(task.done())
            finally:
                release.set()
            torch.testing.assert_close(task.result(timeout=2), pixels)

    def test_metal_bag_forward_limits_device_input_and_preserves_cpu_batch_order(self):
        pixels = torch.arange(5 * 3 * 4 * 4, dtype=torch.float32).view(5, 3, 4, 4)
        for sequential in (False, True):
            with self.subTest(sequential=sequential):
                predictor = SimpleNamespace(device=torch.device("mps"), preprocess=Mock(),
                                            inference=Mock(), done_warmup=True)
                configure_metal_predictor(predictor, sequential_views=sequential)
                with patch("core.detector.metal_forward", side_effect=lambda fn, view, dev: view + 1) as forward:
                    actual = predictor.inference(pixels)
                sizes = [len(call.args[1]) for call in forward.call_args_list]
                self.assertEqual(sizes, [1] * 5 if sequential else [5])
                torch.testing.assert_close(actual, pixels + 1)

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
                output = predictor.inference(SimpleNamespace(to=lambda _, **kwargs: pixels))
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
        # 첫 카메라의 후처리를 멈춘 상태에서 두 번째 카메라가 자신의 입력과 결과로 먼저 완료되는지 확인한다.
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

    def test_live_stall_needs_a_matching_torso_and_new_appearance(self):
        frame = np.zeros((320, 320, 3), dtype=np.uint8)
        original = np.array([1., 0.], dtype=np.float32)
        points = np.zeros((17, 3), dtype=np.float32)
        points[[5, 6, 11, 12]] = [[55, 60, .95], [85, 60, .95], [60, 130, .95], [80, 130, .95]]
        person = {"bbox": [20, 20, 120, 220], "conf": .95, "keypoints": points}
        for case in ("same", "one_second", "different", "hidden", "shifted", "expired", "ambiguous"):
            with self.subTest(case=case):
                tracker = HumanTracker(embedder=Mock(), live_continuity=True)
                for i in range(4):
                    tracker.update([person], frame, embeds=[original], source_seconds=i / 3)
                moved = points.copy()
                moved[:, 0] += 70
                if case == "hidden":
                    moved[[11, 12], 2] = 0.
                if case == "shifted":
                    moved[:, 1] += 50
                people = [{"bbox": [90, 20, 190, 220], "conf": .95, "keypoints": moved}]
                features = [np.array([0., 1.]) if case == "different" else original]
                if case == "ambiguous":
                    people.append({"bbox": [190, 20, 290, 220], "conf": .95})
                    features.append(original)
                seconds = {"one_second": 2., "expired": 3.5}.get(case, 8 / 3)
                tracks = tracker.update(people, frame, embeds=features, source_seconds=seconds)
                self.assertEqual([t["track_id"] for t in tracks if t["observed"]],
                                 [1] if case in ("same", "one_second") else [])

    def test_live_stall_refreshes_appearance_even_when_boxes_overlap(self):
        embedder = Mock()
        embedder.predict.side_effect = lambda crops: [np.ones(128, dtype=np.float32) for _ in crops]
        tracker = HumanTracker(embedder=embedder, reuse_appearance=True, live_continuity=True)
        person = {"bbox": [10, 10, 45, 100], "conf": .95}
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        for t in (0., 1 / 3, 2 / 3, 2.):
            tracker.update([person], frame, source_seconds=t)
        self.assertEqual(embedder.predict.call_count, 3)
        self.assertEqual(tracker.reused_embeddings, 1)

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
