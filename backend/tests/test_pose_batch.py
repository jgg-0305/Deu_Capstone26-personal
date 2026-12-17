"""포즈 배치 결과가 원래 요청으로 돌아가고 공유 모델이 한 번만 로드되는지 검증한다."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import unittest
from unittest.mock import Mock

import numpy as np

from backend.pose_batch import PoseBatcher, PoseBatchPool


class PoseBatchTests(unittest.TestCase):
    def test_compatible_frames_share_a_batch_and_keep_their_results(self):
        detector = Mock()
        detector.detect_batch.side_effect = lambda frames, confidence, resolution: [
            (int(frame[0, 0]), confidence, resolution) for frame in frames
        ]
        batcher = PoseBatcher(detector, wait_seconds=.10)
        # 요청 네 개를 동시에 보내고, 신뢰도와 입력 모양이 같은 두 개만 묶이는지 확인한다.
        start = Barrier(4)

        def detect(value, confidence, dimension):
            start.wait()
            return batcher.detect(np.full((dimension, dimension), value), confidence=confidence, resolution=480)

        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = [pool.submit(detect, *request) for request in (
                    (1, .6, 16), (2, .6, 16), (3, .5, 16), (4, .6, 18),
                )]
                self.assertEqual([future.result(timeout=3) for future in futures],
                                 [(1, .6, 480), (2, .6, 480), (3, .5, 480), (4, .6, 480)])
            self.assertEqual(batcher.statistics(), {1: 2, 2: 1})
        finally:
            batcher.close()

    def test_same_checkpoint_shares_one_detector_until_the_last_release(self):
        pool = PoseBatchPool()
        factory = Mock()
        with pool.acquire(("mps", "pose.pt", "digest"), factory) as first:
            with pool.acquire(("mps", "pose.pt", "digest"), factory) as second:
                self.assertIs(second, first)
                factory.assert_called_once()
            self.assertTrue(first.thread.is_alive())
        self.assertFalse(first.thread.is_alive())

    def test_batch_error_reaches_callers_and_next_batch_runs(self):
        detector = Mock()
        detector.detect_batch.side_effect = [[], [["next"]]]
        batcher = PoseBatcher(detector, wait_seconds=0)
        try:
            frame = np.zeros((1, 1))
            with self.assertRaisesRegex(RuntimeError, "요청과 결과"):
                batcher.detect(frame, confidence=.6, resolution=480)
            self.assertEqual(batcher.detect(frame, confidence=.6, resolution=480), ["next"])
        finally:
            batcher.close()
