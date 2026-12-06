"""한 워커 내에서 동일한 Metal 포즈 가중치를 공유하고 요청 순서대로 결과를 돌려준다."""

from collections import Counter, deque
from concurrent.futures import Future
from contextlib import contextmanager
from threading import Condition, Lock, Thread
from time import monotonic

import torch


class PoseBatcher:
    def __init__(self, detector, *, max_batch=4, wait_seconds=0):
        self.detector = detector
        self.max_batch = max_batch
        self.wait_seconds = wait_seconds
        self.pending = deque()
        self.ready = Condition()
        self.closed = False
        self.batch_sizes = Counter()
        self.thread = Thread(target=self.run, name="metal-pose", daemon=True)
        self.thread.start()

    def detect(self, frame, *, confidence, resolution):
        key = (confidence, resolution, frame.shape)
        result = Future()
        with self.ready:
            if self.closed:
                raise RuntimeError("포즈 배치 실행기가 종료됐습니다.")
            self.pending.append((key, frame, result))
            self.ready.notify()
        return result.result()

    @torch.inference_mode()
    def run(self):
        while True:
            with self.ready:
                self.ready.wait_for(lambda: self.pending or self.closed)
                if not self.pending:
                    return
                key, frame, result = self.pending.popleft()
                frames, results = [frame], [result]
                deadline = monotonic() + self.wait_seconds
                # 입력 모양과 설정을 맞춰 단일 입력과 같은 전처리 및 신뢰도 기준을 사용한다.
                while len(frames) < self.max_batch:
                    for index, (other, image, future) in enumerate(self.pending):
                        if other == key:
                            del self.pending[index]
                            frames.append(image)
                            results.append(future)
                            break
                    else:
                        remaining = deadline - monotonic()
                        if remaining <= 0 or self.closed:
                            break
                        self.ready.wait(remaining)
                self.batch_sizes[len(frames)] += 1
            confidence, resolution, _ = key
            try:
                outputs = self.detector.detect_batch(frames, confidence=confidence, resolution=resolution)
                if len(outputs) != len(results):
                    raise RuntimeError("포즈 배치의 요청과 결과 개수가 일치하지 않습니다.")
            except Exception as error:
                for result in results:
                    result.set_exception(error)
            else:
                for result, output in zip(results, outputs):
                    result.set_result(output)

    def statistics(self):
        with self.ready:
            return dict(self.batch_sizes)

    def close(self):
        with self.ready:
            self.closed = True
            self.ready.notify_all()
        self.thread.join()


class PoseBatchPool:
    def __init__(self):
        self.lock = Lock()
        self.entries = {}

    @contextmanager
    def acquire(self, key, create_detector):
        # 첫 채널이 로드하는 중에 다른 채널이 같은 가중치를 중복 로드하지 못하게 한다.
        with self.lock:
            if key in self.entries:
                batcher, count = self.entries[key]
            else:
                batcher, count = PoseBatcher(create_detector()), 0
            self.entries[key] = batcher, count + 1
        try:
            yield batcher
        finally:
            with self.lock:
                _, count = self.entries[key]
                if count == 1:
                    batcher.close()
                    del self.entries[key]
                else:
                    self.entries[key] = batcher, count - 1


pose_batches = PoseBatchPool()
