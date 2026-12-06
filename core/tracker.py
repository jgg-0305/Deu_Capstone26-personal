"""DeepSORT를 사용해 프레임 사이에서 같은 인물의 ID를 유지한다. 검출 상자와 관절을 같이 전달하며, 잠시 가려진 트랙은 유지하되 실제
관측과 구분한다.
"""

from deep_sort_realtime.deepsort_tracker import DeepSort
from deep_sort_realtime.deep_sort.iou_matching import iou
from deep_sort_realtime.deep_sort.tracker import Tracker
import numpy as np
import torch


class LiveTracker(Tracker):
    """건너뛴 프레임 때문에 예측 상자가 어긋났을 때 직전 관측을 한 번 더 비교한다."""

    source_interval = 0.
    previous_interval = 0.

    def predict(self):
        # DeepSORT는 예측 전에 마지막 실측 상자를 비우므로 연결에 필요한 값만 보관한다.
        self.earlier_boxes = getattr(self, "previous_boxes", {})
        self.previous_boxes = {track.track_id: track.original_ltwh for track in self.tracks
                               if track.time_since_update == 0 and track.original_ltwh is not None}
        super().predict()

    def _match(self, detections):
        matches, unmatched, remaining = super()._match(detections)
        if not 0. < self.source_interval <= 1.05 or len(detections) != 1:
            return matches, unmatched, remaining
        recent = [i for i, track in enumerate(self.tracks) if track.time_since_update <= 2]
        if len(recent) != 1 or recent[0] not in unmatched:
            return matches, unmatched, remaining
        index = recent[0]
        track = self.tracks[index]
        detection = detections[0]
        previous_box = self.previous_boxes.get(track.track_id)
        if (track.time_since_update != 1 or not track.is_confirmed() or not track.features
                or previous_box is None or detection.confidence < .75):
            return matches, unmatched, remaining
        previous, current = track.features[-1], detection.feature
        denominator = np.linalg.norm(previous) * np.linalg.norm(current)
        if denominator <= 0:
            return matches, unmatched, remaining
        similarity = np.dot(previous, current) / denominator
        overlap = iou(previous_box, detection.ltwh[None])[0]
        if self.source_interval > .75:
            earlier_box = self.earlier_boxes.get(track.track_id)
            if (earlier_box is None or not 0. < self.previous_interval <= .5
                    or overlap < .12 or similarity < .75):
                return matches, unmatched, remaining
            left, top, width, height = previous_box
            new_left, new_top, new_width, new_height = detection.ltwh
            old_center = earlier_box[0] + earlier_box[2] / 2
            center = left + width / 2
            velocity = (center - old_center) / self.previous_interval
            predicted = center + velocity * self.source_interval
            # 한 슬롯 이상 건너뛰면 직전 두 실측 상자가 예측한 이동과 비교한다.
            if (abs(velocity) < .25 * height or abs(new_left + new_width / 2 - predicted) > .22 * height
                    or not .85 * height <= new_height <= 1.18 * height
                    or abs(new_top + new_height / 2 - top - height / 2) > .12 * height):
                return matches, unmatched, remaining
        elif overlap < .25:
            # 몸을 돌리며 옆으로 움직일 때 상자 너비가 바뀌어도 높이와
            # 세로 중심이 유지되고 외형이 더 강하게 일치하면 연결한다.
            _, top, _, height = previous_box
            _, new_top, _, new_height = detection.ltwh
            if (overlap < .20 or similarity < .85 or not .85 * height <= new_height <= 1.18 * height
                    or abs(new_top + new_height / 2 - top - height / 2) > .12 * height):
                return matches, unmatched, remaining
        elif similarity < .75:
            return matches, unmatched, remaining
        # 오래된 트랙이 먼저 연결됐더라도 최근 관측과 일치하면 같은 ID를 이어 간다.
        return [(index, 0)], [i for i in range(len(self.tracks)) if i != index], []


class HumanTracker:
    """DeepSORT 래퍼. YOLO 감지 결과를 받아 트랙 ID를 부여.

    경량화/반응성:
      - n_init=2  : 2프레임만 관측되면 트랙 확정 (기본 3 → 박스 표시 지연 감소)
      - embedder_gpu : CUDA 가용 시 외형 임베더를 GPU 에서 실행
    """

    def __init__(self, max_age: int = 30, n_init: int = 2, embedder=None, *,
                 reuse_appearance=False, max_appearance_samples: int | None = None, live_continuity=False):
        options = {"embedder": None} if embedder is not None else {}
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            nn_budget=max_appearance_samples,
            embedder_gpu=torch.cuda.is_available(),
            **options,
        )
        if embedder is not None:
            self.tracker.embedder = embedder
        if live_continuity:
            self.tracker.tracker = LiveTracker(self.tracker.tracker.metric, max_age=max_age, n_init=n_init)
        self.live_continuity = live_continuity
        self._previous_seconds = None
        self.reuse_appearance = reuse_appearance
        self.reused_embeddings = 0
        self._consecutive_reuses = 0

    def _reuse_embedding(self, raw):
        # 후보가 하나이고 직전의 확정 트랙과 크게 겹칠 때만 기존 외형을 짧게 재사용한다.
        tracks = self.tracker.tracker.tracks
        if self._consecutive_reuses >= 2 or len(raw) != 1 or raw[0][1] < .60:
            return None
        recent = [track for track in tracks if track.time_since_update <= 2]
        if len(recent) != 1:
            return None
        track = recent[0]
        if not track.is_confirmed() or track.time_since_update != 0 or not track.features:
            return None
        current = np.asarray([raw[0][0]])
        previous = track.original_ltwh
        if previous is None or iou(previous, current)[0] < .75:
            return None
        # 오래된 추적 상자가 같은 위치에 남아 있으면 모델 외형을 다시 비교한다.
        if any(other is not track and iou(other.to_ltwh(), current)[0] >= .10 for other in tracks):
            return None
        return [track.features[-1]]

    def warmup_live(self):
        if torch.cuda.is_available():
            self.tracker.embedder.predict([np.zeros((128, 64, 3), dtype=np.uint8)])

    def update(self, detections: list[dict], frame: np.ndarray, embeds=None, *, source_seconds=None) -> list[dict]:
        """
        detections: HumanDetector.detect() 결과
        검출 결과 사전의 목록을 반환한다.
          { 'track_id': int, 'bbox': [x1,y1,x2,y2] }
        """
        # 추적기의 입력 형식은 좌상단 좌표, 너비, 높이, 신뢰도와 클래스 번호다.
        raw = []
        supplementary = []
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue
            raw.append(([x1, y1, w, h], d["conf"], 0))
            supplementary.append(d.get("keypoints"))

        # 검출이 잠시 없어도 확정된 트랙은 최대 소실 프레임까지 유지한다.
        cached = self._reuse_embedding(raw) if self.reuse_appearance and embeds is None else None
        self._consecutive_reuses = self._consecutive_reuses + 1 if cached is not None else 0
        self.reused_embeddings += cached is not None
        if self.live_continuity:
            interval = (source_seconds - self._previous_seconds
                        if source_seconds is not None and self._previous_seconds is not None else 0.)
            self.tracker.tracker.previous_interval = self.tracker.tracker.source_interval
            self.tracker.tracker.source_interval = interval
            self._previous_seconds = source_seconds
        tracks = self.tracker.update_tracks(raw, embeds=cached if cached is not None else embeds,
                                           frame=frame, others=supplementary)
        results = []
        for t in tracks:
            # 연속 프레임에서 충분히 관측되지 않은 잠정 트랙은 제외
            if not t.is_confirmed():
                continue
            observed = t.time_since_update == 0
            # 관절과 정규화 상자는 같은 검출에서 가져와 다른 사람의 관절이 섞이지 않게 한다.
            ltrb = t.to_ltrb(orig=True) if observed else t.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)
            results.append({
                # DeepSORT가 track_id를 문자열로 반환하므로 명시적 변환 필요 (f-string 외 % 연산 오류 방지)
                "track_id": int(t.track_id),
                "bbox": [x1, y1, x2, y2],
                "observed": observed,
                "missing_frames": t.time_since_update,
                "keypoints": t.get_det_supplementary() if observed else None,
            })
        return results
