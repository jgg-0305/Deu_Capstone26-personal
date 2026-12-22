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
    last_torso = current_torso = None

    def predict(self):
        # DeepSORT는 예측 전에 마지막 실측 상자를 비우므로 연결에 필요한 값만 보관한다.
        self.earlier_boxes = getattr(self, "previous_boxes", {})
        self.previous_boxes = {track.track_id: track.original_ltwh for track in self.tracks
                               if track.time_since_update == 0 and track.original_ltwh is not None}
        self.previous_joints = {track.track_id: track.get_det_supplementary() for track in self.tracks
                                if track.track_id in self.previous_boxes}
        super().predict()

    @staticmethod
    def _consistent_torso(previous_box, previous, box, current):
        """긴 처리 지연 후 상자 중심과 양쪽 어깨·골반의 상대 위치를 실측끼리 비교한다."""
        if previous is None or current is None:
            return False
        old_height, height = previous_box[3], box[3]
        if not .8 * old_height <= height <= 1.25 * old_height:
            return False
        old_center = previous_box[:2] + previous_box[2:] / 2
        center = box[:2] + box[2:] / 2
        dx, dy = abs(center - old_center) / old_height
        if dx > .4 or dy > .15:
            return False
        torso = [5, 6, 11, 12]
        old, new = previous[torso], current[torso]
        visible = (old[:, 2] >= .6) & (new[:, 2] >= .6)
        if visible.sum() < 3:
            return False
        # 각 시점의 상자 중심과 높이를 기준으로 몸통 관절을 비교한다. 양쪽에서 확인된
        # 관절 중 하나라도 크게 어긋나면 평균값에 가려지지 않도록 최댓값으로 판정한다.
        offsets = (old[visible, :2] - old_center) / old_height - (new[visible, :2] - center) / height
        return np.linalg.norm(offsets, axis=1).max() <= .15

    @staticmethod
    def torso_signature(points, frame):
        # 몸을 숙이거나 다리가 가려지면 검출 상자 높이가 달라진다. 실측 어깨와 골반
        # 중심으로 크기를 재고 작은 옷 영역의 중앙값만 남겨 원본 프레임은 보관하지 않는다.
        if points is None or frame is None:
            return None
        joints = np.asarray(points)[[5, 6, 11, 12]]
        if not np.isfinite(joints).all() or joints[:, 2].min() < .7:
            return None
        shoulders, hips = joints[:, :2].reshape(2, 2, 2).mean(axis=1)
        length = np.linalg.norm(hips - shoulders)
        if length < 24 or hips[1] - shoulders[1] < .65 * length:
            return None
        center = (shoulders + hips) / 2
        x, y = center.astype(int)
        r = int(length * .16)
        if x < r or y < r or x + r > frame.shape[1] or y + r > frame.shape[0]:
            return None
        color = np.median(frame[y-r:y+r:2, x-r:x+r:2], axis=(0, 1))
        # 무채색이나 어두운 영역은 다른 사람을 구분하는 근거로 쓰지 않는다.
        if np.ptp(color) < 25 or color.max() < 45:
            return None
        return center, length, color

    def _same_torso_after_gap(self, similarity):
        if self.last_torso is None or self.current_torso is None or similarity < .69:
            return False
        old, scale, before = self.last_torso
        new, size, after = self.current_torso
        dx, dy = abs(new - old) / scale
        # 조명 변화는 허용하되 색 비율과 밝기, 이동 속도, 몸통 크기를 모두 확인한다.
        return (.8 <= size / scale <= 1.25 and dy <= .45
                and dx <= min(2.5, 1.5 * self.source_interval)
                and np.max(abs(before - after)) <= 30
                and np.linalg.norm(before / before.sum() - after / after.sum()) <= .09)

    def _match(self, detections):
        matches, unmatched, remaining = super()._match(detections)
        # 먼저 DeepSORT 결과를 구한 뒤, 최근에 본 한 사람을 놓친 상황만 보완한다.
        # 검출이 여럿이면 예전 ID를 다른 사람에게 넘길 위험이 있어 기본 결과를 유지한다.
        if not 0. < self.source_interval <= 2.35 or len(detections) != 1:
            return matches, unmatched, remaining
        recent = [i for i, track in enumerate(self.tracks) if track.time_since_update <= 2]
        if len(recent) != 1 or recent[0] not in unmatched:
            return matches, unmatched, remaining
        index = recent[0]
        track = self.tracks[index]
        detection = detections[0]
        previous_box = self.previous_boxes.get(track.track_id)
        if (track.time_since_update != 1 or not track.is_confirmed() or not track.features
                or previous_box is None):
            return matches, unmatched, remaining
        previous, current = track.features[-1], detection.feature
        denominator = np.linalg.norm(previous) * np.linalg.norm(current)
        if denominator <= 0:
            return matches, unmatched, remaining
        similarity = np.dot(previous, current) / denominator
        # 3fps에서 최대 6개 슬롯이 빠진 경우만 보충한다. 이미 배정된 검출이나
        # 여러 사람 사이의 모호한 연결은 DeepSORT의 결정을 유지한다.
        if (not matches and .5 < self.source_interval and detection.confidence >= .65
                and self._same_torso_after_gap(similarity)):
            return [(index, 0)], [i for i in range(len(self.tracks)) if i != index], []
        if self.source_interval > 2.05 or detection.confidence < .75:
            return matches, unmatched, remaining
        overlap = iou(previous_box, detection.ltwh[None])[0]
        if self.source_interval > .75:
            # 분석이 밀린 동안 멈추거나 방향을 바꾸면 등속 예측이 어긋난다. 미배정 검출 중
            # 외형과 실측 몸통이 모두 맞으면 복구하고, 1초 이내에는 기존 이동 예측도 검사한다.
            if (not matches and overlap >= .12 and similarity >= .8
                    and self._consistent_torso(previous_box, self.previous_joints.get(track.track_id),
                                               detection.ltwh, detection.others)):
                return [(index, 0)], [i for i in range(len(self.tracks)) if i != index], []
            earlier_box = self.earlier_boxes.get(track.track_id)
            if (self.source_interval > 1.05 or earlier_box is None or not 0. < self.previous_interval <= .5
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
        # 외형을 계속 복사하면 화면에 다른 사람이 들어와도 비교할 새 특징이 없다.
        # 연속 재사용을 제한해 위치가 안정적인 동안에도 주기적으로 외형을 다시 추출한다.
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

        interval = (source_seconds - self._previous_seconds
                    if source_seconds is not None and self._previous_seconds is not None else 0.)
        # 지연 후 재연결할 때 이전 외형을 그대로 쓰면 유사도가 항상 1이 되므로 새로 추출한다.
        reuse = self.reuse_appearance and embeds is None and 0. <= interval <= .75
        cached = self._reuse_embedding(raw) if reuse else None
        self._consecutive_reuses = self._consecutive_reuses + 1 if cached is not None else 0
        self.reused_embeddings += cached is not None
        # 직전 두 실측 간격을 소스 시각으로 넘겨 프레임 누락 시에도 이동 방향을 비교할 수 있게 한다.
        if self.live_continuity:
            live = self.tracker.tracker
            live.last_torso = live.current_torso
            live.current_torso = live.torso_signature(supplementary[0], frame) if len(raw) == 1 else None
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
            # missing_frames는 추적기가 갱신된 횟수를 기준으로 센다. 수신 대기열에서
            # 미리 버린 프레임 수는 여기에 포함되지 않아 영상 시각의 공백과 다를 수 있다.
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
