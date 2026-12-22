"""손목 주변 상품을 검출하고 같은 사람의 손에 연결한다. 관측 시각, 손과 상품의 상대 이동, 상품 외관을 함께 확인해 짧은 검출 누락을
이어간다. 움직인 상품이 가려졌을 때 주변 증거를 검토하고 흡연 후보와의 충돌을 조정한다.
"""
from dataclasses import dataclass
from math import hypot
from threading import Lock

import cv2
import numpy as np


def wrist_roi(wrist, elbow, scale, width, height):
    x, y = wrist[:2]
    if elbow is not None:
        offset = (np.asarray(wrist[:2]) - np.asarray(elbow[:2])) * .25
        x, y = np.asarray((x, y)) + np.clip(offset, -.1 * scale, .1 * scale)
    radius = int(np.clip(scale * .38, 38, 230))
    return max(0, int(x)-radius), max(0, int(y)-radius), min(width, int(x)+radius), min(height, int(y)+radius)


def bright_regions(frame, point, scale):
    """색상으로 구분하기 어려운 작은 물건에서 손의 이동을 따라가는 밝은 부분을 찾는다."""
    x, y = map(int, point)
    radius = max(12, round(.10 * scale))
    left, top = max(0, x - radius), max(0, y - radius)
    right, bottom = min(frame.shape[1], x + radius), min(frame.shape[0], y + radius)
    if left >= right or top >= bottom:
        return
    gray = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
    _, _, stats, centers = cv2.connectedComponentsWithStats((gray >= 160).astype(np.uint8))
    for (u, v, width, height, area), (cx, cy) in zip(stats[1:], centers[1:]):
        pos = (cx + left, cy + top)
        if (0 < u and u + width < right - left and 0 < v and v + height < bottom - top
                and max(24, .0002 * scale**2) <= area <= .003 * scale**2
                and .33 <= width / height <= 3 and hypot(pos[0] - point[0], pos[1] - point[1]) <= .07 * scale):
            yield pos, int(area)


def article_appearance(frame, box):
    x1, y1, x2, y2 = map(int, box)
    crop = frame[y1:y2, x1:x2]
    if not crop.size:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 조명에 따라 달라지는 명도는 빼고 색상과 채도의 분포를 비교한다.
    # 상자 크기가 달라져도 비교할 수 있도록 각 구간의 픽셀 수를 비율로 바꾼다.
    histogram = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten()
    return histogram / max(1., float(histogram.sum()))


@dataclass
class PocketRecheck:
    """멀리서 들고 오던 상품이 주머니 앞에 다시 보인 연속 실측. 기존 상품의 검출 횟수와 구별한다."""
    slot: int
    box: tuple
    wrist: tuple
    appearance: np.ndarray
    observations: int = 1
    missing: int = 0


@dataclass
class Carry:
    origin: tuple
    offset: tuple
    # last는 마지막으로 상품을 확인한 영상 시각(초)이다. weak_link나 광학 흐름으로
    # 상자를 옮기면 box_slot만 전진하므로 가림 시간을 계산할 때 두 값을 구분한다.
    last: float
    appearance: np.ndarray
    box: tuple
    wrist: tuple
    maximum_hip_distance: float | None
    last_hip_distance: float | None
    box_slot: int
    maximum_item_hip_distance: float | None = None
    last_item_hip_distance: float | None = None
    minimum_item_hip_distance: float | None = None
    close_item_hits: int = 0
    hits: int = 1
    distance: float = 0.
    bridge_frames: int = 0
    pocket_reacquired: bool = False
    resumed_close_hits: int | None = None
    last_appearance: np.ndarray | None = None
    # box와 wrist는 중간 추정으로 바뀔 수 있다. 손을 바꾸거나 주머니를 재검사할 때는
    # 마지막으로 직접 확인한 상품과 손목 위치를 함께 사용한다.
    observed_box: tuple | None = None
    observed_wrist: tuple | None = None
    observed_views: frozenset = frozenset()
    hands_met: bool = False
    transferred: bool = False
    pocket_misses: int = 0
    pocket_hip: tuple | None = None
    recheck: PocketRecheck | None = None


def _recheck_at_pocket(state, detections, used, slot, wrist, hip, scale, frame):
    """손에 가려진 작은 재검출은 세 번 연속 일치한 뒤에만 사라짐을 검사한다."""
    prior = state.recheck
    state.recheck = None
    if prior is not None and slot != prior.slot + 1:
        return False
    x, y = wrist
    original = state.observed_box
    area = (original[2] - original[0]) * (original[3] - original[1])
    for index, (box, score, appearance) in enumerate(detections):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if hypot(cx - x, cy - y) > .10 * scale or hypot(cx - hip[0], cy - hip[1]) > .13 * scale:
            continue
        # 다른 손이 차지한 검출을 가져오거나, 주머니에 여전히 보이는 물건을 소실로 세지 않는다.
        if index in used or (prior is not None and prior.missing):
            return False
        # 마지막 프레임은 상품이 돌아가거나 가려져 색 분포가 달라질 수 있다.
        # 일반 재연결과 같이 누적 외관도 대조하고, 상품 자체가 골반 쪽으로 왔는지 확인한다.
        visual = min(cv2.compareHist(reference, appearance, cv2.HISTCMP_BHATTACHARYYA)
                     for reference in (state.appearance, state.last_appearance))
        if (score < (.32 if prior is None else .25)
                or hypot(cx - state.origin[0], cy - state.origin[1]) < .20 * scale
                or state.maximum_item_hip_distance - hypot(cx - hip[0], cy - hip[1]) / scale < .16
                or not .25 * area <= (box[2] - box[0]) * (box[3] - box[1]) <= 2 * area
                or visual > .55):
            return False
        # 이동 초반의 실측이 적으면 주머니에서 다시 검출한 위치까지 대조한다.
        # 마지막 상품 상자를 같은 손목의 실제 이동량만큼 옮겼을 때 일치해야 한다.
        if prior is None and state.distance < .12:
            dx, dy = x - state.observed_wrist[0], y - state.observed_wrist[1]
            predicted_x = (original[0] + original[2]) / 2 + dx
            predicted_y = (original[1] + original[3]) / 2 + dy
            if hypot(dx, dy) < .20 * scale or hypot(cx - predicted_x, cy - predicted_y) > .12 * scale:
                return False
        if prior is not None:
            dx = cx - (prior.box[0] + prior.box[2]) / 2
            dy = cy - (prior.box[1] + prior.box[3]) / 2
            if (hypot(dx - (x - prior.wrist[0]), dy - (y - prior.wrist[1])) > .08 * scale
                    or cv2.compareHist(prior.appearance, appearance, cv2.HISTCMP_BHATTACHARYYA) > .40):
                return False
        state.recheck = PocketRecheck(slot, box, wrist, appearance, prior.observations + 1 if prior else 1)
        used.add(index)
        return False
    if prior is None or prior.observations < 3:
        return False
    # 손에 그대로 들려 있거나 그 자리에 내려놓은 상품은 검출기 누락으로 처리한다.
    dx, dy = x - prior.wrist[0], y - prior.wrist[1]
    left, top, right, bottom = prior.box
    shifted = left + dx, top + dy, right + dx, bottom + dy
    for box, minimum_change in ((shifted, .45), (prior.box, .20)):
        if not (0 <= box[0] < box[2] <= frame.shape[1] and 0 <= box[1] < box[3] <= frame.shape[0]):
            return False
        current = article_appearance(frame, box)
        if current is None:
            return False
        if cv2.compareHist(prior.appearance, current, cv2.HISTCMP_BHATTACHARYYA) < minimum_change:
            prior.missing = 0
            break
    else:
        prior.missing += 1
    prior.slot = slot
    state.recheck = prior
    return prior.missing >= 2


def follow_box(previous_gray, gray, box, wrist_delta, scale):
    """주변 영상 특징과 손목 이동이 일치할 때만 마지막 상품 상자의 위치를 이어 간다."""
    x1, y1, x2, y2 = map(int, box)
    h, w = gray.shape
    x1, x2 = max(0, x1), min(w, x2+1)
    y1, y2 = max(0, y1), min(h, y2+1)
    patch = previous_gray[y1:y2, x1:x2]
    if min(patch.shape, default=0) < 5:
        return None
    corners = cv2.goodFeaturesToTrack(patch, maxCorners=18, qualityLevel=.025, minDistance=2)
    if corners is None or len(corners) < 4:
        return None
    old = corners + np.array([x1, y1], dtype=np.float32)
    predicted = old + np.array(wrist_delta, dtype=np.float32)
    options = dict(winSize=(15, 15), maxLevel=2,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .03),
                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    new, status1, _ = cv2.calcOpticalFlowPyrLK(previous_gray, gray, old, predicted.copy(), **options)
    if new is None:
        return None
    # 현재 프레임에서 이전 위치로 역추적해 왕복 오차가 큰 특징점을 제외한다.
    back, status2, _ = cv2.calcOpticalFlowPyrLK(gray, previous_gray, new, old.copy(), **options)
    if back is None:
        return None
    valid = status1.ravel().astype(bool) & status2.ravel().astype(bool)
    valid &= np.linalg.norm((back-old).reshape(-1, 2),axis=1) <= 2.0
    if valid.sum() < 4 or valid.mean() < .55:
        return None
    shifts = (new-old).reshape(-1,2)[valid]
    delta = np.median(shifts, axis=0)
    if (np.median(np.linalg.norm(shifts-delta,axis=1)) > max(2., .025*scale)
            or np.linalg.norm(delta-wrist_delta) > max(4., .085*scale)):
        return None
    dx,dy = delta.tolist()
    shifted = (box[0]+dx, box[1]+dy, box[2]+dx, box[3]+dy)
    return shifted if 0 <= shifted[0] < shifted[2] <= w and 0 <= shifted[1] < shifted[3] <= h else None


class ArticleTracker:
    """같은 손에 연결된 상품이 움직인 뒤 골반 가까이에서 짧게 사라졌는지 확인한다."""
    def __init__(self, *, pocket_recovery=False, continuous_carry=False, strict_concealment=False,
                 recover_compressed=False, include_conventional=False):
        self.pocket_recovery = pocket_recovery
        self.continuous_carry = continuous_carry
        self.strict_concealment = strict_concealment
        self.recover_compressed = recover_compressed
        self.include_conventional = include_conventional
        self.tracks = {}
        self.active = {}
        self.conventional_active = {}
        self.slot = None
        self.gray = None
        self.bridged_frames = 0
        self.weak_bridged_frames = 0
        self.reacquired_tracks = 0
        self.trace = None
        self.pocket_pose_until = -1.
        self.extended_wrists = set()
        self.pickup_until_slot = -1

    def needs_frame(self, now):
        return self.slot != int(now * 3 + 1e-6)

    def pocket_recheck_slots(self):
        """다음 프레임 분석 중에도 보존할 연속 실측 수. 한 번 더 보이는 경우 한 슬롯을 더 둔다."""
        checks = (state.recheck for state in self.tracks.values() if state.recheck is not None)
        remaining = max((max(0, 3 - check.observations) + (2 - check.missing) + int(not check.missing)
                         for check in checks if check.slot == self.slot), default=0)
        return max(remaining, self.pickup_until_slot - self.slot) if self.slot is not None else 0

    # 두 손 사이 이동이나 주머니 주변 재관측이 진행 중이면 이어지는 분석 슬롯에 우선권을 준다.
    def waiting_for_pocket_observation(self, now):
        return self.recover_compressed and (
            now <= self.pocket_pose_until or any(
                (state.hands_met or state.transferred) and 0 < now - state.last <= 1.34
                for state in self.tracks.values()
            )
        )

    def reset(self):
        self.tracks.clear()
        self.active.clear()
        self.conventional_active.clear()
        self.slot = None
        self.gray = None
        self.pocket_pose_until = -1.
        self.extended_wrists.clear()
        self.pickup_until_slot = -1
        self.trace = None

    def wrist_estimates(self, tracks, now, shape):
        """최근 상품 검출 위치를 손목 이동만큼 옮겨 재검출할 영역을 구한다."""
        if self.slot is None or int(now * 3 + 1e-6) != self.slot + 1:
            return []
        height, width = shape[:2]
        estimates = []
        for track in tracks:
            points = track.get("keypoints")
            if points is None or not track.get("observed", True):
                continue
            scale = max(1, track["bbox"][3] - track["bbox"][1])
            for wrist in (9, 10):
                state = self.tracks.get((track["track_id"], wrist))
                if (state is None or state.hits < 2 or state.observed_box is None
                        or now - state.last > .70 or points[wrist, 2] < .70):
                    continue
                dx, dy = points[wrist, :2] - state.observed_wrist
                if hypot(dx, dy) > .25 * scale:
                    continue
                left, top, right, bottom = state.observed_box
                box = (float(left + dx), float(top + dy), float(right + dx), float(bottom + dy))
                if 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height:
                    estimates.append((box, state.last_appearance))
        return estimates

    def update(self, tracks, detections, now, frame=None, *, views=None):
        # 상품 학습 자료의 초당 3프레임에 맞춰 추적 상태를 갱신한다.
        slot = int(now * 3 + 1e-6)
        if self.slot is not None and slot < self.slot:
            self.reset()
        if self.slot == slot:
            return dict(self.active)
        # 손을 뻗은 직후의 검출과 광학 흐름은 인접한 두 슬롯에서만 비교한다.
        # 중간 표본이 빠졌을 때는 손목 위치를 다시 계산하고 아래 재관측 조건을 적용한다.
        consecutive = self.slot is not None and slot == self.slot+1
        prior_reaches = self.extended_wrists if consecutive else ()
        self.extended_wrists = set()
        self.slot = slot
        previous_gray = self.gray if consecutive else None
        # 이어 갈 상품이나 새 검출이 있을 때만 다음 광학 흐름 계산에 쓸 영상을 만든다.
        gray = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if frame is not None and (self.tracks or len(detections)) else None)
        if gray is not None and previous_gray is not None and gray.shape != previous_gray.shape:
            previous_gray = None
        self.gray = gray
        self.active = {tid: expiry for tid, expiry in self.active.items() if now <= expiry}
        self.conventional_active = {tid: expiry for tid, expiry in self.conventional_active.items() if now <= expiry}
        strict_pocket = self.pocket_recovery and self.strict_concealment
        recover_compressed = strict_pocket and self.recover_compressed
        # 아래 점수는 상품 검출 상자를 같은 손에 연결할 때 쓴다. 행동 분류와 경보에
        # 사용하는 신뢰도 기준은 별도 단계에서 적용한다.
        reacquire_score = .42 if recover_compressed else .45
        carry_minimum = 3 if recover_compressed else 4
        carry_deadline = 5.35 if recover_compressed else 5.
        minimum_score = .29 if recover_compressed else .30
        visible_hands = {(track['track_id'], wrist) for track in tracks
                         if track.get('observed', True) and track.get('keypoints') is not None
                         for wrist in (9, 10) if track['keypoints'][wrist, 2] >= .55} if strict_pocket else set()
        previous_keys = set(self.tracks)
        # 만료 직전에 주머니 재검사가 시작됐다면 나머지 두 실측과 가림 검사를 마칠
        # 시간만 허용한다. 슬롯이 끊기면 연장하지 않고 새 검사는 원래 기한 안에서만 시작한다.
        self.tracks = {key: state for key, state in self.tracks.items()
                       if now - state.last <= 1.34 or
                       (key in visible_hands and state.hits >= carry_minimum and state.last_item_hip_distance is not None
                        and state.last_item_hip_distance >= .23
                        and (now - state.last <= carry_deadline or (
                            state.recheck is not None and state.recheck.slot == slot - 1
                            and now - state.last <= carry_deadline + 2.)))}
        expired = sorted(previous_keys - self.tracks.keys())[:32]
        recovery_hits = 2 if self.continuous_carry else 3
        recovery_gap = .50 if self.continuous_carry else .70
        candidates = []
        weak_candidates = []
        transfers = {}
        hands = {}
        rejections = dict.fromkeys(("distance", "score", "drift", "appearance", "continuity"), 0)
        for track in tracks:
            if not track.get('observed', True) or track.get('keypoints') is None:
                continue
            tid, pts = track['track_id'], track['keypoints']
            scale = max(1, track['bbox'][3]-track['bbox'][1])
            for wrist, hip in ((9, 11), (10, 12)):
                if pts[wrist, 2] < .3:
                    continue
                # 같은 사람의 양손이 서로 다른 상품을 들 수 있어 손목별로 이력을 관리한다.
                # 이후 거리와 손목 대비 위치 차이는 사람 상자 높이를 1로 놓고 비교한다.
                key = (tid, wrist)
                x, y = pts[wrist, :2]
                hip_distance = hypot(x-pts[hip, 0], y-pts[hip, 1])/scale if pts[hip, 2] >= .3 else None
                hip_center = pts[hip, :2] if hip_distance is not None else None
                # 손을 거두는 동안 분석이 한꺼번에 밀리면 상품을 추적하기도 전에 사람 ID가 바뀐다.
                # 직전 슬롯에 멀리 뻗었던 같은 손의 관절이 두 번 모두 뚜렷할 때만 확인한다.
                reliable_arm = recover_compressed and min(pts[wrist, 2], pts[hip, 2]) >= .85
                if reliable_arm and hip_distance >= .40:
                    self.extended_wrists.add(key)
                withdrawing = reliable_arm and key in prior_reaches and .20 <= hip_distance <= .35
                other_wrist = 19 - wrist
                other_key = (tid, other_wrist)
                hands_met = (pts[wrist, 2] >= .70 and pts[other_wrist, 2] >= .70
                             and hypot(x-pts[other_wrist, 0], y-pts[other_wrist, 1]) <= .21 * scale)
                # 상품 재검출 직전의 관절 관측만으로도 다음 분석 프레임의 폐기를 늦춘다.
                if (recover_compressed and hands_met and hip_distance is not None
                        and .08 <= hip_distance <= .24 and y < hip_center[1]
                        and hypot(x-pts[other_wrist, 0], y-pts[other_wrist, 1]) <= .16 * scale):
                    self.pocket_pose_until = now + .70
                hands[key] = (x, y, scale, hip_distance, hip_center, pts[wrist, 2] >= .55, hands_met)
                for index, (box, score, appearance) in enumerate(detections):
                    source_views = views[index] if views is not None else frozenset()
                    cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
                    offset = ((cx-x)/scale, (cy-y)/scale)
                    distance = hypot(*offset)
                    # 두 영역에서 일치한 상품이 손 근처로 따라오면 초기 실측을 받을 시간을 확보한다.
                    # 대기열의 우선순위만 바꾸며 상품 연결·경보에 필요한 실측 횟수에는 더하지 않는다.
                    if (withdrawing and distance <= .13 and score >= .30
                            and 'regular' in source_views and 'compact' in source_views):
                        self.pickup_until_slot = slot + 5
                    # 두 손이 가까웠던 실제 상품 관측을 골반 쪽의 작은 재검출과 연결한다.
                    for previous_key in (key, other_key) if recover_compressed else ():
                        previous = self.tracks.get(previous_key)
                        if (previous is None or not previous.hands_met or previous.transferred
                                or now - previous.last > 1.05):
                            continue
                        left, top, right, bottom = previous.observed_box
                        old_x, old_y = (left+right)/2, (top+bottom)/2
                        if (hip_distance is not None and hip_distance <= .16
                                and pts[wrist, 2] >= .70 and pts[other_wrist, 2] >= .70
                                and distance <= .11
                                and hypot(old_x-hip_center[0], old_y-hip_center[1]) >= .18 * scale
                                and hypot(cx-hip_center[0], cy-hip_center[1]) <= .11 * scale
                                and hypot(cx-pts[other_wrist, 0], cy-pts[other_wrist, 1]) >= .17 * scale
                                and .08 * scale <= hypot(cx-old_x, cy-old_y) <= .30 * scale
                                and .26 <= score
                                and cv2.compareHist(previous.last_appearance, appearance,
                                                    cv2.HISTCMP_BHATTACHARYYA) <= .60):
                            transfers[key, index] = previous_key
                            candidates.append((distance - .30, key, index, (cx, cy), offset, False, False))
                            break
                    if (key, index) in transfers:
                        continue
                    if distance > .22 or score < minimum_score:
                        rejections["distance" if distance > .22 else "score"] += 1
                        continue
                    state = self.tracks.get(key)
                    drift = hypot(offset[0]-state.offset[0], offset[1]-state.offset[1]) if state else 0.
                    if state and drift > .19:
                        rejections["drift"] += 1
                        continue
                    visual = float(cv2.compareHist(state.appearance, appearance, cv2.HISTCMP_BHATTACHARYYA)) if state else 0.
                    switched_view = bool(state and source_views and state.observed_views
                                         and source_views.isdisjoint(state.observed_views))
                    latest_visual = (float(cv2.compareHist(state.last_appearance, appearance, cv2.HISTCMP_BHATTACHARYYA))
                                     if (recover_compressed or switched_view) and state
                                     and state.last_appearance is not None else visual)
                    if visual > .80:
                        rejections["appearance"] += 1
                        continue
                    overlap = 0.
                    pocket_reacquired = False
                    resumed_carry = False
                    if state:
                        dx,dy=x-state.wrist[0],y-state.wrist[1]
                        # 직전 상품 상자를 손목 이동량만큼 옮긴 뒤 겹침을 잰다. 손이 빠르게 움직여도
                        # 손안에서 상품의 상대 위치가 유지되면 같은 상품을 우선할 수 있다.
                        predicted = tuple(c + (dx if j%2==0 else dy) for j,c in enumerate(state.box))
                        overlap = intersection_over_union(predicted,box)
                        if self.pocket_recovery and hip_center is not None:
                            item_hip = hypot(cx-hip_center[0], cy-hip_center[1])/scale
                            prior_area = (state.box[2]-state.box[0])*(state.box[3]-state.box[1])
                            area = (box[2]-box[0])*(box[3]-box[1])
                            # 잠깐 끊긴 뒤 골반 가까이에 일부만 보인 경우다. 직전보다 상자 면적이
                            # 줄었는지와 상품이 골반을 향해 이동했는지를 함께 확인한다.
                            pocket_reacquired = (
                                state.hits >= recovery_hits and recovery_gap < now-state.last <= 1.06
                                and score >= .45 and pts[wrist, 2] >= .55
                                and distance <= .13 and drift <= .14 and visual <= .58
                                and hip_distance <= .22 and item_hip <= .15
                                and state.last_item_hip_distance is not None
                                and (state.last_item_hip_distance-item_hip >= .15
                                     or (self.continuous_carry and state.last_item_hip_distance >= .17
                                         and state.maximum_item_hip_distance-item_hip >= .16))
                                and .08*prior_area <= area <= .65*prior_area
                            )
                            # 공백이 길면 비슷한 크기의 상품이 다시 보였을 때 운반 이력을 살린다.
                            # 이후 골반 근처의 관측 횟수는 재연결한 시점부터 다시 센다.
                            resumed_carry = (
                                strict_pocket and state.hits >= carry_minimum and 1.34 < now - state.last <= carry_deadline
                                and state.last_item_hip_distance is not None
                                and state.last_item_hip_distance >= .23 and item_hip <= .17
                                and hip_distance <= .19 and distance <= .13
                                and score >= reacquire_score and min(visual, latest_visual) <= .55 and pts[wrist, 2] >= .70
                                and .50 * prior_area <= area <= 2. * prior_area
                            )
                        if state.bridge_frames and overlap < .12 and visual > .45 and not (pocket_reacquired or resumed_carry):
                            rejections["continuity"] += 1
                            continue
                        # 검출 영역이 바뀌면 이전 상품의 외관과 손목으로 이동시킨 상자가 모두 맞아야 한다.
                        if (switched_view and not (pocket_reacquired or resumed_carry) and
                                (now - state.last > .70 or overlap < .12 or latest_visual > .58)):
                            rejections["continuity"] += 1
                            continue
                    supported_carry = (
                        recover_compressed and state is not None and state.hits >= 2 and now - state.last <= .70
                        and (not source_views or "compact" in source_views)
                        and pts[wrist, 2] >= .70 and distance <= .14 and drift <= .10
                        and latest_visual <= (.33 if score < .33 else .40) and hip_center is not None
                        and hypot(cx - hip_center[0], cy - hip_center[1]) / scale >= .23
                    )
                    if score < .35 and not supported_carry:
                        # 신뢰도가 낮은 검출은 같은 손에서 최근에 확인한 상품의 궤적만 이어 준다.
                        # 새 추적을 시작하거나 검출 횟수 및 마지막 확실한 검출 시각을 갱신하지 않는다.
                        if (score >= .30 and state and now-state.last <= .70 and state.bridge_frames < 2
                                and distance <= .12 and drift <= .08 and visual <= .45):
                            weak_candidates.append((distance+drift+visual, key, index))
                        else:
                            rejections["score"] += 1
                        continue
                    # 한 프레임에서 다른 손목에 연결하면 정상적인 상품 궤적이 둘로 갈릴 수 있다.
                    # 외관이 일치하는지 확인하면서 확실한 기존 연결을 우선한다.
                    continuation = .07 if (state and state.hits >= 2 and now-state.last <= .70
                                            and (overlap >= .25 or visual <= .35)) else 0.
                    wrist_penalty = 0.
                    if self.continuous_carry:
                        wrist_penalty = .08 * (1. - float(pts[wrist, 2]))
                        if (state and now-state.last <= .70 and pts[wrist, 2] >= .55
                                and overlap >= .25 and visual <= .45):
                            continuation = .10
                    recovery_preference = .18 if pocket_reacquired or resumed_carry else 0.
                    cost = (distance + .7*drift + .16*visual - .10*score - .10*overlap
                            - continuation - recovery_preference + wrist_penalty)
                    candidates.append((cost, key, index, (cx,cy), offset, pocket_reacquired, resumed_carry))
        # 모든 손의 후보를 비용이 낮은 순서로 배정한다. 한 상품 상자는 한 번만 쓰고,
        # 상품을 건넨 손도 이번 슬롯에서는 다른 상자를 배정받지 않도록 표시한다.
        matches, used, transferred_hands = {}, set(), set()
        for _, key, index, center, offset, pocket_reacquired, resumed_carry in sorted(candidates):
            previous_key = transfers.get((key, index))
            if key in matches or key in transferred_hands or index in used:
                continue
            if previous_key is not None:
                if previous_key in matches or previous_key in transferred_hands:
                    continue
                state = self.tracks.pop(previous_key)
                state.transferred = True
                self.tracks[key] = state
                if previous_key != key:
                    transferred_hands.add(previous_key)
            used.add(index)
            matches[key] = index, center, offset, pocket_reacquired, resumed_carry
        weak_matches = {}
        for _, key, index in sorted(weak_candidates):
            if key not in matches and key not in transferred_hands and key not in weak_matches and index not in used:
                used.add(index)
                weak_matches[key] = detections[index][0]
        hand_states = []
        for key, (x, y, scale, hip_distance, hip_center, reliable_wrist, hands_met) in hands.items():
            state = self.tracks.get(key)
            hip_limit = .15 if strict_pocket else .24
            near_hip = (hip_distance is not None and hip_distance <= hip_limit
                        and (not strict_pocket or reliable_wrist))
            trace = {"track_id": key[0], "wrist": key[1], "near_hip": bool(near_hip),
                     "result": "unlinked"}
            if len(hand_states) < 32:
                hand_states.append(trace)
            if key in matches:
                index, center, offset, pocket_reacquired, resumed_carry = matches[key]
                box, _, appearance = detections[index]
                source_views = views[index] if views is not None else frozenset()
                # linked는 이 시점에 손과 상품이 짝지어진 상태다. 새 궤적은 관측 한 건으로
                # 출발하며, 상품이 더 이상 보이지 않을 때 아래에서 이동과 가림을 검사한다.
                trace.update(result="linked", views=sorted(source_views),
                             pocket_transfer=(key, index) in transfers)
                item_hip = hypot(center[0]-hip_center[0],center[1]-hip_center[1])/scale if hip_center is not None else None
                if state is None or (not (pocket_reacquired or resumed_carry)
                                     and now-state.last > (1.05 if state.transferred else
                                                          (.70 if not state.bridge_frames else 1.06))):
                    self.tracks[key] = Carry(center, offset, now, appearance, box, (x,y),
                                            hip_distance, hip_distance, slot, item_hip, item_hip,
                                            item_hip, int(item_hip is not None and item_hip <= .10),
                                            last_appearance=appearance, observed_box=box, observed_wrist=(x, y),
                                            observed_views=source_views, hands_met=hands_met)
                    trace["hits"] = 1
                    continue
                if state.bridge_frames:
                    self.reacquired_tracks += 1
                state.recheck = None
                state.offset, state.last = offset, now
                state.box, state.wrist = box, (x,y)
                state.box_slot = slot
                state.bridge_frames = 0
                state.pocket_reacquired |= pocket_reacquired
                if resumed_carry:
                    state.resumed_close_hits = 0
                if state.resumed_close_hits is not None:
                    state.resumed_close_hits = (state.resumed_close_hits + 1 if item_hip is not None and item_hip <= .17 else 0)
                # 장기 비교용 분포는 서서히 갱신하고, 잘린 영역이 달라질 때 비교할 직전 분포도 따로 둔다.
                state.appearance = .75 * state.appearance + .25 * appearance
                state.last_appearance = appearance
                state.observed_box, state.observed_wrist = box, (x, y)
                state.observed_views = source_views
                state.hits += 1
                state.hands_met = hands_met
                state.pocket_misses = 0
                if state.transferred:
                    state.pocket_hip = tuple(hip_center) if item_hip is not None and item_hip <= .11 else None
                trace["hits"] = state.hits
                # 처음 잡은 지점에서 가장 멀리 떨어진 거리를 저장한다. 손이 한자리에서
                # 조금씩 흔들린 거리가 누적되어 운반 조건을 채우는 일을 막는다.
                state.distance = max(state.distance, hypot(center[0]-state.origin[0], center[1]-state.origin[1])/scale)
                if hip_distance is not None:
                    state.maximum_hip_distance = max(state.maximum_hip_distance or 0.,hip_distance)
                state.last_hip_distance = hip_distance
                if item_hip is not None:
                    state.maximum_item_hip_distance = max(state.maximum_item_hip_distance or 0.,item_hip)
                    state.minimum_item_hip_distance = (item_hip if state.minimum_item_hip_distance is None
                                                      else min(state.minimum_item_hip_distance, item_hip))
                state.close_item_hits = (state.close_item_hits + 1 if item_hip is not None and item_hip <= .10
                                         else 0)
                state.last_item_hip_distance = item_hip
            elif key in weak_matches:
                trace["result"] = "weak_link"
                state.box, state.wrist = weak_matches[key], (x, y)
                state.box_slot = slot
                state.bridge_frames += 1
                state.pocket_misses = 0
                self.weak_bridged_frames += 1
            elif state:
                # 장시간 검출이 끊겨도 같은 손에서 멀리 이동한 상품의 마지막 실측은 남아 있다.
                # 일반 재연결을 통과하지 못한 경우에만 짧은 연속 관측으로 별도 검증한다.
                if (recover_compressed and frame is not None and not state.transferred
                        and near_hip and state.hits >= carry_minimum and state.distance >= .08
                        and now - state.last > 1.34):
                    if _recheck_at_pocket(state, detections, used, slot, (x, y), hip_center, scale, frame):
                        self.active[key[0]] = self.conventional_active[key[0]] = now + 2.
                        self.tracks.pop(key)
                        trace.update(result="confirmed", pocket_recheck=True)
                        continue
                    if state.recheck is not None:
                        trace.update(result="pocket_recheck", observations=state.recheck.observations,
                                     disappearance_observations=state.recheck.missing)
                        continue
                else:
                    state.recheck = None
                if state.transferred:
                    # 확인한 상품이 주머니 근처에서 사라진 뒤 실제 관측을 두 번 요구한다.
                    if near_hip and state.pocket_hip is not None and .30 <= now - state.last <= 1.34:
                        # 손이 내려가도 검증 영역은 상품이 마지막으로 보였던 주머니를 따라간다.
                        dx, dy = hip_center[0] - state.pocket_hip[0], hip_center[1] - state.pocket_hip[1]
                        left, top, right, bottom = state.observed_box
                        expected = (left + dx, top + dy, right + dx, bottom + dy)
                        current = None
                        if (frame is not None and 0 <= expected[0] < expected[2] <= frame.shape[1]
                                and 0 <= expected[1] < expected[3] <= frame.shape[0]):
                            current = article_appearance(frame, expected)
                        if current is not None and cv2.compareHist(
                                state.last_appearance, current, cv2.HISTCMP_BHATTACHARYYA) >= .35:
                            state.pocket_misses += 1
                        else:
                            state.pocket_misses = 0
                    else:
                        state.pocket_misses = 0
                    if state.pocket_misses >= 2 and now - state.last >= .55:
                        trace["result"] = "confirmed"
                        self.active[key[0]] = self.conventional_active[key[0]] = now + 2.
                        self.tracks.pop(key)
                    else:
                        trace.update(result="pocket_verification", disappearance_observations=state.pocket_misses)
                    continue
                short_gap = state.bridge_frames < 2 and now-state.last <= .70
                verify_visibility = state.bridge_frames >= 2
                if (previous_gray is not None and gray is not None and state.box_slot == slot-1
                        and (short_gap or verify_visibility)):
                    shifted = follow_box(previous_gray,gray,state.box,(x-state.wrist[0],y-state.wrist[1]),scale)
                    if shifted is not None and verify_visibility:
                        # 상품이 사라진 뒤에도 손목의 이동만으로 추정 위치가 손을 따라갈 수 있다.
                        # 짧은 연결 허용 시간을 넘으면 실제 검출에서 상품의 외관을 확인한다.
                        appearance = article_appearance(frame, shifted)
                        if (appearance is None or
                                cv2.compareHist(state.appearance, appearance, cv2.HISTCMP_BHATTACHARYYA) > .35):
                            shifted = None
                    if shifted is not None:
                        trace["result"] = "optical_flow_bridge"
                        state.box, state.wrist = shifted,(x,y)
                        state.box_slot = slot
                        state.bridge_frames += 1
                        self.bridged_frames += 1
                        continue
                # 여기까지 왔다면 이번 슬롯에 궤적을 이어 줄 검출이나 광학 흐름이 없다.
                # 손목과 상품의 골반 접근을 따로 계산해 어느 쪽에 이동 근거가 남았는지 확인한다.
                wrist_approached = (state.last_hip_distance is not None and state.last_hip_distance <= .28
                                    and state.maximum_hip_distance - state.last_hip_distance >= .12)
                item_approached = (state.hits >= 4 and state.last_item_hip_distance is not None
                                   and state.last_item_hip_distance <= .15
                                   and state.maximum_item_hip_distance-state.last_item_hip_distance >= .10)
                # 상품의 절대 이동 거리가 작거나 골반 쪽 손목 좌표가 흔들려도
                # 인물에 대한 상대 위치의 변화로 짧은 이동을 확인할 수 있다.
                minimum_close_hits = 3 if self.strict_concealment else 2
                short_item_carry = (state.hits >= 4 and state.close_item_hits >= minimum_close_hits
                                    and state.distance >= .12
                                    and state.maximum_item_hip_distance is not None
                                    and state.minimum_item_hip_distance is not None
                                    and state.maximum_item_hip_distance-state.minimum_item_hip_distance >= .10)
                conventional_carry = (state.hits >= 3 and state.distance >= .20
                                      and (wrist_approached or item_approached))
                conventional_concealment = now-state.last >= .55 and (conventional_carry or short_item_carry)
                if self.strict_concealment:
                    conventional_concealment &= (state.last_item_hip_distance is not None
                                                 and state.last_item_hip_distance <= .12)
                confirmed_conventional = (
                    self.include_conventional and conventional_concealment
                    and hip_distance is not None and hip_distance <= .24
                )
                if self.pocket_recovery:
                    # 주머니 근처에서 상품의 일부가 같은 손에 다시 작게 보였다.
                    # 손목이 주변에 있는 동안 이 상품이 다시 사라지는지 확인한다.
                    concealment = (
                        state.pocket_reacquired and state.hits > recovery_hits and state.distance >= .20
                        and state.last_item_hip_distance is not None
                        and state.last_item_hip_distance <= .15
                        and state.maximum_item_hip_distance-state.last_item_hip_distance >= .16
                        and slot-state.box_slot >= 1
                    )
                    if self.continuous_carry:
                        concealment |= (
                            state.hits >= 5 and state.distance >= .14 and now-state.last >= .55
                            and state.last_item_hip_distance is not None
                            and state.last_item_hip_distance <= .12
                            and state.maximum_item_hip_distance-state.last_item_hip_distance >= .12
                        )
                    if state.resumed_close_hits is not None:
                        concealment = (
                            state.resumed_close_hits >= 3 and now - state.last >= .55
                            and state.last_item_hip_distance is not None and state.last_item_hip_distance <= .14
                        )
                else:
                    concealment = conventional_concealment
                # 일반 운반 경로는 위에서 손목 거리를 이미 검사했다. 재검출 경로에는 현재
                # 손목의 near_hip 조건도 필요하므로 로그의 carry_conditions만으로는 확정할 수 없다.
                confirmed = confirmed_conventional or (near_hip and concealment)
                if confirmed_conventional:
                    self.conventional_active[key[0]] = now + 2.0
                if confirmed:
                    self.active[key[0]] = now + 2.0
                    self.tracks.pop(key)
                trace.update(result="confirmed" if confirmed else "concealment_rejected",
                             carry_conditions=bool(concealment or confirmed_conventional), hits=state.hits,
                             travel=round(state.distance, 3), gap_seconds=round(now-state.last, 3),
                             pocket_reacquired=bool(state.pocket_reacquired),
                             last_item_hip_distance=(None if state.last_item_hip_distance is None
                                                     else round(state.last_item_hip_distance, 3)))
        self.trace = {"slot": slot, "detections": len(detections), "visible_hands": len(hands),
                      "top_scores": sorted((round(float(score), 3) for _, score, _ in detections), reverse=True)[:8],
                      "strong_candidates": len(candidates), "linked": len(matches), "weak_links": len(weak_matches),
                      "rejections": rejections, "expired_hands": expired, "hands": hand_states}
        return dict(self.active)


class ArticleDetector:
    def __init__(self, path):
        from ultralytics import YOLO
        from core.detector import fp16_predict_options
        import torch
        self.model = YOLO(str(path))
        self.device = 0 if torch.cuda.is_available() else 'cpu'
        self.size = int(self.model.overrides.get('imgsz',160))
        self.fast_precision = fp16_predict_options()
        self._warmup_lock = Lock()

    def detect(self, frame, tracks, *, compact=False):
        return self.detect_batch([frame], [tracks], compact=compact)[0]

    def detect_batch(self, frames, tracks_per_frame, *, compact=False):
        views = ((compact, .60 if compact else 1.),)
        return self._detect_views(frames, tracks_per_frame, views)[compact]

    def warmup_live(self):
        if self.device == "mps":
            # Metal은 같은 해상도라도 묶음 크기가 달라지면 첫 실행이 길어진다.
            # 한 사람의 손목 한쪽·양쪽에서 쓰는 세 배율과 재검출 영역만 예열한다.
            # 여러 명이 동시에 보이는 경우까지 큰 임시 버퍼를 미리 할당하지 않는다.
            with self._warmup_lock:
                if self.model.predictor is None:
                    crop = np.zeros((self.size, self.size, 3), dtype=np.uint8)
                    for count in (1, 2, 3, 6):
                        self._predict([crop] * count, fast=True)
        elif self.device == 0:
            crop = np.zeros((self.size, self.size, 3), dtype=np.uint8)
            self._predict([crop] * 6, fast=True)

    # 손목 주변을 여러 배율로 보고, 기본 검출과 근접 검출을 구분해 후속 추적에 넘긴다.
    def detect_with_compact_views(self, frame, tracks, *, near_transfer=False):
        views = ((False, 1.), (True, .60), (True, .55))
        result = self._detect_views([frame], [tracks], views, fast=True, near_transfer=near_transfer)
        return result[False][0], result[True][0]

    def recover_near_wrist(self, frame, estimates, detections):
        """손목으로 추정한 상자 근처에서 실제로 재검출된 같은 외관의 상품만 반환한다."""
        from core.detector import detection_rows

        height, width = frame.shape[:2]
        regions = []
        crops = []
        for predicted, reference in estimates:
            if any(score >= .35 and intersection_over_union(predicted, box) >= .25
                   and cv2.compareHist(reference, appearance, cv2.HISTCMP_BHATTACHARYYA) <= .45
                   for box, score, appearance in detections):
                continue
            x1, y1, x2, y2 = predicted
            radius = max(24, 1.6 * max(x2 - x1, y2 - y1))
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            left, top = max(0, int(cx - radius)), max(0, int(cy - radius))
            right, bottom = min(width, int(cx + radius)), min(height, int(cy + radius))
            regions.append((predicted, reference, left, top, right, bottom))
            crops.append(cv2.resize(frame[top:bottom, left:right], (self.size, self.size)))
        if not crops:
            return []
        recovered = []
        for (predicted, reference, left, top, right, bottom), result in zip(
                regions, detection_rows(self._predict(crops, fast=True))):
            sx, sy = (right - left) / self.size, (bottom - top) / self.size
            for x1, y1, x2, y2, score, _ in result:
                box = (left + sx * x1, top + sy * y1, left + sx * x2, top + sy * y2)
                if (score < .35 or intersection_over_union(predicted, box) < .25
                        or any(intersection_over_union(box, existing) > .45
                               for existing, _, _ in detections)
                        or any(intersection_over_union(box, existing) > .45
                               for existing, _, _ in recovered)):
                    continue
                appearance = article_appearance(frame, box)
                if (appearance is not None
                        and cv2.compareHist(reference, appearance, cv2.HISTCMP_BHATTACHARYYA) <= .45):
                    recovered.append((box, score, appearance))
        return recovered

    def _detect_views(self, frames, tracks_per_frame, views, *, fast=False, near_transfer=False):
        from core.detector import detection_rows

        rois = {}
        view_order = {}
        detail_views = {}
        # 프레임과 경계가 완전히 같은 영역은 한 번만 추론한다. 각 보기의 결과는 따로 유지한다.
        for i, (frame, tracks) in enumerate(zip(frames, tracks_per_frame)):
            h, w = frame.shape[:2]
            for track in tracks:
                pts = track.get('keypoints')
                if pts is None or not track.get('observed', True):
                    continue
                scale = max(1, track['bbox'][3]-track['bbox'][1])
                for wrist, elbow in ((9, 7), (10, 8)):
                    if pts[wrist, 2] < .3:
                        continue
                    # 팔을 뻗은 손끝에 작은 밝은 영역이 있을 때만 두 번째 근접 영역을
                    # 손끝으로 옮긴다. 모델 입력 개수와 일반·첫 번째 근접 영역은 유지한다.
                    focus = None
                    if near_transfer:
                        hand, joint, hip = pts[wrist], pts[elbow], pts[wrist + 2]
                        if (min(hand[2], joint[2], hip[2]) >= .85
                                and hypot(*(hand[:2] - hip[:2])) >= .30 * scale):
                            point = hand[:2] + .35 * (hand[:2] - joint[:2])
                            if any(bright_regions(frame, point, scale)):
                                focus = point
                    for compact, radius_factor in views:
                        detail = focus is not None and compact and radius_factor == .55
                        if detail:
                            box = wrist_roi(focus, None, scale * .30, w, h)
                        else:
                            elbow_point = pts[elbow] if not compact and pts[elbow, 2] >= .3 else None
                            box = wrist_roi(pts[wrist], elbow_point, scale * radius_factor, w, h)
                        left, top, right, bottom = box
                        if right-left < 16 or bottom-top < 16:
                            continue
                        roi = (i, box)
                        if detail and roi not in rois:
                            detail_views[roi] = (focus, scale)
                        elif not detail:
                            detail_views.pop(roi, None)
                        rois.setdefault(roi, len(rois))
                        view_order.setdefault((compact, roi), None)
        all_boxes = {compact: [[] for _ in frames] for compact, _ in views}
        if not rois:
            return all_boxes
        crops = [cv2.resize(frames[i][top:bottom, left:right], (self.size, self.size))
                 for i, (left, top, right, bottom) in rois]
        predictions = detection_rows(self._predict(crops, fast=fast))
        for compact, roi in view_order:
            i, (left, top, right, bottom) = roi
            # 정사각형 입력을 원본 좌표로 되돌린다. 가장자리에서 잘린 영역은 가로와 세로의
            # 배율이 다를 수 있으므로 두 축을 따로 복원한 뒤 원점을 더한다.
            sx, sy = (right-left)/self.size, (bottom-top)/self.size
            for x1, y1, x2, y2, score, _ in predictions[rois[roi]]:
                box = (left+sx*x1, top+sy*y1, left+sx*x2, top+sy*y2)
                if roi in detail_views:
                    # 확대 영역 가장자리의 진열대나 화면이 새 상품 추적으로 이어지지 않게 한다.
                    point, scale = detail_views[roi]
                    if (score < .42 or max(box[2]-box[0], box[3]-box[1]) > .10 * scale
                            or hypot((box[0]+box[2])/2-point[0], (box[1]+box[3])/2-point[1]) > .08 * scale):
                        continue
                all_boxes[compact][i].append((box, score))
        # 양손의 검색 영역이 겹치면 같은 상품이 여러 번 검출된다. 일반·근접 보기별로
        # 중복을 먼저 제거해 이후 병합할 때 어느 보기에서 검출했는지 남긴다.
        for groups in all_boxes.values():
            for i, (frame, boxes) in enumerate(zip(frames, groups)):
                kept = []
                for box, score in sorted(boxes, key=lambda item: item[1], reverse=True):
                    if any(intersection_over_union(box, other) > .45 for other, _, _ in kept):
                        continue
                    appearance = article_appearance(frame, box)
                    if appearance is not None:
                        kept.append((box, score, appearance))
                groups[i] = kept
        return all_boxes

    def _predict(self, crops, *, fast):
        from core.detector import predict_metal_detection, predict_yolo

        if fast and self.device == "mps":
            return predict_metal_detection(self.model, crops, conf=.25, imgsz=self.size)

        precision = self.fast_precision if fast and self.device == 0 else {}
        return predict_yolo(self.model, crops, imgsz=self.size, conf=.25, device=self.device,
                            verbose=False, **precision)


def intersection_over_union(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection/union if union else 0.


def merge_article_views(regular, compact):
    """원본 좌표의 상자와 외관이 일치하는 중복 상품은 한 번만 연결한다."""
    detections = []
    views = []
    observations = [(item, view) for view, items in (("regular", regular), ("compact", compact))
                    for item in items]
    # 신뢰도가 높은 검출을 대표로 두고, 같은 상품이 확인된 검출 범위는 별도 집합으로 남긴다.
    for item, view in sorted(observations, key=lambda row: row[0][1], reverse=True):
        box, _, appearance = item
        for i, (other, _, reference) in enumerate(detections):
            if (view not in views[i] and intersection_over_union(box, other) >= .45
                    and cv2.compareHist(appearance, reference, cv2.HISTCMP_BHATTACHARYYA) <= .50):
                views[i].add(view)
                break
        else:
            detections.append(item)
            views.append({view})
    return detections, [frozenset(source) for source in views]


def hand_near_face(track):
    points = track.get('keypoints')
    if points is None or points[0,2] < .4:
        return False
    scale = max(1,track['bbox'][3]-track['bbox'][1])
    return any(points[wrist,2] >= .4 and np.linalg.norm(points[wrist,:2]-points[0,:2]) <= .18*scale
               for wrist in (9,10))


class RepeatedPocketMotion:
    """도난 판정이 이어질 때 새로 뻗은 손이 상품을 몸 쪽으로 가져오는 동작을 찾는다."""

    def __init__(self):
        self.reaches = {}
        self.slot = None

    def reset(self):
        self.reaches.clear()
        self.slot = None

    def update(self, tracks, items, eligible, now):
        slot = int(now * 3 + 1e-6)
        if self.slot == slot:
            return set()
        self.slot = slot
        self.reaches = {key: reach for key, reach in self.reaches.items()
                        if key[0] in eligible and slot - reach[0] <= 4}
        repeated = set()
        for track in tracks:
            tid = track["track_id"]
            points = track.get("keypoints")
            if tid not in eligible or points is None or min(points[11, 2], points[12, 2]) < .55:
                continue
            scale = max(1, track["bbox"][3] - track["bbox"][1])
            hip = (points[11, :2] + points[12, :2]) / 2
            for wrist in (9, 10):
                hand = points[wrist]
                if hand[2] < .70:
                    continue
                key = (tid, wrist)
                previous_slot, observations = self.reaches.get(key, (slot - 5, 0))
                x, y = (hand[:2] - hip) / scale
                if abs(x) >= .29 and abs(y) <= .16:
                    self.reaches[key] = (slot, observations + 1 if slot - previous_slot <= 2 else 1)
                # 바깥쪽으로 뻗은 손이 연속으로 관측된 뒤, 몸 쪽으로 돌아온 손 근처에서 상품이 보이면 새 동작으로 기록한다.
                elif observations >= 2 and hypot(x, y) <= .16 and any(
                    score >= .35 and hypot((box[0] + box[2]) / 2 - hand[0],
                                           (box[1] + box[3]) / 2 - hand[1]) <= .12 * scale
                    for box, score, _ in items
                ):
                    repeated.add(tid)
                    self.reaches.pop(key)
        return repeated


class SmokingMotionEvidence:
    """같은 사람을 서로 다른 실시간 프레임에서 관측해 손과 얼굴의 접촉 동작을 확인한다."""

    def __init__(self):
        self.slot = None
        self.last_near = {}
        self.confirmed_at = {}

    def reset(self):
        self.slot = None
        self.last_near.clear()
        self.confirmed_at.clear()

    def update(self, tracks, now):
        slot = int(now * 3 + 1e-6)
        if self.slot is not None and slot < self.slot:
            self.reset()
        if slot != self.slot:
            current = {track["track_id"] for track in tracks if hand_near_face(track)}
            self.confirmed_at = {tid: stamp for tid, stamp in self.confirmed_at.items() if now-stamp <= 3.}
            for tid in current:
                if now-self.last_near.get(tid, -float("inf")) <= .70:
                    self.confirmed_at[tid] = now
            self.last_near = dict.fromkeys(current, now)
            self.slot = slot
        return self.confirmed_at.keys()


def applicable_article_evidence(predictions, candidates, tracks, *, bag_suspects=(),
                                supported_smoking=None, conventional_active=()):
    """상품 은닉 후보를 반영할 때 흡연 이외의 이상행동 예측은 유지한다."""
    applicable = set()
    for track in tracks:
        tid = track['track_id']
        if tid not in candidates:
            continue
        label, score = predictions.get(tid, (0, 0))
        # 0은 정상, 4는 흡연, 6은 도난이다. 이미 도난 모델이 반응한 사람은
        # 가방 근거가 함께 있을 때만 규칙 후보로 남겨 판정 출처가 중복되지 않게 한다.
        if label not in (0, 4) and (label != 6 or tid not in bag_suspects):
            continue
        # 은닉 경보는 잠시 유지된다. 이때 새롭게 관측된 손과 얼굴의 근접 동작은
        # 은닉 경보와 동시에 나타날 수 있으며 흡연 추론의 근거가 된다.
        if label == 4:
            if hand_near_face(track):
                continue
            # RTSP에서는 이전 흡연 점수가 남더라도 최근 흡연 동작이 없고 상품 이동과
            # 가림이 별도로 확인된 경우에만 확정 경보를 살린다. 파일 분석은 기존대로 둔다.
            if supported_smoking is not None and score >= .75 and (
                tid in supported_smoking or (tid not in conventional_active and tid not in bag_suspects)
            ):
                continue
        applicable.add(tid)
    return applicable


class ArticleSmokingGate:
    """은닉 근거가 만료된 뒤에도 이미 보류한 흡연 결과를 다시 사용하지 않는다."""
    def __init__(self):
        self.blocked = {}

    def update(self, predictions, article_suspects, tracks, origins, threshold):
        self.blocked = {tid: revision for tid, revision in self.blocked.items() if tid in origins}
        deferred = set()
        for track in tracks:
            tid = track['track_id']
            prediction = predictions.get(tid)
            origin = origins.get(tid)
            if prediction is None or origin is None:
                continue
            label, _ = prediction
            revision, raw_label, raw_score = origin
            if label != 4:
                self.blocked.pop(tid, None)
            elif tid in article_suspects:
                self.blocked[tid] = revision
            elif tid in self.blocked:
                # 지수 이동 평균에 이전 흡연 점수가 한동안 남을 수 있다.
                # 새 추론 창과 현재 손·얼굴 근접 근거가 모두 있을 때만 흡연 판정을 복원한다.
                if (revision > self.blocked[tid] and raw_label == 4 and raw_score >= threshold
                        and hand_near_face(track)):
                    self.blocked.pop(tid)
                else:
                    deferred.add(tid)
        return deferred
