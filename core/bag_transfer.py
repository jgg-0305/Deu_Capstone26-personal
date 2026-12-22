"""손에 있던 상품이 가방 쪽으로 이동하다 가려지는 상황을 판정한다. 사람·가방·상품의 위치와 시간상 움직임을 연결하며, 손목 관측이 잠시
끊겨도 일관된 상품 궤적을 확인한다.
"""

from dataclasses import dataclass
from math import hypot
from threading import Lock

import cv2
import numpy as np

from core.article_tracking import article_appearance, bright_regions, intersection_over_union


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def distance(first, second):
    return hypot(first[0] - second[0], first[1] - second[1])


class BagDetector:
    def __init__(self, path):
        import torch
        from ultralytics import YOLO

        self.model = YOLO(str(path))
        self._warmup_lock = Lock()
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.classes = [index for index, name in self.model.names.items()
                        if name in {"backpack", "handbag", "suitcase"}]

    def warmup_live(self):
        if self.device == "mps":
            from core.detector import predict_yolo

            # 첫 가방 후보가 생긴 순간에 모델 전송과 Metal 컴파일로 모든 카메라가 기다리는 것을 피한다.
            # 네 채널이 동시에 시작해도 공유 모델당 첫 요청 하나만 실행한다.
            with self._warmup_lock:
                if self.model.predictor is None:
                    crop = np.zeros((480, 480, 3), dtype=np.uint8)
                    predict_yolo(self.model, [crop], classes=self.classes, conf=.18, imgsz=480,
                                 rect=False, device=self.device, verbose=False)
        elif self.device == 0:
            crop = np.zeros((480, 480, 3), dtype=np.uint8)
            self.model.predict([crop, crop], classes=self.classes, conf=.18, imgsz=480,
                               device=self.device, verbose=False)

    def detect(self, frame, people, *, close_views=(), wrist_views=None):
        from core.detector import detection_rows, predict_metal_detection, predict_yolo

        height, width = frame.shape[:2]
        views = []
        for person in people:
            x1, y1, x2, y2 = person["bbox"]
            scale = max(1., y2 - y1)
            for top, bottom, side in ((-.18, 1.18, .35), (.21, .90, .30)):
                left = max(0, int(x1 - side * scale))
                right = min(width, int(x2 + side * scale))
                start = max(0, int(y1 + top * scale))
                end = min(height, int(y1 + bottom * scale))
                if right - left >= 16 and end - start >= 16:
                    views.append((person["track_id"], left, start, frame[start:end, left:right]))
            points = person.get("keypoints")
            # 상품을 넣을 때 반대편 팔은 몸 뒤에 가려지기 쉽다. 이동을 확인한 상품이
            # 사라진 경우에만 해당 손의 진행 방향으로 가방 입구를 가까이서 검사한다.
            if wrist_views and person["track_id"] in wrist_views and points is not None:
                wrist = wrist_views[person["track_id"]]
                hand, elbow = points[wrist], points[wrist - 2]
                if min(hand[2], elbow[2]) >= .75:
                    cx, cy = map(int, hand[:2] + .40 * (hand[:2] - elbow[:2]))
                    radius = int(.18 * scale)
                    left, right = max(0, cx - radius), min(width, cx + radius)
                    start, end = max(0, cy - radius), min(height, cy + radius)
                    if right - left >= 16 and end - start >= 16:
                        # 상체 중심의 두 번째 영역 대신 손 주변을 사용해 가방 추론량을 유지한다.
                        if views and views[-1][0] == person["track_id"]:
                            views.pop()
                        views.append((person["track_id"], left, start, frame[start:end, left:right]))
            if person["track_id"] in close_views and points is not None and min(points[9, 2], points[10, 2]) >= .60:
                cx, cy = (points[9, :2] + points[10, :2]) / 2
                left, right = max(0, int(cx - .35 * scale)), min(width, int(cx + .35 * scale))
                start, end = max(0, int(cy - .12 * scale)), min(height, int(cy + .47 * scale))
                if right - left >= 16 and end - start >= 16:
                    views.append((person["track_id"], left, start, frame[start:end, left:right]))
        candidates = {}
        if not views:
            return candidates
        crops = [view[3] for view in views]
        if self.device == "mps":
            # 일반 예측 경로로 돌아가도 마지막 입력이 원본 FHD 전체를 붙들지 않게 한다.
            crops = [crop.copy() for crop in crops]
            results = predict_metal_detection(self.model, crops, classes=self.classes, conf=.18, imgsz=480)
        else:
            results = predict_yolo(self.model, crops, classes=self.classes, conf=.18, imgsz=480,
                                   device=self.device, verbose=False)
        for (tid, left, top, _), result in zip(views, detection_rows(results)):
            for x1, y1, x2, y2, score, _ in result:
                box = (x1 + left, y1 + top, x2 + left, y2 + top)
                candidates.setdefault(tid, []).append((box, score))
        return candidates


# 가방 입구에서 사라진 첫 관측을 저장해 이후 프레임에서 같은 가방과 비교한다.
@dataclass
class RimDisappearance:
    bag: tuple
    appearance_change: float
    slot: int


@dataclass
class ArticleMotion:
    origin: tuple
    box: tuple
    appearance: object
    slot: int
    wrist: int
    wrist_position: tuple
    observations: int = 1
    entered_bag: tuple | None = None
    wrist_bridge: bool = False
    bag_approach: tuple | None = None
    rim_disappearance: RimDisappearance | None = None
    rim_coverage: RimDisappearance | None = None
    last_appearance: object = None
    projected_path: bool = False
    bag_seen_during_carry: bool = False


@dataclass
class ColoredArticle:
    wrist: int
    hue: int | None
    origin: tuple
    position: tuple
    hand: tuple
    slot: int
    observations: int = 1
    hidden: tuple[tuple, int] | None = None
    area: int = 0
    moving: bool = False


def colored_regions(frame, point, radius, hue=None):
    """손목 주변에서 소매보다 작은 고채도 영역의 위치를 얻는다."""
    x, y = map(int, point)
    left, top = max(0, x - radius), max(0, y - radius)
    right, bottom = min(frame.shape[1], x + radius), min(frame.shape[0], y + radius)
    if right <= left or bottom <= top:
        return
    crop = frame[top:bottom, left:right]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    colors = hsv[:, :, 0].astype(np.int16)
    saturated = (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 30)
    for tone in range(5, 180, 10) if hue is None else (hue,):
        delta = abs(colors - tone)
        mask = saturated & (np.minimum(delta, 180 - delta) <= 8)
        if np.count_nonzero(mask) < 35:
            continue
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for (_, _, width, height, area), (cx, cy) in zip(stats[1:], centers[1:]):
            position = (cx + left, cy + top)
            if (35 <= area <= .40 * radius**2 and max(width, height) <= .9 * radius
                    and .33 <= width / height <= 3 and distance(position, point) <= .69 * radius):
                yield tone, position, area


class BagTransferTracker:
    def __init__(self, *, recover_compressed=False):
        self.recover_compressed = recover_compressed
        self.max_gap = 3 if recover_compressed else 2
        self.reset()

    def reset(self):
        self.items = {}
        self.colored = {}
        self.active = {}
        self.checked_until = {}
        self.slot = None
        self.trace = None

    # 상품이 손에 연결된 직후의 슬롯을 보호하고, 입구에서 사라짐을 확인 중이면 보호 범위를 늘린다.
    def waiting_for_bag_observation(self, now):
        slot = int(now * 3 + 1e-6)
        for item in self.items.values():
            gap = slot - item.slot
            if 1 <= gap <= (5 if item.rim_disappearance is not None else 2):
                return True
            # 상품 이동 중 가방을 확인했지만 입구에 닿기 전에 추적이 끊긴 경우다.
            # 두 슬롯 이상 재연결이 안 되면 기존 궤적이 만료되는 첫 프레임을 보호한다.
            # 새 궤적은 이 프레임의 실측으로 시작하며 이전 상품의 관측 수를 물려받지 않는다.
            if (self.recover_compressed and item.bag_seen_during_carry and item.entered_bag is None
                    and self.slot - item.slot >= 2 and gap == self.max_gap + 1):
                return True
        return any(1 <= slot - item.slot <= (2 if item.observations >= 2 else 1)
                   for item in self.colored.values())

    def initial_link_slots(self):
        # 일반 상품은 첫 실측 이후 두 번 더 관측해야 연속 이동을 검증할 수 있다.
        # 새 검출이 없는 동안에는 예약을 갱신하지 않는다. 손끝 투영과 색상
        # 추적에는 각 경로의 별도 확인 조건을 그대로 적용한다.
        return max((3 - item.observations for tid, item in self.items.items()
                    if item.slot == self.slot and item.observations < 3
                    and not item.projected_path and tid not in self.colored), default=0)

    def bag_recheck_slots(self):
        # 가방 안으로 들어간 상품은 마지막 실측 이후 max_gap - 1까지만
        # 가려짐을 검사할 수 있다. 검출 재시도만으로 예약을 연장하지 않는다.
        remaining = max((self.max_gap - 1 - (self.slot - item.slot)
                         for item in self.items.values() if item.entered_bag is not None), default=0)
        # 상품이 손을 따라 충분히 이동한 경우에만 가방 확인에 남은 슬롯을 예약한다.
        # 가방이 검출되지 않아도 마지막 상품 실측에서 세 슬롯이 지나면 끝낸다.
        colored = max((3 - (self.slot - item.slot) for item in self.colored.values()
                       if item.hue is None and item.moving), default=0)
        return max(0, remaining, colored)

    def _track_colored(self, tid, points, detections, slot, frame, scale):
        item = self.colored.get(tid)
        if item is not None:
            hand = points[item.wrist]
            previous = np.asarray(item.position)
            # 이전 색 영역의 중심을 같은 손의 이동량만큼 옮긴다. hue가 없으면 색상 대신
            # 밝은 영역의 면적을 비교해 작은 반사점의 위치를 다시 찾는다.
            expected = previous + hand[:2] - item.hand
            if hand[2] >= .85 and distance(expected, previous) <= .27 * scale:
                if item.hue is None:
                    regions = [(None, pos, area) for pos, area in bright_regions(frame, expected, scale)
                               if .30 * item.area <= area <= 2 * item.area]
                    if not regions and any(score >= .42 and distance(center(box), expected) <= .08 * scale
                                           for box, score, _ in detections):
                        # 반사광만 사라지고 검출기에 상품이 계속 보이면 가려짐이 아니다.
                        self.colored.pop(tid)
                        return None
                else:
                    regions = list(colored_regions(frame, expected, max(18, round(.12 * scale)), item.hue))
                if regions:
                    if item.hidden is not None:
                        self.colored.pop(tid)
                        return None
                    _, item.position, _ = min(regions, key=lambda region: distance(region[1], expected))
                    item.hand, item.slot = tuple(hand[:2]), slot
                    item.observations += 1
                    item.moving = item.observations >= 4 and distance(item.origin, item.position) >= .20 * scale
                    return None
                # 충분히 이동한 뒤 영역을 잃었을 때만 예상 위치를 반환한다. 호출부가 이 위치와
                # 가방 입구를 대조하므로 색이 사라진 프레임만으로 경보가 발생하지 않는다.
                minimum = 4 if item.hue is None else 3
                if item.observations >= minimum and distance(item.origin, item.position) >= .20 * scale:
                    return expected
            return None

        # 검출기가 손 근처에서 상품 후보를 낸 경우에만 국소 색 추적을 시작한다.
        seeds = []
        for wrist in (9, 10):
            hand, elbow = points[wrist], points[wrist - 2]
            if min(hand[2], elbow[2]) < .85:
                continue
            # 밝은 점 자체는 상품 근거가 아니다. 뻗은 손에서 모델이 검출한 작은
            # 상품 상자 안에 있는 부분만 선택하고 이후에는 손과 함께 이동해야 한다.
            hip = points[wrist + 2]
            if hip[2] >= .85 and distance(hand, hip) >= .30 * scale:
                for box, score, _ in detections:
                    if (score < .42 or distance(center(box), hand) > .12 * scale
                            or max(box[2] - box[0], box[3] - box[1]) > .10 * scale):
                        continue
                    for pos, area in bright_regions(frame, center(box), scale):
                        if box[0] <= pos[0] <= box[2] and box[1] <= pos[1] <= box[3]:
                            self.colored[tid] = ColoredArticle(
                                wrist, None, pos, pos, tuple(hand[:2]), slot, area=area)
                            return None
            boxes = [box for box, score, _ in detections if .28 <= score < .42
                     and distance(center(box), hand) <= .19 * scale
                     and max(box[2] - box[0], box[3] - box[1]) <= .16 * scale]
            if boxes:
                point = hand[:2] + .43 * (hand[:2] - elbow[:2])
                for hue, position, area in colored_regions(frame, point, max(22, round(.14 * scale))):
                    if any(distance(position, center(box)) <= .10 * scale for box in boxes):
                        seeds.append((area, wrist, hue, position))
        if seeds:
            _, wrist, hue, position = max(seeds)
            self.colored[tid] = ColoredArticle(wrist, hue, position, position, tuple(points[wrist, :2]), slot)
        return None

    def update(self, people, detections, now, frame, detector):
        # 한 슬롯에 여러 프레임이 들어와도 가림을 한 번만 센다. 반복 재생으로 시간이
        # 뒤로 가면 이전 회차의 상품과 가방이 새 회차의 동작에 연결되지 않게 비운다.
        slot = int(now * 3 + 1e-6)
        if self.slot is not None and slot < self.slot:
            self.reset()
        if slot == self.slot:
            return set(self.active)
        self.slot = slot
        self.active = {tid: end for tid, end in self.active.items() if now <= end}
        self.checked_until = {tid: end for tid, end in self.checked_until.items() if now <= end}
        observed = {person["track_id"]: person for person in people if person.get("observed", True)}
        # 관절이 한 번 비어도 다른 사람에게 상품을 넘기지 않는다.
        # 확인한 같은 ID가 짧은 시간 안에 다시 보이면 이전 관측과 비교한다.
        self.items = {tid: item for tid, item in self.items.items()
                      if (tid in observed or (self.recover_compressed and item.observations >= 2))
                      and slot - item.slot <= (5 if item.rim_disappearance is not None else self.max_gap)}
        moving = {}
        colored_missing = {}
        matches = {}
        seeded = []
        checked = []
        self.colored = {tid: item for tid, item in self.colored.items()
                        if slot - item.slot <= 3 and tid not in self.checked_until}
        for tid, person in observed.items():
            points = person.get("keypoints")
            if points is None or tid in self.checked_until:
                continue
            scale = max(1., person["bbox"][3] - person["bbox"][1])
            if self.recover_compressed and frame is not None:
                projected = self._track_colored(tid, points, detections, slot, frame, scale)
                if projected is not None:
                    colored_missing[tid] = (person, scale, projected)
            item = self.items.get(tid)
            best = None
            if item is not None:
                last = center(item.box)
                gap = slot - item.slot
                wrist = points[item.wrist]
                # 직전 상품 중심에 같은 손목의 이동량을 더해 다음 검색 위치를 잡는다.
                # 이 예상점 자체는 새 상품 검출 횟수에 포함하지 않는다.
                expected = (last[0] + wrist[0] - item.wrist_position[0],
                            last[1] + wrist[1] - item.wrist_position[1])
                for box, score, appearance in detections:
                    pos = center(box)
                    step = distance(pos, last) / scale
                    # 외관이 일치하면 신뢰도가 낮은 상품 검출로도 기존 궤적을 이어갈 수 있다.
                    # 처음 연결한 손목이 가려져도 이어 온 상품의 이동 경로를 유지한다.
                    weak_match = (self.recover_compressed and score >= .25 and gap <= 2
                                  and wrist[2] >= .70 and distance(pos, wrist) <= .18 * scale)
                    maximum_step = .23 if weak_match else .17
                    if ((score < .28 and not weak_match) or step > maximum_step * gap
                            or (wrist[2] >= .55 and distance(pos, wrist) > .20 * scale)):
                        continue
                    visual = cv2.compareHist(item.appearance, appearance, cv2.HISTCMP_BHATTACHARYYA)
                    recent = visual if item.last_appearance is None else cv2.compareHist(
                        item.last_appearance, appearance, cv2.HISTCMP_BHATTACHARYYA)
                    # 상품을 돌리면 최초 상자에 있던 배경색이 달라진다.
                    # 가까운 직전 외관과 같은 손의 실제 이동이 모두 일치해야 연결한다.
                    recent_match = (self.recover_compressed and item.observations >= 2 and gap <= 2
                                    and wrist[2] >= .75 and visual <= .59 and recent <= .44
                                    and distance(pos, expected) <= .08 * scale)
                    # 약한 검출의 외관이 경계에 있으면 손목이 예측한 위치까지 함께 확인한다.
                    weak_continuation = (weak_match and recent <= .48
                                         and distance(pos, expected) <= .12 * scale)
                    if (visual > .52 and not recent_match) or (score < .28 and recent > .44 and not weak_continuation):
                        continue
                    wrist_bridge = False
                    # 오래 끊길수록 이동 거리 허용 범위가 넓어진다. 이때는 손목으로 예측한 위치와
                    # 상자 면적까지 맞아야 주변의 다른 상품으로 갈아타는 것을 막을 수 있다.
                    if gap > 2:
                        old_area = (item.box[2] - item.box[0]) * (item.box[3] - item.box[1])
                        area = (box[2] - box[0]) * (box[3] - box[1])
                        wrist_bridge = (wrist[2] >= .70 and visual <= .42
                                        and distance(expected, pos) <= .10 * scale
                                        and .50 * old_area <= area <= 1.80 * old_area)
                        if not wrist_bridge:
                            continue
                    projected_match = score < .28 or step > .17 * gap or visual > .52
                    cost = step + .30 * visual - .20 * score
                    if best is None or cost < best[0]:
                        best = (cost, box, wrist_bridge, appearance, projected_match)
                if best is not None:
                    item.box, item.slot = best[1], slot
                    # 같은 상품을 다시 찾았으므로 앞서 기록한 가림과 다음 미검출을 합쳐서 세지 않는다.
                    item.rim_disappearance = None
                    item.rim_coverage = None
                    item.last_appearance = best[3]
                    # 한 번이라도 완화된 조건으로 연결한 이력을 보존한다. 이후 검출이 뚜렷해져도
                    # 이 경로만으로 가방 진입 위치를 등록하지 않도록 아래에서 다시 검사한다.
                    item.projected_path |= best[4]
                    item.observations += 1
                    item.wrist_bridge |= best[2]
                    if points[item.wrist, 2] >= .55:
                        item.wrist_position = tuple(points[item.wrist, :2])
                    matches[tid] = item
                minimum_motion = .08 if self.recover_compressed else .12
                if item.observations >= 2 and distance(center(item.box), item.origin) >= minimum_motion * scale:
                    moving[tid] = (person, scale)
                    continue
                if (best is not None or slot == item.slot
                        or (self.recover_compressed and item.observations >= 2 and gap < self.max_gap)):
                    continue
            seeds = []
            seed_radius = .13 if self.recover_compressed else .10
            for box, score, appearance in detections:
                pos = center(box)
                for wrist in (9, 10):
                    hand, elbow = points[wrist], points[wrist - 2]
                    projected = hand[:2] + .40 * (hand[:2] - elbow[:2])
                    regular = hand[2] >= .55 and score >= .42 and distance(pos, hand) <= seed_radius * scale
                    projected_match = (self.recover_compressed and score >= .32 and min(hand[2], elbow[2]) >= .75
                                       and distance(pos, hand) <= .18 * scale
                                       and distance(pos, projected) <= .13 * scale)
                    if regular or projected_match:
                        seeds.append((regular, score, box, appearance, wrist))
            if seeds:
                regular, _, box, appearance, wrist = max(
                    seeds, key=lambda c: (c[0], c[1], -distance(center(c[2]), points[c[4]])))
                self.items[tid] = ArticleMotion(center(box), box, appearance, slot, wrist,
                                                tuple(points[wrist, :2]), projected_path=not regular)
                seeded.append(tid)

        # 상품 이동 근거가 있는 사람만 가방 모델로 검사한다. 손의 연장선에서 연결한 경우 손 주변도 추가로 본다.
        close_views = {tid for tid in moving if self.items[tid].projected_path}
        bag_people = {tid: person for tid, (person, _) in moving.items()}
        bag_people.update((tid, person) for tid, (person, _, _) in colored_missing.items())
        wrist_views = {tid: self.colored[tid].wrist for tid in colored_missing if self.colored[tid].hue is None}
        bags = detector.detect(frame, list(bag_people.values()), close_views=close_views,
                               wrist_views=wrist_views) if bag_people else {}
        for tid, (person, scale) in moving.items():
            item = self.items[tid]
            previous_approach = item.bag_approach
            for bag, score in sorted(bags.get(tid, ()), key=lambda candidate: -candidate[1]):
                x1, y1, x2, y2 = bag
                bx, by = center(bag)
                px1, py1, px2, py2 = person["bbox"]
                if (x2 <= x1 or y2 <= y1 or not px1 - .20 * scale <= bx <= px2 + .20 * scale
                        or not py1 + .35 * scale <= by <= py2):
                    continue
                if tid in matches and score >= .32:
                    item.bag_seen_during_carry = True
                ix, iy = center(item.box)
                # 상품 중심의 높이를 가방 높이로 정규화한다. 위쪽 경계는 0, 아래쪽은 1이며
                # 음수이면 아직 입구 위에 있다. 가방 크기가 바뀌어도 같은 기준으로 비교한다.
                depth = (iy - y1) / (y2 - y1)
                outside = not (x1 - .04 * scale <= item.origin[0] <= x2 + .04 * scale
                               and y1 <= item.origin[1] <= y2)
                travel = distance((ix, iy), item.origin) / scale
                continuous = item.observations >= 3 or (item.wrist_bridge and
                    travel >= .18)
                # 가방과 상품이 같이 움직이면 최초 상품 위치도 현재 가방과 겹칠 수 있다.
                # 같은 가방의 입구에서 시작해 안쪽으로 향한 움직임을 별도로 확인한다.
                same_bag = (previous_approach is not None
                            and intersection_over_union(bag, previous_approach[0]) >= .30)
                moved_below_rim = score >= .32 and same_bag and depth - previous_approach[1] >= .12
                if (self.recover_compressed and tid in matches and score >= .32
                        and x1 <= ix <= x2 and -.20 <= depth <= .20
                        and (item.bag_approach is None or
                             (intersection_over_union(bag, item.bag_approach[0]) >= .30
                              and depth < item.bag_approach[1]))):
                    item.bag_approach = (bag, depth)
                near_rim = self.recover_compressed and same_bag and -.10 <= depth < 0
                small_moving_item = (continuous and x1 <= ix <= x2
                                     and ((outside and travel >= .12) or moved_below_rim)
                                     and (item.box[2] - item.box[0]) * (item.box[3] - item.box[1])
                                     <= .30 * (x2 - x1) * (y2 - y1))
                inside_transfer = small_moving_item and (0 <= depth <= .66 or near_rim)
                if tid in matches and inside_transfer and not item.projected_path:
                    item.entered_bag = bag
                # 처음 가방이 보인 시점과 상품이 사라진 시점이 같으면 진입 과정을 보지 못했다.
                # 후속 슬롯에도 상품이 없고 같은 위치의 가방을 다시 검출해야 이 경로로 확정한다.
                pending = item.rim_disappearance
                if (tid not in matches and pending is not None and slot > pending.slot and score >= .55
                        and intersection_over_union(bag, pending.bag) >= .25):
                    self.checked_until[tid] = self.active[tid] = now + 2.
                    checked.append({"track_id": tid, "confirmed": True,
                                    "appearance_change": pending.appearance_change})
                    self.items.pop(tid)
                    break
                confirmed_bag = (item.entered_bag is not None and score >= .32
                                 and intersection_over_union(bag, item.entered_bag) >= .35)
                bag_just_detected = (item.wrist_bridge and not item.projected_path and score >= .40 and inside_transfer
                                     and slot - item.slot == 1)
                if (self.recover_compressed and tid not in matches and item.entered_bag is None
                        and item.rim_disappearance is None and item.observations >= 3
                        and not item.bag_seen_during_carry and outside and travel >= .20
                        and slot - item.slot == 1 and score >= .32 and small_moving_item):
                    # 열린 가방이 처음 검출된 프레임에서 상품이 사라지면,
                    # 같은 가방이 다시 검출될 때까지 이 관측을 보관한다.
                    other_wrist = person["keypoints"][19 - item.wrist]
                    ax1, ay1, ax2, ay2 = item.box
                    bag_held_at_rim = (other_wrist[2] >= .85
                                       and distance(other_wrist, (min(max(other_wrist[0], x1), x2), y1)) <= .10 * scale)
                    fully_covered = x1 <= ax1 and ax2 <= x2 and y1 <= ay1 and ay2 <= y2
                    if inside_transfer or (fully_covered and bag_held_at_rim):
                        remaining = article_appearance(frame, item.box)
                        if remaining is not None:
                            change = float(cv2.compareHist(item.appearance, remaining, cv2.HISTCMP_BHATTACHARYYA))
                            if change >= .55:
                                item.rim_disappearance = RimDisappearance(bag, change, slot)
                if (tid not in matches and 1 <= slot - item.slot <= self.max_gap - 1
                        and (confirmed_bag or bag_just_detected)):
                    # 한 프레임에서 검출에 실패했더라도 마지막 관측 위치에서
                    # 상품의 외관이 그대로 보이면 가려진 것으로 판단하지 않는다.
                    remaining = article_appearance(frame, item.box)
                    appearance_change = (None if remaining is None else
                                         float(cv2.compareHist(item.appearance, remaining, cv2.HISTCMP_BHATTACHARYYA)))
                    ax1, ay1, ax2, ay2 = item.box
                    # 입구에 걸쳐 보였던 상품의 마지막 검출 상자를 가방이 모두
                    # 덮으면 색상 변화와 함께 공간적으로도 가려짐이 확인된다.
                    inside_rim = (self.recover_compressed and confirmed_bag
                                  and x1 <= ax1 and ax2 <= x2 and y1 <= ay1 and ay2 <= y2
                                  and .18 <= depth <= .66 and iy < item.entered_bag[1])
                    covered_by_rim = inside_rim and score >= .60
                    minimum_change = .50 if covered_by_rim else .60
                    confirmed = appearance_change is not None and appearance_change >= minimum_change
                    if inside_rim and appearance_change is not None:
                        # 외관 변화와 강한 가방 검출이 한 슬롯에 겹치지 않아도 같은 입구에서 이어졌는지 확인한다.
                        prior_cover = item.rim_coverage
                        if (covered_by_rim and prior_cover is not None and slot == prior_cover.slot + 1
                                and intersection_over_union(bag, prior_cover.bag) >= .50
                                and appearance_change >= .45):
                            confirmed = True
                        elif not covered_by_rim and appearance_change >= .50:
                            item.rim_coverage = RimDisappearance(bag, appearance_change, slot)
                    if confirmed:
                        self.checked_until[tid] = now + 2.
                        self.active[tid] = now + 2.
                        self.items.pop(tid)
                    checked.append({"track_id": tid, "confirmed": confirmed,
                                    "appearance_change": appearance_change})
                    break
        # 상품 상자로 이미 판정한 사람은 건너뛴다. 색 영역 추적과 상자 추적이 같은
        # 가림을 각각 독립된 사건으로 처리하지 않도록 두 경로가 checked_until을 공유한다.
        for tid, (person, scale, projected) in colored_missing.items():
            if tid in self.checked_until:
                continue
            item = self.colored[tid]
            other = person["keypoints"][19 - item.wrist]
            for bag, score in bags.get(tid, ()):
                x1, y1, x2, y2 = bag
                if item.hue is None:
                    # 반대쪽 손이 가려져도 실제 손목과 상품 예상 위치가 함께 입구에
                    # 도달하고, 바로 다음 관측에도 같은 가방에서 상품이 안 보여야 한다.
                    hand = person["keypoints"][item.wrist]
                    if (score < (.60 if item.hidden is None else .40)
                            or not (x1 <= hand[0] <= x2 and y1 <= hand[1] <= y1 + .66 * (y2 - y1))
                            or not (x1 <= projected[0] <= x2 and y1 - .10 * (y2-y1) <= projected[1] <= y2)):
                        continue
                elif (score < .60 or other[2] < .85
                      or distance(other, (min(max(other[0], x1), x2), y1)) > .10 * scale
                      or (item.hidden is None and not (x1 <= projected[0] <= x2
                                                       and y1 <= projected[1] <= y1 + .60 * (y2 - y1)))):
                    continue
                if item.hidden is not None:
                    previous_bag, disappearance_slot = item.hidden
                    # 반사점은 조명 변화에도 쉽게 사라져 바로 다음 슬롯의 확인이 필요하다.
                    # 색상을 추적한 경우에는 이력이 살아 있는 동안 이후 슬롯에서 재확인할 수 있다.
                    consecutive = slot == disappearance_slot + 1 if item.hue is None else slot > disappearance_slot
                    if consecutive and intersection_over_union(bag, previous_bag) >= .50:
                        self.checked_until[tid] = self.active[tid] = now + 2.
                        self.items.pop(tid, None)
                        del self.colored[tid]
                        checked.append({"track_id": tid, "confirmed": True, "color_track": True,
                                        "brightness_track": item.hue is None})
                        break
                elif not (x1 <= item.origin[0] <= x2 and y1 <= item.origin[1] <= y2):
                    item.hidden = (bag, slot)
                    break
        self.trace = {"slot": slot, "seeded": sorted(seeded)[:32], "linked": sorted(matches)[:32],
                      "moving": sorted(moving)[:32],
                      "bag_detections": {tid: len(bags[tid]) for tid in sorted(bags)[:32]},
                      "entered_bag": sorted(tid for tid, item in self.items.items() if item.entered_bag is not None)[:32],
                      "concealment_checked": checked[:32], "active": sorted(self.active)[:32]}
        return set(self.active)
