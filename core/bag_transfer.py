"""손에 있던 상품이 가방 쪽으로 이동하다 가려지는 상황을 판정한다. 사람·가방·상품의 위치와 시간상 움직임을 연결하며, 손목 관측이 잠시
끊겨도 일관된 상품 궤적을 확인한다.
"""

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from core.article_tracking import article_appearance, intersection_over_union


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def distance(first, second):
    return hypot(first[0] - second[0], first[1] - second[1])


class BagDetector:
    def __init__(self, path):
        import torch
        from ultralytics import YOLO

        self.model = YOLO(str(path))
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.classes = [index for index, name in self.model.names.items()
                        if name in {"backpack", "handbag", "suitcase"}]

    def warmup_live(self):
        if self.device == 0:
            crop = np.zeros((480, 480, 3), dtype=np.uint8)
            self.model.predict([crop, crop], classes=self.classes, conf=.18, imgsz=480,
                               device=self.device, verbose=False)

    def detect(self, frame, people, *, close_views=()):
        from core.detector import detection_rows, predict_yolo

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
            if person["track_id"] in close_views and points is not None and min(points[9, 2], points[10, 2]) >= .60:
                cx, cy = (points[9, :2] + points[10, :2]) / 2
                left, right = max(0, int(cx - .35 * scale)), min(width, int(cx + .35 * scale))
                start, end = max(0, int(cy - .12 * scale)), min(height, int(cy + .47 * scale))
                if right - left >= 16 and end - start >= 16:
                    views.append((person["track_id"], left, start, frame[start:end, left:right]))
        candidates = {}
        if not views:
            return candidates
        results = predict_yolo(self.model, [view[3] for view in views], classes=self.classes,
                               conf=.18, imgsz=480, device=self.device, verbose=False)
        for (tid, left, top, _), result in zip(views, detection_rows(results)):
            for x1, y1, x2, y2, score, _ in result:
                box = (x1 + left, y1 + top, x2 + left, y2 + top)
                candidates.setdefault(tid, []).append((box, score))
        return candidates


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
    last_appearance: object = None
    projected_path: bool = False
    bag_seen_during_carry: bool = False


class BagTransferTracker:
    def __init__(self, *, recover_compressed=False):
        self.recover_compressed = recover_compressed
        self.reset()

    def reset(self):
        self.items = {}
        self.active = {}
        self.checked_until = {}
        self.slot = None
        self.trace = None

    def waiting_for_bag_observation(self, now):
        slot = int(now * 3 + 1e-6)
        return any(1 <= slot - item.slot <= (5 if item.rim_disappearance is not None else 2)
                   for item in self.items.values())

    def update(self, people, detections, now, frame, detector):
        slot = int(now * 3 + 1e-6)
        if self.slot is not None and slot < self.slot:
            self.reset()
        if slot == self.slot:
            return set(self.active)
        self.slot = slot
        self.active = {tid: end for tid, end in self.active.items() if now <= end}
        self.checked_until = {tid: end for tid, end in self.checked_until.items() if now <= end}
        observed = {person["track_id"]: person for person in people if person.get("observed", True)}
        max_gap = 3 if self.recover_compressed else 2
        # 관절이 한 번 비어도 다른 사람에게 상품을 넘기지 않는다.
        # 확인한 같은 ID가 짧은 시간 안에 다시 보이면 이전 관측과 비교한다.
        self.items = {tid: item for tid, item in self.items.items()
                      if (tid in observed or (self.recover_compressed and item.observations >= 2))
                      and slot - item.slot <= (5 if item.rim_disappearance is not None else max_gap)}
        moving = {}
        matches = {}
        seeded = []
        checked = []
        for tid, person in observed.items():
            points = person.get("keypoints")
            if points is None or tid in self.checked_until:
                continue
            scale = max(1., person["bbox"][3] - person["bbox"][1])
            item = self.items.get(tid)
            best = None
            if item is not None:
                last = center(item.box)
                gap = slot - item.slot
                wrist = points[item.wrist]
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
                    if (visual > .52 and not recent_match) or (score < .28 and recent > .44):
                        continue
                    wrist_bridge = False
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
                    item.rim_disappearance = None
                    item.last_appearance = best[3]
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
                        or (self.recover_compressed and item.observations >= 2 and gap < max_gap)):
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

        close_views = {tid for tid in moving if self.items[tid].projected_path}
        bags = detector.detect(frame, [person for person, _ in moving.values()], close_views=close_views) if moving else {}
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
                inside_transfer = (continuous and x1 <= ix <= x2
                                   and (0 <= depth <= .66 or near_rim)
                                   and ((outside and travel >= .12) or moved_below_rim)
                                   and (item.box[2] - item.box[0]) * (item.box[3] - item.box[1])
                                   <= .30 * (x2 - x1) * (y2 - y1))
                if tid in matches and inside_transfer and not item.projected_path:
                    item.entered_bag = bag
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
                        and slot - item.slot == 1 and score >= .32 and inside_transfer):
                    # 열린 가방이 처음 검출된 프레임에서 상품이 사라지면,
                    # 같은 가방이 다시 검출될 때까지 이 관측을 보관한다.
                    remaining = article_appearance(frame, item.box)
                    if remaining is not None:
                        change = float(cv2.compareHist(item.appearance, remaining, cv2.HISTCMP_BHATTACHARYYA))
                        if change >= .55:
                            item.rim_disappearance = RimDisappearance(bag, change, slot)
                if (tid not in matches and 1 <= slot - item.slot <= max_gap - 1
                        and (confirmed_bag or bag_just_detected)):
                    # 한 프레임에서 검출에 실패했더라도 마지막 관측 위치에서
                    # 상품의 외관이 그대로 보이면 가려진 것으로 판단하지 않는다.
                    remaining = article_appearance(frame, item.box)
                    appearance_change = (None if remaining is None else
                                         float(cv2.compareHist(item.appearance, remaining, cv2.HISTCMP_BHATTACHARYYA)))
                    ax1, ay1, ax2, ay2 = item.box
                    # 입구에 걸쳐 보였던 상품의 마지막 검출 상자를 가방이 모두
                    # 덮으면 색상 변화와 함께 공간적으로도 가려짐이 확인된다.
                    covered_by_rim = (self.recover_compressed and confirmed_bag and score >= .60
                                      and x1 <= ax1 and ax2 <= x2 and y1 <= ay1 and ay2 <= y2
                                      and .18 <= depth <= .66 and iy < item.entered_bag[1])
                    minimum_change = .50 if covered_by_rim else .60
                    confirmed = appearance_change is not None and appearance_change >= minimum_change
                    if confirmed:
                        self.checked_until[tid] = now + 2.
                        self.active[tid] = now + 2.
                        self.items.pop(tid)
                    checked.append({"track_id": tid, "confirmed": confirmed,
                                    "appearance_change": appearance_change})
                    break
        self.trace = {"slot": slot, "seeded": sorted(seeded)[:32], "linked": sorted(matches)[:32],
                      "moving": sorted(moving)[:32],
                      "bag_detections": {tid: len(bags[tid]) for tid in sorted(bags)[:32]},
                      "entered_bag": sorted(tid for tid, item in self.items.items() if item.entered_bag is not None)[:32],
                      "concealment_checked": checked[:32], "active": sorted(self.active)[:32]}
        return set(self.active)
