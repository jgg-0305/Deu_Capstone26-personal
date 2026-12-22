"""저장된 CSV만 읽어서 복원 후보 순위와 4채널 8회 시험의 판정을 검산한다."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROUNDS = range(1, 9)
THEFT = {
    "cam00": [(24, 31), (36, 49)],
    "cam01": [(26, 33), (34, 41)],
    "cam02": [(24, 29), (30, 35), (36, 42), (43, 49)],
    "cam03": [(25, 31), (32, 37), (39, 45), (46, 50)],
}
NORMAL = {"cam01": (6, 24), "cam02": (5, 23), "cam03": (6, 23)}


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def priority(row):
    # 검출 수가 같으면 정상 오탐과 라벨 밖 경보가 적은 순으로 비교한다.
    return (-int(row["hits_of_24"]), int(row["normal_fp"]), int(row["unlabeled"]),
            -int(row["frames_of_1296"]), float(row["frame_ms"]))


def main():
    trials = read_csv("ranking.csv")
    check(len(trials) == len({r["run"] for r in trials}) == 85, "실험 기록 수를 확인하세요.")
    check(trials == sorted(trials, key=priority), "후보 순위가 기준과 다릅니다.")
    print(f"비교 대상 {len(trials)}회, 선택한 실행 {trials[0]['run']}")

    # 같은 회차와 카메라의 같은 구간에 여러 경보가 있어도 검출은 한 건이다.
    alarms = defaultdict(list)
    normal, outside = Counter(), Counter()
    for row in read_csv("theft_alarms.csv"):
        n, cam, at = int(row["round"]), row["camera"], float(row["second"])
        check(n in ROUNDS and cam in THEFT, f"경보의 회차나 카메라 오류 {row}")
        if row["method"] == "model":
            check(0.90 <= float(row["score"]) <= 1, f"모델 점수 오류 {row}")
        else:
            check(row["method"] == "rule" and not row["score"], f"규칙 경보 오류 {row}")
        for start, end in THEFT[cam]:
            if start <= at < end:
                alarms[n, cam, start, end].append(at)
                break
        else:
            if cam in NORMAL and NORMAL[cam][0] <= at < NORMAL[cam][1]:
                normal[n] += 1
            else:
                outside[n] += 1

    intervals = read_csv("intervals.csv")
    remaining = {(n, cam, a, b) for n in ROUNDS for cam in THEFT for a, b in THEFT[cam]}
    for row in intervals:
        n, cam = int(row["round"]), row["camera"]
        a, b = int(row["start"]), int(row["end"])
        key = n, cam, a, b
        check(key in remaining, f"중복되거나 정의되지 않은 구간 {key}")
        remaining.remove(key)
        times = alarms.get(key, [])
        check(int(row["alarm_count"]) == len(times) and int(row["detected"]) == bool(times),
              f"경보 개수 또는 검출 판정 오류 {key}")
        first = float(row["first"]) if row["first"] else None
        check(first == min(times, default=None), f"최초 경보 시각 오류 {key}")
        total = sum(int(row[k]) for k in ("processed", "overflow", "stale", "before_worker"))
        check(total == int(row["target"]) == (b - a) * 3, f"구간 프레임 합계 오류 {key}")
    check(not remaining, f"빠진 구간 {remaining}")

    hits = Counter(k[0] for k in alarms)
    by_camera = Counter(k[1] for k in alarms)
    rounds = read_csv("rounds.csv")
    check([int(r["round"]) for r in rounds] == list(ROUNDS), "회차 순서 또는 개수 오류")
    target = 54 * 3 * len(THEFT)
    for row in rounds:
        n = int(row["round"])
        observed = tuple(int(row[k]) for k in ("hits", "miss", "normal_fp", "outside"))
        check(observed == (hits[n], 12 - hits[n], normal[n], outside[n]), f"{n}회 경보 합계 오류")
        received = int(row["frames"]) + int(row["overflow"]) + int(row["stale"])
        check(received == int(row["received"]) <= target, f"{n}회 수신 합계 오류")
        check(int(row["frames"]) + int(row["missing"]) == target, f"{n}회 목표 장수 오류")

    print(f"검출 {len(alarms)}/{len(intervals)} ({len(alarms)/len(intervals):.1%}), "
          f"누락 {len(intervals)-len(alarms)}, 정상 오탐 {normal.total()}, 라벨 밖 {outside.total()}")
    print("회차별 검출", [hits[n] for n in ROUNDS])
    for cam, windows in THEFT.items():
        print(f"{cam} 검출 {by_camera[cam]}/{len(windows)*len(ROUNDS)}")
    print(f"분석 프레임 {sum(int(r['frames']) for r in rounds)}/{target*len(ROUNDS)}")


if __name__ == "__main__":
    main()
