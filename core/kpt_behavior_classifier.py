# 사람별 관절 시계열을 모아 행동을 분류한다. 관절을 인물 상자에 상대적인 좌표로 바꾸고, 체크포인트의 입력 규격에 맞춰 윈도우를 만든다.
# 관측 누락과 재연결 시 이전 추론이 새 증거로 쓰이지 않게 상태를 관리한다.
"""키포인트 기반 이상행동 분류 — KeypointLSTM + 트랙별 슬라이딩 윈도우 버퍼.

YOLO pose 가 추출한 17관절 좌표 시퀀스를 입력으로 받아
인물별로 이상행동을 분류한다.

파이프라인:
    YOLO pose → (17, 3) keypoints per person
    → _encode : bbox 상대 정규화 → (34,) 벡터
    → 30프레임 deque (track_id별)
    → KeypointLSTM → (class_id, confidence)

학습된 가중치 포맷: plain state_dict() (module. 접두사 없음)
    torch.save(model.state_dict(), 'kpt_behavior.pth')
새 가중치는 state_dict와 input_config를 함께 저장할 수 있다.
sample_fps가 있으면 웹의 영상 타임스탬프로 학습 시점의 관절 간격을 유지한다.
"""

from collections import deque, OrderedDict
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_KPT_CONF_THR = 0.3   # 이 값 미만 관절은 (0, 0) 처리


class KeypointLSTM(nn.Module):
    """경량 키포인트 시퀀스 → 행동 분류기 (v1 — 구버전 체크포인트 호환용).

    입력 : (B, T, 34)  — T 프레임, 17관절 × (x, y) 정규화 좌표
    출력 : (B, num_classes)
    """

    def __init__(self, input_size: int = 34, hidden: int = 128,
                 num_layers: int = 2, num_classes: int = 8, dropout: float = 0.3):
        super().__init__()
        self.norm = nn.LayerNorm(input_size)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])  # 마지막 레이어의 hidden state


class KeypointLSTMv2(nn.Module):
    """v2 — 속도 특징 + BiLSTM + attention pooling.

    train/1_behavior/model_kpt.py 의 KeypointLSTMv2 와 동일 구조.
    입력은 v1과 같은 (B, T, 34) — 속도는 forward 내부에서 계산.
    """

    def __init__(self, input_size: int = 34, hidden: int = 128,
                 num_layers: int = 2, num_classes: int = 8, dropout: float = 0.5):
        super().__init__()
        feat = input_size * 2
        self.norm = nn.LayerNorm(feat)
        self.lstm = nn.LSTM(
            input_size=feat,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = nn.Linear(hidden * 2, 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nz = (x != 0).float()
        vel = (x[:, 1:] - x[:, :-1]) * nz[:, 1:] * nz[:, :-1]
        vel = F.pad(vel, (0, 0, 1, 0))
        f = self.norm(torch.cat([x, vel], dim=2))
        out, _ = self.lstm(f)
        w = torch.softmax(self.attn(out), dim=1)
        return self.head((w * out).sum(dim=1))


def _encode(kpts, bbox, conf_thr: float = _KPT_CONF_THR) -> np.ndarray:
    """(17, 3) keypoints → (34,) bbox-상대 정규화 벡터.

    x' = (kx - x1) / bbox_w,  y' = (ky - y1) / bbox_h
    신뢰도 미달 관절은 (0, 0).
    """
    x1, y1, x2, y2 = bbox
    bw, bh = max(float(x2 - x1), 1.0), max(float(y2 - y1), 1.0)
    vec = np.zeros(34, dtype=np.float32)
    if kpts is not None:
        for i, (kx, ky, kc) in enumerate(kpts):
            if float(kc) >= conf_thr:
                vec[i * 2]     = (float(kx) - x1) / bw
                vec[i * 2 + 1] = (float(ky) - y1) / bh
    return vec


def _observed_low_reach(sequence, frames):
    """최근 관측에서 양손 중 하나가 같은 쪽 골반 아래로 내려갔는지 확인한다."""
    for vector in list(sequence)[-frames:]:
        pose = vector[:34].reshape(17, 2)
        wrists, hips = pose[9:11], pose[11:13]
        visible = wrists.any(axis=1) & hips.any(axis=1)
        if np.any(visible & (wrists[:, 1] - hips[:, 1] >= .12)):
            return True
    return False


def _near_another_person(track, tracks):
    x1, y1, x2, y2 = track["bbox"]
    height = max(float(y2 - y1), 1.0)
    for other in tracks:
        if other["track_id"] == track["track_id"] or not other.get("observed", True):
            continue
        ox1, oy1, ox2, oy2 = other["bbox"]
        distance = math.hypot((x1 + x2 - ox1 - ox2) / 2, (y1 + y2 - oy1 - oy2) / 2)
        if distance <= .75 * height:
            return True
    return False


class TrackBehaviorBuffer:
    """트랙 ID별 키포인트 시퀀스를 관리하고 행동 추론을 실행한다.

    매 프레임 update(tracks, kpt_map) 를 호출하면
    {track_id: (class_id, confidence)} 딕셔너리를 반환한다.
    버퍼가 아직 seq_len 을 채우지 못한 트랙은 결과 없음.
    """

    def __init__(self, model_path: str, seq_len: int = 30, stride: int = 5,
                 device=None, ema_alpha: float = 0.6, abn_conf_thr: float = 0.5,
                 max_missing: int = 30, max_gap: int = 3, *,
                 theft_confirmation_threshold: float | None = None,
                 verify_live_vandalism: bool = False, retry_missed_stride: bool = False,
                 fast_theft_confirmation: bool = False, shared_model: nn.Module | None = None,
                 max_source_gap_seconds: float = 0.):
        self.seq_len = seq_len
        self.stride = max(1, stride)
        self.retry_missed_stride = retry_missed_stride
        self._first_inference_count = seq_len + (-seq_len % self.stride)
        self._next_inference: dict[int, int] = {}
        self._gap_probe: dict[int, tuple[int, float | None]] = {}
        # 트랙별 다음 확인 슬롯, 직전 원시 점수, 반복 확인을 끝낼 슬롯.
        self._theft_confirmation_due: dict[int, tuple[int, float, int]] = {}
        # 예측 확률 시간 스무딩 계수 (이전 EMA 가중치) — 깜빡임·순간 오탐 억제
        self.ema_alpha = ema_alpha
        # 스무딩된 이상행동 확률이 이 값 미만이면 정상으로 간주 (오경보 억제)
        self.abn_conf_thr = abn_conf_thr
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )

        # 공유 중인 평가 모델에 .to()와 .eval()을 다시 호출하면 다른 채널의 추론과 겹칠 수 있다.
        self.model = shared_model
        if self.model is None:
            self.model = self._build_and_load(model_path)
            self.model.to(self.device).eval()
        # 새 체크포인트에는 시간 단위의 입력 규격이 들어 있다.
        # 상태 사전만 담은 이전 가중치는 호출 시마다 모으던 방식을 유지한다.
        self.input_config = getattr(self.model, "behavior_input_config", {})
        self.sample_fps = self.input_config.get("sample_fps")
        self.confirmation_threshold = (
            theft_confirmation_threshold if self.sample_fps is not None else None
        )
        self.fast_theft_confirmation = fast_theft_confirmation and self.confirmation_threshold is not None
        self.confirmation_labels = {5, 6} if self.input_config.get("confirm_abandonment") is True else {6}
        self.verify_live_vandalism = verify_live_vandalism and self.confirmation_threshold is not None
        if self.verify_live_vandalism:
            self.confirmation_labels.add(2)
        if self.input_config.get("confirm_assault") is True:
            self.confirmation_labels.add(7)
        self.arson_specialist = getattr(self.model, "arson_specialist", None)
        self.feature_size = 34
        self.context_encoder = None
        if self.input_config.get("architecture") == "hand_fusion_v1":
            from core.hand_behavior import INPUT_SIZE, encode_context
            self.feature_size = INPUT_SIZE
            self.context_encoder = encode_context
        self._sample_index = None

        # 트랙별 34차원 관절 특징 버퍼
        self._bufs: dict[int, deque] = {}
        # track_id → frame 카운터
        self._cnts: dict[int, int] = {}
        # track_id → EMA 확률 벡터 (num_classes,)
        self._probs: dict[int, np.ndarray] = {}
        self._arson_probs: dict[int, np.ndarray] = {}
        # 트랙별 행동 클래스와 신뢰도
        self._results: dict[int, tuple] = {}
        # 사람마다 마지막 추론이 생성된 시점을 기록한다.
        # 추론 창 사이에 표시를 유지하더라도 새 사건 근거로 보지 않는다.
        self.inference_origins: dict[int, tuple[int, int, float]] = {}
        self.inference_count = 0
        self._previous_raw_action: dict[int, tuple[int, float]] = {}
        self._confirmed_action: dict[int, tuple[int, float]] = {}
        self._pending_vandalism = set()
        self.max_missing = max_missing
        self.max_gap = max_gap
        self.max_source_gap = min(max_missing, int(max_source_gap_seconds * (self.sample_fps or 0)))
        self._missing: dict[int, int] = {}
        self.reset_count = 0
        self.recovered_source_gaps = 0

    @staticmethod
    def _build_and_load(path: str) -> nn.Module:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        # plain state_dict 또는 wrapper dict 둘 다 처리
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            state = ckpt["state_dict"]
        else:
            state = ckpt
        # DataParallel 키 접두사 제거
        state = OrderedDict(
            (k[7:] if k.startswith("module.") else k, v)
            for k, v in state.items()
        )
        # 체크포인트 구조로 모델 버전 자동 감지 (v2는 attn 레이어 보유)
        config = ckpt.get("input_config", {}) if "state_dict" in ckpt else {}
        if config:
            expected_labels = ["normal", "fall", "vandalism", "arson", "smoking", "abandon", "theft", "assault"]
            if config.get("labels") != expected_labels or config.get("sequence_length") != 30:
                raise ValueError("행동 모델의 클래스 순서 또는 시퀀스 길이가 앱과 다릅니다.")
            fps = config.get("sample_fps")
            if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
                raise ValueError("행동 모델의 학습 FPS가 올바르지 않습니다.")
        architecture = config.get("architecture")
        if architecture == "hand_fusion_v1":
            from core.hand_behavior import HandFusion
            model = HandFusion()
        elif architecture is None:
            model = KeypointLSTMv2() if "attn.weight" in state else KeypointLSTM()
        else:
            raise ValueError("지원하지 않는 행동 모델 구조입니다.")
        model.load_state_dict(state)
        if "arson_specialist_state_dict" in ckpt:
            if architecture != "hand_fusion_v1":
                raise ValueError("방화 보조 가중치는 HandFusion 모델에서만 지원합니다.")
            model.arson_specialist = HandFusion()
            model.arson_specialist.load_state_dict(ckpt["arson_specialist_state_dict"])
        model.behavior_input_config = config
        return model

    def update(self, tracks: list, kpt_map: dict, source_seconds=None, *, frame=None, features=None) -> dict:
        """tracks, kpt_map 을 받아 결과 딕셔너리를 반환·갱신한다."""
        gap = 0
        if self.sample_fps is not None and source_seconds is not None:
            if not math.isfinite(source_seconds) or source_seconds < 0:
                raise ValueError("영상 시간은 유효한 0 이상의 초 단위 값이어야 합니다.")
            index = math.floor(source_seconds * self.sample_fps + 1e-6)
            if self._sample_index is not None:
                if index < self._sample_index:
                    # 되감기가 발생하면 새 관절 시퀀스를 시작한다.
                    for tid in list(self._bufs):
                        self._forget(tid)
                elif index == self._sample_index:
                    # 같은 영상 슬롯의 다른 프레임은 화면 표시만 갱신한다. 같은 시점의
                    # 관절을 여러 번 넣으면 동작 길이와 다음 추론 시각이 달라진다.
                    visible = {t["track_id"] for t in tracks if t.get("observed", True)
                               and (_encode(kpt_map.get(t["track_id"]), t["bbox"]) if features is None
                                    else features[t["track_id"]][:34]).any()}
                    return {tid: self._confirmed_action.get(tid, value)
                            for tid, value in self._results.items() if tid in visible
                            and sum(bool(item.any()) for item in self._bufs[tid]) >= self.seq_len * .5}
                else:
                    # 원본 시간축에서 관측이 오랫동안 비어 있으면
                    # 누락 구간 전후 동작을 연속인 것처럼 이어 붙이지 않는다.
                    gap = min(index - self._sample_index - 1, self.max_missing + 1)
                    for _ in range(gap):
                        self._advance([], {}, source_frame_missing=True)
            self._sample_index = index
        return self._advance(tracks, kpt_map, frame=frame, features=features, source_gap=gap)

    # 도난 추가 확인이 진행 중일 때 다음 세 영상 슬롯을 RTSP 대기열에서 보호하도록 알린다.
    def theft_recheck_slots(self):
        # 첫 고신뢰 추론 이후 다음 확인까지 필요한 슬롯만 예약한다.
        # 기준에 못 미친 후보와 이미 지난 예약은 대기열 우선권을 갖지 않는다.
        regular = max((max(0, due - self._cnts[tid])
                       for tid, (due, score, _) in self._theft_confirmation_due.items()
                       if score >= self.confirmation_threshold), default=0)
        return max(regular, int(any(score is not None for _, score in self._gap_probe.values())))

    def waiting_for_theft_confirmation(self, source_seconds):
        if not self._theft_confirmation_due or self._sample_index is None:
            return False
        ahead = math.floor(source_seconds * self.sample_fps + 1e-6) - self._sample_index
        return 0 < ahead <= 3

    def _advance(self, tracks: list, kpt_map: dict, *, frame=None, features=None,
                 source_frame_missing=False, source_gap=0) -> dict:
        # 추적기가 예측만으로 유지한 ID와 관절을 전혀 얻지 못한 ID는 이번 실측에서 뺀다.
        # 아래 누락 처리에서 해당 시점에 0을 넣어 인물별 시간축을 맞춘다.
        observed_ids = set()
        for t in tracks:
            tid = t["track_id"]
            points = kpt_map.get(tid)
            vec = _encode(points, t["bbox"]) if features is None else features[tid]

            if not t.get("observed", True) or not vec[:34].any():
                continue
            observed_ids.add(tid)
            missing = self._missing.get(tid, 0)
            # 같은 ID의 두 실측 사이가 전부 영상 시각의 빈 슬롯일 때만 관절 이력을 보존한다.
            # 한 번이라도 분석한 화면에서 사람이나 관절이 사라졌다면 기존 가림 기준을 적용한다.
            recovered = self.max_gap < missing == source_gap <= self.max_source_gap
            if recovered:
                # 빈 슬롯은 0으로 남겨 유효 관절 비율을 그대로 검사한다. 공백 전의 확률이나
                # 도난 후보는 재사용하지 않고 새 실측에서만 다시 판정한다.
                self._clear_predictions(tid)
                self.recovered_source_gaps += 1
            elif missing > self.max_gap:
                self._forget(tid)

            if tid not in self._bufs:
                self._bufs[tid] = deque(maxlen=self.seq_len)
                self._cnts[tid] = 0
            self._missing[tid] = 0

            if self.context_encoder and features is None:
                vec = self.context_encoder(frame, points, t["bbox"], vec)
            self._bufs[tid].append(vec)
            self._cnts[tid] += 1

            # 실시간에서는 예정 슬롯이 유실되면 다음 유효 관측에서 밀린 추론을 재시도한다.
            count = self._cnts[tid]
            due = (count >= self._next_inference.get(tid, self._first_inference_count)
                   if self.retry_missed_stride else count % self.stride == 0)
            if recovered and count // self.stride > (count - source_gap - 1) // self.stride:
                due = True
            # RTSP 전송·분석 지연으로 정기 추론 슬롯이 빠지면 첫 실측에서 한 번 보충한다.
            # 보충 이후에도 원래 주기를 유지하고, 관측에서 인물이 사라지면 보충을 취소한다.
            scheduled = count
            if self.fast_theft_confirmation and not self.retry_missed_stride:
                scheduled = self._next_inference.pop(tid, count)
                due = due or scheduled < count
            # 정기 추론과 도난 재확인은 서로 다른 일정이다. 재확인이 늦어졌다면 예정 시점
            # 주변부터 현재까지 실측이 두 번 이상 있어야 하고, 허용 공백을 넘긴 예약은 버린다.
            early_check = self._theft_confirmation_due.get(tid)
            early_confirmation = False
            if early_check is not None and count >= early_check[0]:
                delayed = count - early_check[0]
                if delayed > self.max_gap:
                    self._theft_confirmation_due.pop(tid)
                else:
                    recent = list(self._bufs[tid])[-(delayed + 3):]
                    early_confirmation = sum(bool(item.any()) for item in recent) >= 2
            # 정기 추론 직전에 영상 두세 슬롯이 빠지면 공백 직후의 창에
            # 새 동작이 충분히 담기지 않는다. 실측이 두 장 더 이어질 때만
            # 다음 정기 추론 전 한 번 확인한다. 중간 공백이나 ID 변경은 제외한다.
            if (due and self.fast_theft_confirmation and self.max_source_gap > 0
                    and 2 <= source_gap == missing <= self.max_gap and self.stride > 3
                    and count >= self._first_inference_count and count % self.stride == 0):
                self._gap_probe[tid] = (count + 2, None)
            probe_at, prior_probe = self._gap_probe.get(tid, (None, None))
            probe = probe_at == count
            if probe:
                self._gap_probe.pop(tid)
            probe = probe and early_check is None and tid not in self._confirmed_action and not due
            # 누락된 시점도 버퍼 한 칸을 차지한다. 시간 길이가 찼더라도 절반 이상이
            # 실제 특징으로 채워져야 정기 추론과 추가 확인을 실행한다.
            if (len(self._bufs[tid]) == self.seq_len
                    and (due or early_confirmation or probe)
                    and sum(bool(item.any()) for item in self._bufs[tid]) >= self.seq_len * 0.5):
                probs = self._infer(self._bufs[tid])
                if self.retry_missed_stride and due:
                    self._next_inference[tid] = count + self.stride
                self._theft_confirmation_due.pop(tid, None)
                self.inference_count += 1
                # 같은 추론에서 두 종류의 근거를 만든다. 연속 확인에는 이번 창의 원점수를 쓰고,
                # 일반 표시에는 아래에서 과거 확률과 섞은 지수 이동 평균을 쓴다.
                raw_label = int(probs.argmax())
                raw_score = float(probs[raw_label])
                if probe:
                    # 탐색 결과는 EMA와 표시 상태를 바꾸지 않는다. 바로 다음
                    # 실측도 독립적으로 기준을 넘을 때만 확정 경로로 들어간다.
                    if raw_label == 6 and raw_score >= self.confirmation_threshold:
                        if prior_probe is None:
                            self._gap_probe[tid] = (count + 1, raw_score)
                        else:
                            self.inference_origins[tid] = (self.inference_count, raw_label, raw_score)
                            self._confirmed_action[tid] = (6, min(prior_probe, raw_score))
                    continue
                # 정기 추론과 별도로 실행된 확인은 도난 근거만 갱신한다. 기존 EMA와 다른 클래스 표시에는 반영하지 않는다.
                if early_confirmation and not due:
                    if raw_label == 6:
                        _, previous_score, retry_until = early_check
                        # 두 점수 중 낮은 값이 기준을 넘어야 두 관측이 모두 유효하다.
                        # 높은 한 번의 점수로 직전의 부족한 근거를 상쇄할 수 없다.
                        if min(raw_score, previous_score) >= self.confirmation_threshold:
                            self.inference_origins[tid] = (self.inference_count, raw_label, raw_score)
                            self._confirmed_action[tid] = (6, min(previous_score, raw_score))
                        elif (raw_score >= self.confirmation_threshold
                              or (previous_score < self.confirmation_threshold and count < retry_until)):
                            # 도난이 계속 최상위인 동안 정기 추론 사이의 짧은 구간만 확인한다.
                            self._theft_confirmation_due[tid] = (count + 1, raw_score, retry_until)
                    continue
                self.inference_origins[tid] = (self.inference_count, raw_label, raw_score)
                # 시간 EMA 스무딩 — 단발성 오탐·라벨 깜빡임 억제
                prev = self._probs.get(tid)
                if prev is not None:
                    probs = self.ema_alpha * prev + (1.0 - self.ema_alpha) * probs
                self._probs[tid] = probs

                cls = int(probs.argmax())
                conf = float(probs[cls])
                # 이상행동인데 스무딩 확률이 임계값 미만 → 정상으로 보고 (오경보 억제)
                if cls != 0 and conf < self.abn_conf_thr:
                    cls, conf = 0, float(probs[0])
                # 새로운 두 추론 창에서 확인하되 지수 이동 평균 기록을 바꾸거나
                # 중간 영상 프레임에 반복 표시된 예측을 근거로 재사용하지 않는다.
                self._confirmed_action.pop(tid, None)
                self._pending_vandalism.discard(tid)
                if self.confirmation_threshold is not None:
                    previous_label, previous_score = self._previous_raw_action.get(tid, (None, 0.))
                    self._previous_raw_action[tid] = (raw_label, raw_score)
                    # 정기 추론과 추가 확인이 같은 슬롯에 도착하면 직전 추가 확인의 증거도 사용한다.
                    if raw_label == 6 and early_confirmation and early_check[1] >= self.confirmation_threshold:
                        previous_label, previous_score = 6, early_check[1]
                    confirmed_score = min(previous_score, raw_score)
                    if (self.verify_live_vandalism and cls == 2
                            and (raw_label != 2 or previous_label != 2 or confirmed_score < self.confirmation_threshold)):
                        self._pending_vandalism.add(tid)
                        cls, conf = 0, float(probs[0])
                    if (cls == 0 and raw_label == previous_label and raw_label in self.confirmation_labels
                            and confirmed_score >= self.confirmation_threshold
                            and (raw_label != 5 or _observed_low_reach(self._bufs[tid], 2 * self.stride - 1))
                            and (raw_label != 7 or _near_another_person(t, tracks))):
                        self._confirmed_action[tid] = (raw_label, confirmed_score)
                    # 지연 보충 추론도 원래의 확인 시각을 지킨다. 이미 지난 경우라도
                    # 같은 프레임을 두 번 세지 않고 반드시 다음 실측을 기다린다.
                    if (self.fast_theft_confirmation and due and self.stride > 3
                            and raw_label == 6 and raw_score >= self.confirmation_threshold
                            and cls == 0 and tid not in self._confirmed_action):
                        self._theft_confirmation_due[tid] = (max(count + 1, scheduled + 3),
                                                             raw_score, scheduled + self.stride)
                    elif (self.fast_theft_confirmation and due and self.stride > 3
                          and raw_label == 6 and cls == 0
                          and self.confirmation_threshold - .08 <= raw_score < self.confirmation_threshold):
                        # 도난 후보가 기준에 가까워지면 다음 실측을 검사한다. 후보 점수는 일정에만 사용한다.
                        self._theft_confirmation_due[tid] = (count + 1, raw_score, count + self.stride)
                if self.arson_specialist is not None:
                    specialist = self._infer_model(self._bufs[tid], self.arson_specialist)
                    previous = self._arson_probs.get(tid)
                    if previous is not None:
                        specialist = self.ema_alpha * previous + (1.0 - self.ema_alpha) * specialist
                    self._arson_probs[tid] = specialist
                    # 재학습 모델도 독립적으로 방화를 가장 높게 평가하고 확정된 행동이 없을 때만
                    # 이전 모델의 방화 점수를 사용한다.
                    if (cls == 0 and tid not in self._confirmed_action and int(probs.argmax()) == 3 and probs[3] >= .5
                            and specialist[3] >= max(.90, self.abn_conf_thr, self.confirmation_threshold or 0)):
                        self._confirmed_action[tid] = (3, float(specialist[3]))
                self._results[tid] = (cls, conf)

        # 짧은 누락은 학습 추출기와 같은 0 벡터로 표시하고 수집 기록을 보존한다.
        # 실제로 관찰하지 못한 시점에는 새 행동 판정이나 사건을 생성하지 않는다.
        for tid in list(self._bufs):
            if tid not in observed_ids:
                self._gap_probe.pop(tid, None)
                self._confirmed_action.pop(tid, None)
                missing = self._missing[tid] = self._missing.get(tid, 0) + 1
                label, score = self._previous_raw_action.get(tid, (None, 0.))
                # 수신하지 못한 프레임은 인물이 사라졌다는 관측으로 취급하지 않는다.
                keep_theft = (source_frame_missing and self.fast_theft_confirmation and missing <= self.max_gap
                              and label == 6 and score >= self.confirmation_threshold)
                if not keep_theft:
                    self._previous_raw_action.pop(tid, None)
                if not (source_frame_missing and missing <= self.max_gap):
                    self._theft_confirmation_due.pop(tid, None)
                if self._missing[tid] > self.max_missing:
                    self._forget(tid)
                else:
                    self._bufs[tid].append(np.zeros(self.feature_size, dtype=np.float32))
                    self._cnts[tid] += 1
                    if self.fast_theft_confirmation and not self.retry_missed_stride:
                        if not source_frame_missing or missing > self.max_gap:
                            self._next_inference.pop(tid, None)
                        elif self._cnts[tid] >= self._first_inference_count and self._cnts[tid] % self.stride == 0:
                            self._next_inference[tid] = self._cnts[tid]

        return {tid: self._confirmed_action.get(tid, value) for tid, value in self._results.items()
                if tid in observed_ids and sum(bool(item.any()) for item in self._bufs[tid]) >= self.seq_len * 0.5}

    def _clear_predictions(self, tid):
        self._gap_probe.pop(tid, None)
        self._next_inference.pop(tid, None)
        self._theft_confirmation_due.pop(tid, None)
        self._probs.pop(tid, None)
        self._arson_probs.pop(tid, None)
        self._results.pop(tid, None)
        self._previous_raw_action.pop(tid, None)
        self._confirmed_action.pop(tid, None)
        self._pending_vandalism.discard(tid)
        self.inference_origins.pop(tid, None)

    def _forget(self, tid):
        self._clear_predictions(tid)
        self._bufs.pop(tid, None)
        self._cnts.pop(tid, None)
        self._missing.pop(tid, None)
        self.reset_count += 1

    def reset(self):
        """카메라가 새로 연결되면 이전 영상의 시간 상태를 비운다."""
        for tid in list(self._bufs):
            self._forget(tid)
        self._sample_index = None

    def progress(self, track_id):
        """추론 조건을 바꾸지 않고 해당 인물의 관절 수집 진행도를 반환한다."""
        buf = self._bufs.get(track_id, ())
        missing = self._missing.get(track_id, 0)
        valid = sum(bool(item.any()) for item in buf)
        probs = self._probs.get(track_id)
        candidate = None if probs is None else {"label": int(probs.argmax()), "score": float(probs.max())}
        state = "tracking_gap" if missing else "collecting" if len(buf) < self.seq_len else (
            "insufficient_keypoints" if valid < self.seq_len * 0.5 else "classified" if track_id in self._results else "collecting")
        theft_score = None if probs is None else float(probs[6])
        confirmed = self._confirmed_action.get(track_id)
        if state == "classified" and confirmed is not None:
            confirmed_label, confirmed_score = confirmed
            candidate = {"label": confirmed_label, "score": confirmed_score}
            if confirmed_label == 6:
                theft_score = confirmed_score
        # 정상 점수가 가장 높더라도 기준을 충족하지 못하면 미확정으로 둔다.
        if state == "classified" and (candidate["score"] < self.abn_conf_thr or track_id in self._pending_vandalism):
            state = "uncertain"
        return {"collected": len(buf), "required": self.seq_len,
                "valid": valid, "missing_frames": missing, "state": state, "candidate": candidate,
                "theft_score": theft_score}

    def rule_candidates(self, visible_predictions, minimum):
        """규칙과 모델의 경쟁을 조정하는 데 별도로 정한 신뢰도 기준을 적용한다."""
        candidates = {}
        for tid in visible_predictions:
            # 화면에 남아 있는 확정 행동과 이번 규칙의 근거가 순환하지 않게, 비교에는
            # 저장해 둔 모델 확률을 쓴다. minimum은 이 비교에서만 쓰는 기준이다.
            prob = self._probs.get(tid)
            if prob is not None:
                label = int(prob.argmax())
                score = float(prob[label])
                candidates[tid] = (label if score >= minimum else 0, score)
        return candidates

    @torch.no_grad()
    def _infer(self, buf: deque) -> np.ndarray:
        return self._infer_model(buf, self.model)

    @torch.no_grad()
    def _infer_model(self, buf: deque, model: nn.Module) -> np.ndarray:
        # 오래된 시점부터 쌓은 한 사람의 시퀀스 앞에 배치 축을 추가한다.
        # 입력 형상은 (1, 시점 수, 특징 수)이며 마지막 softmax는 행동 클래스 축에 적용한다.
        seq = torch.from_numpy(np.stack(list(buf))).unsqueeze(0).to(self.device, dtype=torch.float32)
        prob = torch.softmax(model(seq), dim=1)[0]
        return prob.cpu().numpy()
