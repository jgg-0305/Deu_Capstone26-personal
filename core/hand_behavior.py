"""인물의 손 주변 영상과 손의 이동을 행동 분류 입력으로 변환한다. 관절과 인물 상자를 기준으로 손 영역과 동작 특징을 맞추어 포즈 특징과
결합한다.
"""
import cv2
import numpy as np
import torch
from torch import nn

PATCH = 16
MOTION = 16
# 한 프레임의 배치는 관절 좌표 34개, 양손 특징 각 8개, 양손의 RGB 영상 순이다.
# 학습 자료 저장과 실시간 추론, 아래 forward의 분할 위치가 이 순서에 의존한다.
INPUT_SIZE = 34 + MOTION + 2 * 3 * PATCH * PATCH
ARCHITECTURE = "hand_fusion_v1"


def encode_context(frame, points, box, pose):
    # 프레임이나 한쪽 손을 잃어도 입력 길이를 유지한다. 관측하지 못한 손의
    # 유효 표시와 영상은 0으로 남아 아래에서 해당 손의 특징을 제외할 수 있다.
    vector = np.zeros(INPUT_SIZE, np.float32)
    vector[:34] = pose
    if frame is None or points is None:
        return vector
    height, width = frame.shape[:2]
    scale = max(float(box[3] - box[1]), 1)
    radius = int(np.clip(scale * .16, 8, 112))
    for side, (wrist, elbow, shoulder, hip) in enumerate(((9, 7, 5, 11), (10, 8, 6, 12))):
        hand = points[wrist]
        if hand[2] < .3 or not (0 <= hand[0] < width and 0 <= hand[1] < height):
            continue
        motion = vector[34 + 8 * side:42 + 8 * side]
        # 각 손의 8개 값은 관측 여부, 코·골반·어깨·팔꿈치까지의 거리, 상자 안의
        # 손목 좌표 두 개와 신뢰도다. 거리와 좌표는 모두 사람 상자 높이로 나눈다.
        motion[0] = 1
        for i, joint in enumerate((0, hip, shoulder, elbow)):
            if points[joint, 2] >= .3:
                motion[i + 1] = min(float(np.linalg.norm(hand[:2] - points[joint, :2])) / scale, 2)
        center = hand[:2].copy()
        if points[elbow, 2] >= .3:
            # 손목에서 손가락 쪽으로 중심을 옮겨 쥔 물건을 포함한다. 팔이 길게 보이는
            # 프레임에서도 이동량을 반경 이내로 제한해 손목이 영역에서 벗어나지 않게 한다.
            direction = hand[:2] - points[elbow, :2]
            center += direction * min(.35, radius / max(1., float(np.linalg.norm(direction))))
        x, y = map(int, center)
        crop = frame[max(0, y-radius):min(height, y+radius), max(0, x-radius):min(width, x+radius)]
        if crop.size and x + radius > 0 and y + radius > 0:
            patch = cv2.resize(crop, (PATCH, PATCH), interpolation=cv2.INTER_AREA)
            start = 34 + MOTION + side * 3 * PATCH * PATCH
            # OpenCV의 BGR을 RGB로 뒤집고 채널 순으로 펼친다. 픽셀을 255로 나누는 단계는 모델에 둔다.
            vector[start:start + 3 * PATCH * PATCH] = patch[:, :, ::-1].transpose(2, 0, 1).reshape(-1)
        motion[5:7] = (hand[:2] - np.asarray(box[:2])) / scale
        motion[7] = hand[2]
    return vector


class HandFusion(nn.Module):
    def __init__(self):
        super().__init__()
        from core.kpt_behavior_classifier import KeypointLSTMv2
        self.pose = KeypointLSTMv2()
        self.image = nn.Sequential(
            nn.Conv2d(3, 12, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(64, 16), nn.ReLU(),
        )
        self.temporal = nn.GRU(2 * 16 + 2 * MOTION, 48, batch_first=True)
        self.residual = nn.Sequential(nn.Dropout(.25), nn.Linear(48, 8))
        # 초기에는 손 분기의 보정값이 모두 0이라 기존 포즈 모델의 출력이 유지된다.
        # 학습하면서 시간에 따른 손의 변화가 행동별 점수에 더해진다.
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x):
        batch = x.size(0)
        timesteps = x.size(1)
        motion = x[..., 34:34 + MOTION]
        valid = motion[..., (0, 8)]
        patch = x[..., 34 + MOTION:].reshape(-1, 3, PATCH, PATCH).float() / 255
        appearance = self.image(patch).reshape(batch, timesteps, 2, 16) * valid.unsqueeze(-1)
        speed = torch.diff(motion, dim=1, prepend=motion[:, :1])
        # 두 시점 모두 같은 손이 보일 때만 차분을 쓴다. 가려졌다 다시 나타난 손의
        # 0에서 실제 좌표로의 변화가 큰 움직임으로 입력되는 것을 막는다.
        pair_valid = valid * torch.cat((valid[:, :1], valid[:, :-1]), 1)
        speed = (speed.reshape(batch, timesteps, 2, 8) * pair_valid.unsqueeze(-1)).flatten(-2)
        _, state = self.temporal(torch.cat((appearance.flatten(-2), motion, speed), -1))
        return self.pose(x[..., :34]) + self.residual(state[-1])
