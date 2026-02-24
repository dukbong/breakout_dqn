#!/usr/bin/env python3
"""
DQN 벽돌깨기 강화학습 프로젝트 — 원시 픽셀 입력 버전
=======================================================
"아무 것도 주지 않고 보상만으로" 학습하는 가장 원시적인 접근입니다.

이전 버전은 사람이 설계한 7차원 특징 벡터(공 위치, 패들 위치 등)를
에이전트에게 '알려줬습니다'. 그건 사실상 답의 힌트를 주는 것이었습니다.

이 버전에서 에이전트가 받는 것은 오직:
  - 84x84 그레이스케일 화면 이미지 4장 (연속 프레임)
  - 행동에 대한 보상 숫자

에이전트는 "공"이 뭔지, "패들"이 뭔지, "벽돌"이 뭔지 모릅니다.
그저 밝기 패턴(픽셀)과 보상의 상관관계를 스스로 발견해야 합니다.
이것이 2015년 DeepMind가 Atari 게임을 정복한 바로 그 접근법입니다.
"""

# =====================================================================
# 섹션 0: 임포트 및 하이퍼파라미터
# =====================================================================
# 강화학습에서 "하이퍼파라미터"란 사람이 미리 정해주는 학습 설정값입니다.
# 에이전트가 스스로 학습하는 "파라미터(가중치)"와 구분됩니다.
# 픽셀 기반 DQN은 특징 벡터 기반보다 훨씬 어렵기 때문에,
# 하이퍼파라미터를 더 신중하게 설정해야 합니다.
# =====================================================================

import random
import math
from collections import deque, namedtuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# matplotlib이 pygame과 충돌하지 않도록 비대화형 백엔드 사용
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import pygame

# --- 게임 환경 설정 ---
SCREEN_WIDTH = 480          # 게임 화면 너비 (픽셀)
SCREEN_HEIGHT = 400         # 게임 화면 높이 (픽셀)
PADDLE_WIDTH = 80           # 패들 너비
PADDLE_HEIGHT = 12          # 패들 높이
PADDLE_SPEED = 8            # 패들 이동 속도 (픽셀/스텝)
BALL_SIZE = 8               # 공 크기 (한 변 길이)
BALL_SPEED = 5              # 공 초기 속도
BRICK_ROWS = 4              # 벽돌 행 수
BRICK_COLS = 8              # 벽돌 열 수
BRICK_WIDTH = 54            # 벽돌 너비
BRICK_HEIGHT = 18           # 벽돌 높이
BRICK_PADDING = 4           # 벽돌 간 간격
BRICK_OFFSET_TOP = 50       # 벽돌 영역 상단 오프셋
BRICK_OFFSET_LEFT = 7       # 벽돌 영역 좌측 오프셋

# --- 픽셀 입력 설정 ---
FRAME_SIZE = 84             # CNN 입력 프레임 크기 (84x84, DeepMind 표준)
NUM_FRAMES = 4              # 스택할 프레임 수 (연속 4장으로 움직임 추론)
FRAME_SKIP = 4              # 프레임 스킵: 한 번의 결정을 N프레임 동안 유지

# --- DQN 하이퍼파라미터 (DeepMind Nature 2015 기준) ---
GAMMA = 0.99                # 할인율
LR = 0.00025                # 학습률 (RMSprop용, DeepMind 원본과 동일)
BATCH_SIZE = 32             # 미니배치 크기
BUFFER_SIZE = 100000        # 리플레이 버퍼 (원본 1M의 축소판, 메모리 타협)
TARGET_UPDATE = 5000        # 타겟 네트워크 업데이트 주기 (학습 스텝 기준)
EPS_START = 1.0             # 탐험율 시작값
EPS_END = 0.1               # 탐험율 최종값 (DeepMind: 10% 랜덤 유지)
EPS_DECAY_FRAMES = 500000   # 탐험율 감소 프레임 수 (원본 1M의 축소판)
MAX_GRAD_NORM = 10.0        # 그래디언트 클리핑 최대 노름

# --- 학습 설정 (프레임 기반, DeepMind 방식) ---
TOTAL_FRAMES = 2_000_000    # 총 학습 프레임 수 (커스텀 환경이므로 50M 불필요)
LEARNING_START = 10000      # 학습 시작 전 랜덤 탐험 프레임 (원본 50K의 축소판)
LEARN_EVERY = 4             # N 에이전트 스텝마다 1회 학습 (DeepMind 원본과 동일)
RENDER_EVERY = 100          # N 에피소드마다 시각화
LOG_EVERY = 20              # N 에피소드마다 콘솔 출력

# --- 색상 (pygame 시각화용) ---
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
RED = (220, 50, 50)
ORANGE = (240, 150, 30)
GREEN = (50, 200, 50)
YELLOW = (240, 220, 40)
BLUE = (50, 100, 220)
DARK_GRAY = (40, 40, 40)
BRICK_COLORS = [RED, ORANGE, YELLOW, GREEN]

# PyTorch 디바이스 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================================
# 섹션 1: BreakoutEnv (게임 환경)
# =====================================================================
# 환경(Environment)은 에이전트가 상호작용하는 세계입니다.
# 이 버전에서 환경은 두 가지 역할을 합니다:
#   1) 게임 물리 시뮬레이션 (공 이동, 충돌 처리 등)
#   2) 화면 렌더링 → 84x84 그레이스케일 이미지로 변환
# 에이전트는 (2)의 이미지만 봅니다. 내부 물리 변수에는 접근 불가.
# =====================================================================

class BreakoutEnv:
    """
    벽돌깨기 게임 환경.

    에이전트는 이 환경의 내부 상태(공 좌표, 속도 등)를 직접 볼 수 없습니다.
    대신 render_frame()이 생성하는 84x84 화면 이미지만 봅니다.
    마치 사람이 모니터 화면만 보고 게임을 하는 것과 동일합니다.
    """

    def __init__(self):
        self.total_bricks = BRICK_ROWS * BRICK_COLS
        self.reset()

    def reset(self):
        """환경을 초기 상태로 되돌린다."""
        self.paddle_x = SCREEN_WIDTH / 2
        self.ball_x = SCREEN_WIDTH / 2
        self.ball_y = SCREEN_HEIGHT / 2
        angle = random.uniform(-math.pi / 4, math.pi / 4)
        self.ball_vx = BALL_SPEED * math.sin(angle)
        self.ball_vy = BALL_SPEED * math.cos(angle)
        self.bricks = [[True] * BRICK_COLS for _ in range(BRICK_ROWS)]
        self.bricks_remaining = self.total_bricks
        self.score = 0
        self.done = False

    def _get_brick_rect(self, row, col):
        """벽돌의 (x, y, width, height) 사각형 좌표를 계산한다."""
        x = BRICK_OFFSET_LEFT + col * (BRICK_WIDTH + BRICK_PADDING)
        y = BRICK_OFFSET_TOP + row * (BRICK_HEIGHT + BRICK_PADDING)
        return (x, y, BRICK_WIDTH, BRICK_HEIGHT)

    def render_frame(self):
        """
        현재 게임 상태를 84x84 그레이스케일 이미지로 렌더링한다.

        이것이 에이전트가 "보는" 전부입니다.
        사람이 화면을 보듯, 에이전트도 오직 이 픽셀 이미지만 봅니다.
        "공"이 뭔지, "패들"이 뭔지 — 아무것도 알려주지 않습니다.
        그저 84x84개의 밝기 값(0~255)일 뿐입니다.
        """
        frame = np.zeros((FRAME_SIZE, FRAME_SIZE), dtype=np.uint8)
        sx = FRAME_SIZE / SCREEN_WIDTH      # x축 스케일 팩터
        sy = FRAME_SIZE / SCREEN_HEIGHT     # y축 스케일 팩터

        # 벽돌 그리기 (밝은 회색)
        for row in range(BRICK_ROWS):
            for col in range(BRICK_COLS):
                if self.bricks[row][col]:
                    bx, by, bw, bh = self._get_brick_rect(row, col)
                    y1 = max(0, int(by * sy))
                    y2 = min(FRAME_SIZE, int((by + bh) * sy))
                    x1 = max(0, int(bx * sx))
                    x2 = min(FRAME_SIZE, int((bx + bw) * sx))
                    frame[y1:y2, x1:x2] = 180

        # 패들 그리기 (흰색)
        paddle_left = self.paddle_x - PADDLE_WIDTH / 2
        py1 = max(0, int((SCREEN_HEIGHT - 30) * sy))
        py2 = min(FRAME_SIZE, int((SCREEN_HEIGHT - 30 + PADDLE_HEIGHT) * sy))
        px1 = max(0, int(paddle_left * sx))
        px2 = min(FRAME_SIZE, int((paddle_left + PADDLE_WIDTH) * sx))
        frame[py1:py2, px1:px2] = 255

        # 공 그리기 (흰색, 최소 3x3 보장)
        by1 = max(0, int(self.ball_y * sy))
        by2 = min(FRAME_SIZE, int((self.ball_y + BALL_SIZE) * sy))
        bx1 = max(0, int(self.ball_x * sx))
        bx2 = min(FRAME_SIZE, int((self.ball_x + BALL_SIZE) * sx))
        # 84x84에서 공이 너무 작으면 보이지 않으므로 최소 크기 보장
        if by2 - by1 < 3:
            by2 = min(FRAME_SIZE, by1 + 3)
        if bx2 - bx1 < 3:
            bx2 = min(FRAME_SIZE, bx1 + 3)
        frame[by1:by2, bx1:bx2] = 255

        return frame

    def step(self, action):
        """
        에이전트의 행동을 받아 환경을 한 물리 스텝 진행한다.

        행동(action): 0=왼쪽, 1=정지, 2=오른쪽
        반환: (보상, 종료여부, 정보딕셔너리)

        주의: 이전 버전과 달리 '상태'를 반환하지 않습니다.
        상태(픽셀 이미지)는 FrameStack이 render_frame()으로 별도 생성합니다.
        """
        if self.done:
            return 0, True, {}

        reward = 0

        # --- 패들 이동 ---
        if action == 0:
            self.paddle_x -= PADDLE_SPEED
        elif action == 2:
            self.paddle_x += PADDLE_SPEED

        half_paddle = PADDLE_WIDTH / 2
        self.paddle_x = max(half_paddle, min(SCREEN_WIDTH - half_paddle, self.paddle_x))

        # --- 공 이동 ---
        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy

        # --- 벽 충돌 ---
        if self.ball_x <= 0:
            self.ball_x = 0
            self.ball_vx = abs(self.ball_vx)
        elif self.ball_x >= SCREEN_WIDTH - BALL_SIZE:
            self.ball_x = SCREEN_WIDTH - BALL_SIZE
            self.ball_vx = -abs(self.ball_vx)
        if self.ball_y <= 0:
            self.ball_y = 0
            self.ball_vy = abs(self.ball_vy)

        # --- 패들 충돌 ---
        paddle_top = SCREEN_HEIGHT - 30
        paddle_left = self.paddle_x - half_paddle
        paddle_right = self.paddle_x + half_paddle

        if (self.ball_vy > 0 and
            self.ball_y + BALL_SIZE >= paddle_top and
            self.ball_y + BALL_SIZE <= paddle_top + PADDLE_HEIGHT + abs(self.ball_vy) and
            self.ball_x + BALL_SIZE >= paddle_left and
            self.ball_x <= paddle_right):

            hit_pos = (self.ball_x + BALL_SIZE / 2 - self.paddle_x) / half_paddle
            angle = hit_pos * (math.pi / 3)
            speed = math.sqrt(self.ball_vx ** 2 + self.ball_vy ** 2)
            self.ball_vx = speed * math.sin(angle)
            self.ball_vy = -speed * math.cos(angle)

            # 공이 수평으로 무한 반복하는 것을 방지
            if abs(self.ball_vy) < 2:
                self.ball_vy = -2.0 if self.ball_vy < 0 else 2.0

            self.ball_y = paddle_top - BALL_SIZE

        # --- 벽돌 충돌 ---
        for row in range(BRICK_ROWS):
            for col in range(BRICK_COLS):
                if not self.bricks[row][col]:
                    continue
                bx, by, bw, bh = self._get_brick_rect(row, col)
                if (self.ball_x + BALL_SIZE > bx and
                    self.ball_x < bx + bw and
                    self.ball_y + BALL_SIZE > by and
                    self.ball_y < by + bh):

                    self.bricks[row][col] = False
                    self.bricks_remaining -= 1
                    self.score += 1
                    reward = 1  # 클리핑된 보상 (DeepMind: 모든 양수 보상 → +1)

                    ball_cx = self.ball_x + BALL_SIZE / 2
                    ball_cy = self.ball_y + BALL_SIZE / 2
                    brick_cx = bx + bw / 2
                    brick_cy = by + bh / 2
                    dx = abs(ball_cx - brick_cx) / bw
                    dy = abs(ball_cy - brick_cy) / bh
                    if dx > dy:
                        self.ball_vx = -self.ball_vx
                    else:
                        self.ball_vy = -self.ball_vy
                    break
            else:
                continue
            break

        # --- 전체 클리어 ---
        if self.bricks_remaining == 0:
            self.done = True
            return reward, True, {"cleared": True}

        # --- 공 바닥 탈락 ---
        if self.ball_y >= SCREEN_HEIGHT:
            self.done = True
            return 0, True, {"cleared": False}

        return reward, False, {}


# =====================================================================
# 섹션 2: FrameStack (프레임 스태킹 래퍼)
# =====================================================================
# 단일 이미지(사진 한 장)에는 "움직임" 정보가 없습니다.
# 사진 한 장만 보면 공이 어느 방향으로 가는지 알 수 없습니다.
#
# 해결책: 연속 4프레임을 겹쳐서 에이전트에게 보여줍니다.
# 그러면 에이전트는 프레임 간 차이로 속도와 방향을 스스로 추론합니다.
# 이것은 DeepMind이 사용한 표준 기법입니다.
#
# 추가로 "프레임 스킵"도 적용합니다:
# 에이전트가 한 번 결정하면, 그 행동을 4프레임 동안 반복합니다.
# 사람도 1/60초마다 새 결정을 내리지 않듯이,
# 에이전트도 약간의 간격을 두고 결정합니다. 이것이 학습 효율을 높입니다.
# =====================================================================

class FrameStack:
    """
    프레임 스태킹 + 프레임 스킵 래퍼.

    BreakoutEnv 위에 올라가서:
      - 행동을 FRAME_SKIP(4)프레임 동안 반복 실행
      - 최근 NUM_FRAMES(4)개 프레임을 쌓아서 상태로 반환

    최종 상태 shape: (4, 84, 84) — 4장의 84x84 그레이스케일 이미지
    """

    def __init__(self, env):
        self.env = env
        self.frames = deque(maxlen=NUM_FRAMES)

    def reset(self):
        """환경 초기화 + 초기 프레임으로 스택 채우기."""
        self.env.reset()
        frame = self.env.render_frame()
        # 처음에는 같은 프레임 4장으로 채움 (아직 움직임이 없으므로)
        for _ in range(NUM_FRAMES):
            self.frames.append(frame)
        return self._get_state()

    def step(self, action):
        """
        행동을 FRAME_SKIP프레임 동안 반복하고, 스택된 상태를 반환한다.

        보상은 스킵된 프레임들의 합산입니다.
        중간에 게임이 끝나면 즉시 중단합니다.
        """
        total_reward = 0
        done = False
        info = {}
        for _ in range(FRAME_SKIP):
            reward, done, info = self.env.step(action)
            total_reward += reward
            if done:
                break
        self.frames.append(self.env.render_frame())
        return self._get_state(), total_reward, done, info

    def _get_state(self):
        """스택된 프레임을 numpy 배열로 반환한다. shape: (4, 84, 84), dtype: uint8"""
        return np.array(self.frames, dtype=np.uint8)


# =====================================================================
# 섹션 3: DQN (CNN 신경망)
# =====================================================================
# "Q-Learning"은 각 (상태, 행동) 쌍의 가치(Q값)를 학습하는 알고리즘입니다.
# Q(s, a) = "상태 s에서 행동 a를 선택했을 때 앞으로 받을 총 보상의 기댓값"
#
# 이전 버전은 7개 숫자를 입력받는 단순 MLP(다층 퍼셉트론)를 사용했습니다.
# 하지만 이제 입력이 84x84x4 이미지이므로 CNN(합성곱 신경망)이 필요합니다.
#
# CNN은 이미지에서 특징을 자동으로 추출합니다:
#   - 초기 층: 엣지, 밝기 변화 같은 저수준 패턴 감지
#   - 중간 층: 공, 패들, 벽돌 같은 물체 형태 인식
#   - 최종 층: "공이 왼쪽으로 가고 패들이 오른쪽에 있다" 같은 고수준 이해
#
# 이 모든 것을 에이전트가 보상만으로 스스로 배웁니다. 아무도 가르치지 않습니다.
#
# 아키텍처: DeepMind Nature 논문(2015)과 동일
#   입력(4x84x84) → Conv(32,8,4) → Conv(64,4,2) → Conv(64,3,1)
#   → Flatten → FC(512) → 출력(3)
# =====================================================================

class DQN(nn.Module):
    """
    Deep Q-Network (CNN 버전).

    84x84 그레이스케일 이미지 4장을 입력받아
    각 행동(왼쪽/정지/오른쪽)의 Q값을 출력합니다.

    사람이 설계한 특징 없이, 원시 픽셀에서 직접 Q값을 학습합니다.
    """

    def __init__(self, num_frames=NUM_FRAMES, num_actions=3):
        super().__init__()

        # 합성곱 층: 이미지에서 시각적 특징을 추출
        self.conv = nn.Sequential(
            # 입력: (batch, 4, 84, 84)
            nn.Conv2d(num_frames, 32, kernel_size=8, stride=4),  # → (batch, 32, 20, 20)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),          # → (batch, 64, 9, 9)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),          # → (batch, 64, 7, 7)
            nn.ReLU(),
        )

        # 합성곱 출력 크기를 자동 계산 (매직 넘버 방지)
        dummy = torch.zeros(1, num_frames, FRAME_SIZE, FRAME_SIZE)
        conv_out_size = self.conv(dummy).view(1, -1).size(1)  # = 64 * 7 * 7 = 3136

        # 완전연결 층: 시각적 특징 → Q값
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions),
        )

    def forward(self, x):
        """
        순전파.
        x: (batch, 4, 84, 84) 범위 0~1의 float 텐서
        반환: (batch, 3) 각 행동의 Q값
        """
        x = self.conv(x)
        x = x.view(x.size(0), -1)  # flatten
        return self.fc(x)


# =====================================================================
# 섹션 4: ReplayBuffer (경험 저장소)
# =====================================================================
# Experience Replay는 DQN의 핵심 기법입니다.
# 경험을 버퍼에 저장한 뒤 무작위로 꺼내 학습하면:
#   1) 데이터 상관관계가 깨져서 학습이 안정적
#   2) 하나의 경험을 여러 번 재사용하여 효율적
#
# 픽셀 기반에서는 메모리가 중요합니다:
#   상태 하나 = 4 x 84 x 84 = 28,224 바이트 (uint8)
#   100,000개 경험 ≈ 5GB (state + next_state)
# 그래서 uint8로 저장하고, 학습할 때만 float32로 변환합니다.
# =====================================================================

Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """
    경험 리플레이 버퍼 (픽셀 데이터용).

    상태를 uint8(0~255)로 저장하여 메모리를 절약합니다.
    학습 시 float32(0~1)로 변환하여 신경망에 입력합니다.
    """

    def __init__(self, capacity=BUFFER_SIZE):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """경험을 uint8로 저장한다."""
        self.buffer.append(Experience(
            state.astype(np.uint8),
            action,
            reward,
            next_state.astype(np.uint8),
            done,
        ))

    def sample(self, batch_size=BATCH_SIZE):
        """무작위 미니배치를 추출하고, 텐서로 변환한다."""
        batch = random.sample(self.buffer, batch_size)

        # uint8(0~255) → float32(0~1)로 정규화
        # CNN은 0~1 범위의 입력에서 가장 잘 학습합니다
        states = torch.FloatTensor(
            np.array([e.state for e in batch])
        ).to(device) / 255.0

        actions = torch.LongTensor([e.action for e in batch]).to(device)
        rewards = torch.FloatTensor([e.reward for e in batch]).to(device)

        next_states = torch.FloatTensor(
            np.array([e.next_state for e in batch])
        ).to(device) / 255.0

        dones = torch.FloatTensor([e.done for e in batch]).to(device)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


# =====================================================================
# 섹션 5: DQNAgent (에이전트)
# =====================================================================
# 에이전트의 핵심 동작은 이전 버전과 동일합니다:
#   1) epsilon-greedy 행동 선택
#   2) 경험 저장
#   3) 미니배치 학습
#   4) 타겟 네트워크 업데이트
#
# 달라진 점 (DeepMind Nature 2015 충실 구현):
#   - 상태가 (4,84,84) 이미지 → uint8→float32 변환 + 정규화 필요
#   - RMSprop 옵티마이저, Huber Loss (SmoothL1Loss) 사용
#   - 매 4 에이전트 스텝마다 1회 학습 (train 루프에서 제어)
#   - 학습 시작 전 랜덤 탐험으로 버퍼 채움 (train 루프에서 제어)
# =====================================================================

class DQNAgent:
    """
    DQN 에이전트 (CNN 기반).

    두 개의 CNN(policy_net, target_net)을 사용합니다:
      - policy_net: 매 스텝 학습되는 "현재" Q함수
      - target_net: 주기적으로 policy_net을 복사한 "안정적인" Q함수
    """

    def __init__(self):
        self.policy_net = DQN().to(device)
        self.target_net = DQN().to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # DeepMind Nature 2015: RMSprop(lr=0.00025, decay=0.95, eps=0.01)
        self.optimizer = optim.RMSprop(
            self.policy_net.parameters(), lr=LR, alpha=0.95, eps=0.01
        )
        # DeepMind Nature 2015: Huber Loss (에러 클리핑 [-1,1] 효과)
        self.loss_fn = nn.SmoothL1Loss()
        self.buffer = ReplayBuffer()

        self.learn_steps = 0  # 실제 학습 횟수 (타겟 업데이트 기준)

    def select_action(self, state, epsilon):
        """
        Epsilon-greedy 행동 선택.

        state: (4, 84, 84) uint8 numpy 배열
        → uint8을 float32로 변환하고 0~1로 정규화하여 CNN에 입력
        """
        if random.random() < epsilon:
            return random.randint(0, 2)
        else:
            with torch.no_grad():
                # (4, 84, 84) → (1, 4, 84, 84) float32, 0~1
                state_t = torch.FloatTensor(state).unsqueeze(0).to(device) / 255.0
                q_values = self.policy_net(state_t)
                return q_values.argmax(dim=1).item()

    def get_epsilon(self, total_frames):
        """현재 프레임 수에 따른 epsilon (선형 감소, DeepMind 방식)."""
        return EPS_START - (EPS_START - EPS_END) * min(1.0, total_frames / EPS_DECAY_FRAMES)

    def learn(self):
        """
        미니배치 학습.

        DQN 핵심 수식:
          Q_target = r + γ * max_a' Q_target(s', a')
          Loss = (Q_policy(s, a) - Q_target)²

        이 수식은 상태가 7차원 벡터이든 84x84 이미지이든 동일합니다.
        바뀐 것은 Q함수를 표현하는 신경망 구조(MLP → CNN)뿐입니다.
        """
        if len(self.buffer) < BATCH_SIZE:
            return

        states, actions, rewards, next_states, dones = self.buffer.sample()

        # 현재 Q값
        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # 타겟 Q값
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(dim=1)[0]
            # Q_target = r + γ * max Q(s', a')   (종료 시 미래 보상 = 0)
            q_targets = rewards + GAMMA * next_q_values * (1 - dones)

        loss = self.loss_fn(q_values, q_targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), MAX_GRAD_NORM)
        self.optimizer.step()

        self.learn_steps += 1

        # 타겟 네트워크 Hard Update (매 TARGET_UPDATE 학습 스텝마다)
        if self.learn_steps % TARGET_UPDATE == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())


# =====================================================================
# 섹션 6: GameRenderer + plot (시각화)
# =====================================================================
# pygame으로 실제 게임 화면을 표시합니다 (사람이 보기 위한 것).
# 에이전트는 이 화면이 아니라 84x84 프레임을 봅니다.
# =====================================================================

class GameRenderer:
    """pygame 게임 렌더러. 에이전트의 플레이를 사람이 시각적으로 확인."""

    def __init__(self):
        self.screen = None
        self.font = None
        self.clock = None
        self._initialized = False

    def _ensure_init(self):
        if not self._initialized:
            pygame.init()
            self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT + 40))
            pygame.display.set_caption("DQN Breakout (Raw Pixels) - 원시 픽셀 학습")
            self.font = pygame.font.SysFont(None, 24)
            self.clock = pygame.time.Clock()
            self._initialized = True

    def render(self, env, episode, epsilon):
        """게임 상태를 화면에 그린다."""
        self._ensure_init()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return False

        self.screen.fill(BLACK)

        # 벽돌
        for row in range(BRICK_ROWS):
            for col in range(BRICK_COLS):
                if env.bricks[row][col]:
                    bx, by, bw, bh = env._get_brick_rect(row, col)
                    color = BRICK_COLORS[row % len(BRICK_COLORS)]
                    pygame.draw.rect(self.screen, color, (bx, by, bw, bh))
                    pygame.draw.rect(self.screen, WHITE, (bx, by, bw, bh), 1)

        # 패들
        paddle_left = env.paddle_x - PADDLE_WIDTH / 2
        paddle_top = SCREEN_HEIGHT - 30
        pygame.draw.rect(self.screen, BLUE, (paddle_left, paddle_top, PADDLE_WIDTH, PADDLE_HEIGHT))

        # 공
        pygame.draw.rect(self.screen, WHITE, (env.ball_x, env.ball_y, BALL_SIZE, BALL_SIZE))

        # 정보 패널
        info_y = SCREEN_HEIGHT + 5
        pygame.draw.rect(self.screen, DARK_GRAY, (0, SCREEN_HEIGHT, SCREEN_WIDTH, 40))

        ep_text = self.font.render(f"Episode: {episode}", True, WHITE)
        score_text = self.font.render(f"Score: {env.score}", True, GREEN)
        eps_text = self.font.render(f"Eps: {epsilon:.3f}", True, YELLOW)
        mode_text = self.font.render("CNN+Pixels", True, RED)

        self.screen.blit(ep_text, (10, info_y))
        self.screen.blit(score_text, (140, info_y))
        self.screen.blit(eps_text, (260, info_y))
        self.screen.blit(mode_text, (380, info_y))

        pygame.display.flip()
        self.clock.tick(60)
        return True

    def close(self):
        if self._initialized:
            pygame.quit()
            self._initialized = False


def plot_training_progress(rewards, avg_window=20, filename="training_progress.png"):
    """학습 진행 그래프를 이미지로 저장한다."""
    fig, ax = plt.subplots(figsize=(12, 6))

    episodes = range(1, len(rewards) + 1)
    ax.plot(episodes, rewards, alpha=0.3, color='blue', linewidth=0.8, label='에피소드 보상')

    if len(rewards) >= avg_window:
        avg_rewards = []
        for i in range(len(rewards)):
            start = max(0, i - avg_window + 1)
            avg_rewards.append(np.mean(rewards[start:i + 1]))
        ax.plot(episodes, avg_rewards, color='red', linewidth=2, label=f'이동 평균 ({avg_window})')

    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Total Reward', fontsize=12)
    ax.set_title('DQN Breakout (Raw Pixels) - Training Progress', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close(fig)
    print(f"\n[저장] 학습 그래프 → {filename}")


# =====================================================================
# 섹션 7: train() (학습 루프)
# =====================================================================
# DeepMind Nature 2015 방식의 프레임 기반 학습 루프:
#   - 에피소드가 아닌 총 프레임 수로 학습 진행 관리
#   - 초반 LEARNING_START 프레임 동안은 랜덤 탐험만 수행 (버퍼 채우기)
#   - 매 LEARN_EVERY 에이전트 스텝마다 1회 미니배치 학습
#   - 보상은 오직 벽돌 파괴 시 +1 (클리핑), 커스텀 보상 없음
# =====================================================================

def train():
    """DQN 에이전트를 학습시킨다 (원시 픽셀 입력, 프레임 기반 루프)."""
    env = BreakoutEnv()
    frame_stack = FrameStack(env)
    agent = DQNAgent()
    renderer = GameRenderer()

    all_rewards = []
    best_reward = float('-inf')
    total_frames = 0
    agent_steps = 0
    episode = 0

    print("=" * 65)
    print("  DQN 벽돌깨기 — DeepMind Nature 2015 충실 구현")
    print(f"  입력: {NUM_FRAMES}x{FRAME_SIZE}x{FRAME_SIZE} 그레이스케일")
    print(f"  신경망: CNN (DeepMind Architecture)")
    print(f"  총 프레임: {TOTAL_FRAMES:,} | 프레임스킵: {FRAME_SKIP} | 디바이스: {device}")
    print(f"  보상: 벽돌 파괴 시 +1 (클리핑), 그 외 0 (커스텀 보상 없음)")
    print(f"  학습 시작: {LEARNING_START:,}프레임 이후 | 학습 주기: 매 {LEARN_EVERY}스텝")
    print("=" * 65)
    print("  에이전트는 84x84 화면 이미지만 봅니다.")
    print("  공, 패들, 벽돌의 개념을 전혀 모르는 상태에서 시작합니다.")
    print("  '공을 놓치면 안 된다'는 것조차 스스로 발견해야 합니다.")
    print("=" * 65)

    while total_frames < TOTAL_FRAMES:
        state = frame_stack.reset()
        episode_reward = 0
        episode += 1
        should_render = (episode % RENDER_EVERY == 0)

        while True:
            epsilon = agent.get_epsilon(total_frames)

            # 1) 행동 선택 (학습 시작 전에는 완전 랜덤)
            if total_frames < LEARNING_START:
                action = random.randint(0, 2)
            else:
                action = agent.select_action(state, epsilon)

            # 2) 환경에 행동 적용 (FRAME_SKIP만큼 반복)
            next_state, reward, done, info = frame_stack.step(action)
            episode_reward += reward
            total_frames += FRAME_SKIP
            agent_steps += 1

            # 3) 경험 저장 (uint8로)
            agent.buffer.push(state, action, reward, next_state, done)

            # 4) 신경망 학습 (시작 지연 + 매 LEARN_EVERY 스텝마다)
            if total_frames >= LEARNING_START and agent_steps % LEARN_EVERY == 0:
                agent.learn()

            # 시각화 (실제 게임 화면, 사람이 보기 위한 것)
            if should_render:
                keep = renderer.render(env, episode, epsilon)
                if not keep:
                    renderer = GameRenderer()
                    should_render = False

            state = next_state

            if done:
                break

        all_rewards.append(episode_reward)
        best_reward = max(best_reward, episode_reward)

        # 콘솔 로그
        if episode % LOG_EVERY == 0:
            recent = all_rewards[-LOG_EVERY:]
            avg_reward = np.mean(recent)
            mem_mb = len(agent.buffer) * 2 * NUM_FRAMES * FRAME_SIZE * FRAME_SIZE / (1024 * 1024)
            learning_status = "학습 중" if total_frames >= LEARNING_START else "탐험 중"
            print(
                f"[에피소드 {episode:>5d} | 프레임 {total_frames:>8,d}/{TOTAL_FRAMES:,}] "
                f"평균보상: {avg_reward:>5.1f} | "
                f"최고: {best_reward:>5.1f} | "
                f"eps: {epsilon:.3f} | "
                f"버퍼: {len(agent.buffer):>6d} (~{mem_mb:.0f}MB) | "
                f"{learning_status}"
            )

    renderer.close()
    print("\n" + "=" * 65)
    print("  학습 완료!")
    print(f"  총 프레임: {total_frames:,} | 총 에피소드: {episode}")
    print(f"  최종 평균보상 (마지막 {LOG_EVERY}): {np.mean(all_rewards[-LOG_EVERY:]):.1f}")
    print(f"  최고 보상: {best_reward:.1f}")
    print("=" * 65)

    plot_training_progress(all_rewards)

    return agent, all_rewards


# =====================================================================
# 섹션 8: main + demo (실행부)
# =====================================================================

def demo(agent, num_games=3):
    """학습된 에이전트의 플레이를 시연한다 (epsilon=0, 순수 활용)."""
    env = BreakoutEnv()
    frame_stack = FrameStack(env)
    renderer = GameRenderer()

    print("\n" + "=" * 65)
    print("  데모 모드: 학습된 에이전트 시연 (원시 픽셀 입력)")
    print("  에이전트는 84x84 화면 이미지만 보고 행동합니다.")
    print("  (창을 닫으면 종료)")
    print("=" * 65)

    for game in range(1, num_games + 1):
        state = frame_stack.reset()
        total_reward = 0
        steps = 0

        while not env.done and steps < 5000:
            action = agent.select_action(state, epsilon=0)
            state, reward, done, info = frame_stack.step(action)
            total_reward += reward
            steps += 1

            keep = renderer.render(env, f"Demo {game}/{num_games}", 0.0)
            if not keep:
                renderer.close()
                return

        cleared = info.get("cleared", False)
        status = "클리어!" if cleared else "게임오버"
        print(f"  게임 {game}: {status} | 점수: {env.score} | 보상: {total_reward:.1f} | 스텝: {steps}")
        pygame.time.wait(1000)

    renderer.close()
    print("\n데모 종료.")


def main():
    """메인 실행 함수."""
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    agent, rewards = train()
    demo(agent)


if __name__ == "__main__":
    main()
