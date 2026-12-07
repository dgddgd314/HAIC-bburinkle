"""11주차 PPO 인사이드 패스 actor를 NumPy로 추론한다."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class KickPolicy:
    """154차원 관측을 학습 당시 순서로 구성해 29개 관절 목표를 계산한다."""

    def __init__(self, path):
        """안전한 배열 형식으로 내보낸 가중치와 기준 동작을 읽는다."""
        with np.load(Path(path), allow_pickle=False) as data:
            self.data = {key: data[key] for key in data.files}
        self.names = self.data['joint_names'].tolist()
        self.fps = float(self.data['fps'].item())
        self.frames = len(self.data['joint_pos'])
        self.last_action = np.zeros(29, np.float32)

    def reset(self):
        """새 발차기 시작 때 이전 action 관측을 초기화한다."""
        self.last_action[:] = 0

    def infer(self, observation):
        """학습 시 정규화와 ELU MLP를 그대로 적용한다."""
        x = (np.asarray(observation, np.float32) - self.data['mean']) / (self.data['std'] + 0.01)
        for i in range(4):
            x = self.data[f'w{i}'] @ x + self.data[f'b{i}']
            if i < 3:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return x

    def step(self, frame, joint_pos, joint_vel, gyro, torso_rotation, alignment):
        """센서 상태와 현재 기준 프레임에서 관절 목표를 추론한다."""
        ref = self.data['torso_quat'][frame]
        reference = alignment * Rotation.from_quat(ref[[1, 2, 3, 0]])
        orientation = (torso_rotation.inv() * reference).as_matrix()[:, :2].reshape(-1)
        obs = np.concatenate((self.data['joint_pos'][frame], self.data['joint_vel'][frame],
                              orientation, gyro, joint_pos - self.data['default_pos'],
                              joint_vel, self.last_action))
        self.last_action = self.infer(obs)
        return self.data['default_pos'] + self.data['action_scale'] * self.last_action
