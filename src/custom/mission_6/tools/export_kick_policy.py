"""11주차 checkpoint와 기준 motion을 배포용 NumPy actor로 내보낸다."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch


def main():
    """actor를 내보내고 PyTorch와 NumPy 출력의 수치 일치를 검사한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('motion', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    actor = checkpoint['actor_state_dict']
    with np.load(args.motion, allow_pickle=False) as motion:
        names = motion['joint_names'].tolist()
        arrays = {key: motion[key] for key in ('joint_names', 'joint_pos', 'joint_vel', 'fps')}
        arrays['torso_quat'] = motion['body_quat_w'][:, motion['body_names'].tolist().index('torso_link')]
        arrays['root_quat'] = motion['body_quat_w'][:, 0]
    default = np.zeros(29, np.float32)
    # mjlab 1.2 get_g1_robot_cfg() uses KNEES_BENT_KEYFRAME, not the walking home pose.
    for i, name in enumerate(names):
        for suffix, value in [('hip_pitch_joint', -.312), ('knee_joint', .669),
                              ('ankle_pitch_joint', -.363), ('elbow_joint', .6),
                              ('shoulder_pitch_joint', .2)]:
            if name.endswith(suffix):
                default[i] = value
        if name.endswith('shoulder_roll_joint'):
            default[i] = .2 if name.startswith('left') else -.2
    # Gains and action scales match the bundled G1 29-DoF actuator definitions.
    from ros2_bridge.tools.g1_walk_policy_29dof import JOINTS, KP, KD, ACTION_SCALE
    if names != list(JOINTS):
        raise ValueError('Reference joint order differs from the simulator')
    arrays.update(default_pos=default, kp=KP, kd=KD, action_scale=ACTION_SCALE,
                  mean=actor['obs_normalizer._mean'].numpy().reshape(-1),
                  std=actor['obs_normalizer._std'].numpy().reshape(-1),
                  checkpoint_sha256=np.asarray(hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()))
    for i in range(4):
        arrays[f'w{i}'] = actor[f'mlp.{i * 2}.weight'].numpy()
        arrays[f'b{i}'] = actor[f'mlp.{i * 2}.bias'].numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    from custom.mission_6.kick_policy import KickPolicy
    policy = KickPolicy(args.output)
    rng = np.random.default_rng(42)
    max_error = 0.0
    for obs in rng.normal(size=(20, 154)).astype(np.float32):
        x = (torch.from_numpy(obs) - actor['obs_normalizer._mean']) / (actor['obs_normalizer._std'] + .01)
        for i in range(4):
            x = torch.nn.functional.linear(x, actor[f'mlp.{i*2}.weight'], actor[f'mlp.{i*2}.bias'])
            if i < 3:
                x = torch.nn.functional.elu(x)
        max_error = max(max_error, float(np.max(np.abs(policy.infer(obs) - x.numpy()[0]))))
    if max_error > 2e-4:
        raise AssertionError(f'Export mismatch: {max_error}')
    print(f'Exported {args.output}; actor parity max error={max_error:.8g}')


if __name__ == '__main__':
    main()
