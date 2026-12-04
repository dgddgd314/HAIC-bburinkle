"""Offline check of a walking policy in the competition simulator's own model and wrapper.

Model: the simulator's compiled scene (build it once with the jump repo's
haic_tools/build_sim_model.py -> sim_model.mjb).  Control: the TA's G1JointCommandSwitch29DoF
(the exact walking wrapper: command clip, slew, idle hold).  Runs command scripts in the long
corridor x=15.5, y 2.5 -> 20 and reports speed, tilt and falls.

    conda activate haic_bburinkle; cd src
    python custom/walk_train/eval_walk.py --model <sim_model.mjb> --policy <policy.onnx> [--scale 2 1 2]
    python custom/walk_train/eval_walk.py --model <sim_model.mjb> --policy default
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from ros2_bridge.tools.g1_joint_command import G1JointCommandSwitch29DoF  # noqa: E402
from ros2_bridge.run_g1_ros import DEFAULT_POLICY  # noqa: E402

P = "g1/"
# name: (start x, y, yaw deg, [(vx, vy, wz, seconds) in POLICY units, ...])
SCRIPTS = {
    "run_fwd":   (15.5, 2.5, 90, [(1.0, 0, 0, 8.0), (0, 0, 0, 3.0)]),
    "half_fwd":  (15.5, 2.5, 90, [(0.5, 0, 0, 8.0), (0, 0, 0, 3.0)]),
    "back":      (15.5, 12.0, 90, [(-0.5, 0, 0, 5.0), (0, 0, 0, 3.0)]),
    "strafe":    (15.5, 10.0, 0, [(0, 0.5, 0, 4.0), (0, -0.5, 0, 4.0), (0, 0, 0, 2.0)]),
    "spin":      (15.5, 10.0, 90, [(0, 0, 1.0, 5.0), (0, 0, -1.0, 5.0), (0, 0, 0, 2.0)]),
    "arc":       (15.5, 3.0, 90, [(1.0, 0, 0.3, 4.0), (1.0, 0, -0.3, 4.0), (0, 0, 0, 3.0)]),
    "stop_go":   (15.5, 2.5, 90, [(1.0, 0, 0, 2.5), (0, 0, 0, 1.5), (1.0, 0, 0, 2.5), (0, 0, 0, 2.0)]),
}


def run(m, policy, x, y, yaw, segs, scale):
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    root = next(j for j in range(m.njnt)
                if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.joint(j).name.startswith(P))
    qa, da = m.jnt_qposadr[root], m.jnt_dofadr[root]
    sw = G1JointCommandSwitch29DoF(m, d, policy, prefix=P, timeout=0.2)
    sw.reset(pos=(x, y, float(d.qpos[qa + 2])), yaw=math.radians(yaw))
    sw.install()
    pel = m.body(P + "pelvis").id
    out = {"fell": False, "max_tilt": 0.0, "speeds": []}
    try:
        t0 = 1.0
        while d.time < t0:
            mujoco.mj_step(m, d)
        for vx, vy, wz, dur in segs:
            sw.set_command(vx, vy, wz)
            t_end = d.time + dur
            v_hist, w_hist = [], []
            while d.time < t_end:
                mujoco.mj_step(m, d)
                up = d.xmat[pel].reshape(3, 3)[:, 2]
                tilt = math.degrees(math.acos(max(-1.0, min(1.0, up[2]))))
                out["max_tilt"] = max(out["max_tilt"], tilt)
                if d.xpos[pel][2] < 0.30 or tilt > 60:
                    out["fell"] = True
                    return out
                if d.time > t_end - min(2.0, dur / 2):          # steady part of the segment
                    R = d.xmat[pel].reshape(3, 3)
                    v_hist.append(R.T @ d.qvel[da:da + 3])
                    w_hist.append(d.qvel[da + 5])
            v = np.mean(v_hist, axis=0) if v_hist else np.zeros(3)
            out["speeds"].append(((vx * scale[0], vy * scale[1], wz * scale[2]),
                                  (float(v[0]), float(v[1]), float(np.mean(w_hist) if w_hist else 0))))
        out["end"] = d.xpos[pel][:2].copy()
        return out
    finally:
        sw.uninstall()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--policy", required=True, help="ONNX file, or 'default' (the TA's policy)")
    ap.add_argument("--scale", type=float, nargs=3, default=[2.0, 1.0, 2.0],
                    help="real velocity per policy command unit (1 1 1 for the default policy)")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    policy = DEFAULT_POLICY if a.policy == "default" else Path(a.policy)
    scale = (1.0, 1.0, 1.0) if a.policy == "default" else a.scale
    m = mujoco.MjModel.from_binary_path(a.model)
    falls = 0
    for name, (x, y, yaw, segs) in SCRIPTS.items():
        if a.only and name not in a.only:
            continue
        r = run(m, str(policy), x, y, yaw, segs, scale)
        falls += r["fell"]
        segtxt = "  ".join(f"cmd({c[0]:+.1f},{c[1]:+.1f},{c[2]:+.1f})->({v[0]:+.2f},{v[1]:+.2f},{v[2]:+.2f})"
                           for c, v in r["speeds"])
        print(f"{name:9s} {'FELL' if r['fell'] else 'ok  '} tilt<={r['max_tilt']:4.1f}deg  {segtxt}", flush=True)
    print(f"falls: {falls}")


if __name__ == "__main__":
    main()
