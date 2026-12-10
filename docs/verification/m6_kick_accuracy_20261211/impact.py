"""Measure horizontal ball speed after first G1 contact in an isolated MuJoCo world.

Run from a candidate checkout's src directory with its simulation environment.
This offline diagnostic reproduces nominal controller timing and prescribed stance.
It does not communicate with ROS or participate in referee trials.
"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from custom.mission_6.timed_kick_policy import KickPolicy
from ros2_bridge import run_g1_ros as sim
from ros2_bridge.tools.g1_joint_command import G1JointCommandSwitch29DoF


def run_trials(control):
    """Use each deployed stance and the same five ball placement perturbations."""
    m, d = control.model, control.data
    soccer = sim.SoccerMissionReset(m, d)
    soccer.set_friction((0.62, 0.02, 0.01))
    root = control.walk.root_qadr
    origin = d.qpos[root:root+3].copy()
    initial_q = d.qpos.copy()
    args = [(0, 0), (0.02, 0), (-0.02, 0), (0, 0.02), (0, -0.02)]
    rows = []
    models = Path('custom/models')
    gyro_id = m.sensor('g1/imu_ang_vel').id
    gyro_adr = m.sensor_adr[gyro_id]
    robot_geoms = {i for i in range(m.ngeom) if (m.body(m.geom_bodyid[i]).name or '').startswith('g1/')}
    for name, filename in [('old', 'inside_pass_actor.npz'), ('new', 'kick_speed_v5b_2000.npz')]:
        pol = KickPolicy(models/filename)
        info = pol.data
        indices = [control.index[n] for n in pol.names]
        qa, va = control.walk.qadr[indices], control.walk.dadr[indices]
        forward, right, yaw_off = ((float(info['stance_fwd']),float(info['stance_right']),float(info['goal_offset']))
                                    if pol.has_speed else (0.35, 0.06, -0.55))
        yaw = -math.pi/2 + yaw_off
        c, s = math.cos(yaw), math.sin(yaw)
        for df, dr in args:
            control.release()
            mujoco.mj_resetData(m, d)
            d.qpos[:] = initial_q
            origin[:2] = [9.25 - forward*c - right*s, 7.0 - forward*s + right*c]
            control.reset(pos=origin, yaw=yaw)
            soccer.set_home(d, 9.25 + df*c + dr*s, 7.0 + df*s - dr*c)
            for _ in range(round(1.0/m.opt.timestep)):
                control.control(m, d)
                mujoco.mj_step(m, d)
            control.set_gains(pol.names, info['kp'], info['kd'])
            pol.reset()
            q_start = d.qpos[qa].copy()
            root_rot = Rotation.from_quat(d.qpos[root+3:root+7][[1,2,3,0]])
            ref = Rotation.from_quat(info['root_quat'][0,[1,2,3,0]])
            align = Rotation.from_euler('z',root_rot.as_euler('xyz')[2]-ref.as_euler('xyz')[2])
            prep = 0 if pol.has_speed else round(0.4*pol.fps)
            step_count = round(1.0/(pol.fps*m.opt.timestep))
            peak, first, elapsed = 0., None, 0.
            ball_start = d.qpos[soccer.ball_qadr:soccer.ball_qadr+2].copy()
            for tick in range(prep+pol.frames+10):
                if tick < prep:
                    target = q_start+(info['joint_pos'][0]-q_start)*tick/prep
                elif tick < prep+pol.frames:
                    q = d.qpos[qa].copy()
                    rot = Rotation.from_quat(d.qpos[root+3:root+7][[1,2,3,0]])
                    torso = rot * Rotation.from_euler('ZXY', q[12:15])
                    target = pol.step(tick-prep,q,d.qvel[va],d.sensordata[gyro_adr:gyro_adr+3],torso,align,speed=8.0)
                else:
                    target = None
                if target is not None:
                    control.command(pol.names,target)
                for _ in range(step_count):
                    control.control(m, d)
                    mujoco.mj_step(m, d)
                    elapsed += m.opt.timestep
                    if first is None:
                        for ct in d.contact:
                            if ((ct.geom1 == soccer.ball_geom and ct.geom2 in robot_geoms) or
                                (ct.geom2 == soccer.ball_geom and ct.geom1 in robot_geoms)):
                                first = elapsed
                                break
                    if first is not None and elapsed <= first+0.12:
                        peak = max(peak,float(np.linalg.norm(d.qvel[soccer.ball_dadr:soccer.ball_dadr+2])))
                if first is not None and elapsed > first+0.12:
                    break
            rows.append(dict(policy=name,forward_error_m=df,right_error_m=dr,first_contact_s=first,
                             peak_horizontal_mps=round(peak,4),ball_start_xy=ball_start.tolist()))
    Path(sys.argv[1]).write_text(json.dumps(rows,indent=2)+'\n')
    raise SystemExit(0)


if __name__ == '__main__':
    # Capture the assembled scene before ROS or the renderer starts.
    G1JointCommandSwitch29DoF.install = run_trials
    sim.main(['--no-view','--pos','9.25','7','0','--policy','custom/models/walk_fast.onnx',
              '--sensors','custom/robot.yaml','--shadow-size','2048'])
