"""팀 시험장 모델에 ROS 위치·관절 관측을 반영하는 읽기 전용 관전 렌더러."""
import os
import time
from pathlib import Path

import mujoco
import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from PIL import Image, ImageDraw
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from practice import current_layout

from ros2_bridge.tools import val861_scene as scene
from ros2_bridge.tools.cliff_course import GapOrderRuntime
from ros2_bridge.run_g1_ros import (
    ConePermutationRuntime, RoomPermutationRuntime, SoccerMissionReset, _prefixed_root_body,
    set_black_skybox, soften_classic_visuals,
)


def joint_addresses(model, prefix):
    """ROS가 전달하는 관절 이름을 복제 모델의 위치 배열에 연결한다."""
    addresses = {}
    for i in range(model.njnt):
        name = model.joint(i).name
        if name.startswith(prefix) and model.jnt_type[i] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            addresses[name[len(prefix):]] = model.jnt_qposadr[i]
    return addresses


def mark_robot(image, gl, xyz):
    """렌더러의 실제 투영으로 골반 위치에 관전용 표식을 그린다."""
    delta = xyz - gl.pos
    distance = np.dot(delta, gl.forward)
    if distance <= 0:
        return
    scale = image.height * gl.frustum_near / ((gl.frustum_top-gl.frustum_bottom)*distance)
    x = image.width/2 + scale*np.dot(delta, np.cross(gl.forward, gl.up))
    y = image.height/2 - scale*np.dot(delta, gl.up)
    pen = ImageDraw.Draw(image)
    for radius, colour in ((15, '#172622'), (13, '#84ffac')):
        pen.ellipse((x-radius,y-radius,x+radius,y+radius), outline=colour, width=2)
    pen.text((x+17,y-7), 'G1', fill='white', stroke_width=2, stroke_fill='#15211a')


def main():
    """최신 시나리오 배치와 로봇 관측을 함께 상공 화면에 그린다."""
    cache = Path(os.environ["TEAM5_VIEW_CACHE"])
    parent = os.getppid()
    args = scene.parse_args()
    args.no_task_randomization = True
    model, data, _, task = scene.build_combined_model(args)
    gaps = GapOrderRuntime(model, data)
    rooms = RoomPermutationRuntime(model, data, args.layout, scene.resolve_assets_dir(args.assets_dir), task)
    cones = ConePermutationRuntime(model, data)
    ball = SoccerMissionReset(model, data)
    pencil = _prefixed_root_body(model, "editor/panda_task_random_pencil/")
    cup = _prefixed_root_body(model, "editor/school_room7_empty_desk_pencil_cup/")
    displayed = None
    soften_classic_visuals(model)
    set_black_skybox(model)
    model.vis.quality.shadowsize = 512
    width, height = 800, 720
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (14.25,13,.35)
    camera.azimuth, camera.elevation = 0, -90  # 동쪽 M4 방 세 개가 화면 위쪽에 놓인다.
    camera.distance = (31.5 * height / width) / (2*np.tan(np.deg2rad(model.vis.global_.fovy/2)))
    options = mujoco.MjvOption()
    options.geomgroup[3:6] = (0,0,1)
    pelvis = model.body("g1/pelvis").id
    root = model.jnt_qposadr[model.body_jntadr[pelvis]]
    addresses = {p:joint_addresses(model,p) for p in ("g1/","panda/")}
    pose_time = 0.

    def pose(msg):
        """현재 지도 좌표의 골반 자세를 상공 장면의 G1에 반영한다."""
        nonlocal pose_time
        if msg.header.frame_id != "map":
            return
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        data.qpos[root:root+7] = [p.x,p.y,p.z,q.w,q.x,q.y,q.z]
        pose_time = time.monotonic()

    def joints(msg, prefix):
        """로봇의 현재 관절 각도를 표시 모델에 적용한다."""
        for name, value in zip(msg.name,msg.position):
            index = addresses[prefix].get(name.removeprefix(prefix))
            if index is not None:
                data.qpos[index] = value

    rclpy.init()
    node = rclpy.create_node("team5_spectator_top")
    node.create_subscription(PoseWithCovarianceStamped,"/localization/pose",pose,qos_profile_sensor_data)
    node.create_subscription(JointState,"/joint_states",lambda m:joints(m,"g1/"),qos_profile_sensor_data)
    node.create_subscription(JointState,"/panda/joint_states",lambda m:joints(m,"panda/"),qos_profile_sensor_data)
    next_frame = 0.
    with mujoco.Renderer(model,height=height,width=width) as renderer:
        while rclpy.ok() and os.getppid()==parent:
            rclpy.spin_once(node, timeout_sec=.15)
            now = time.monotonic()
            if now < next_frame or now-pose_time > 4:
                continue
            next_frame = now+.4
            if not cache.exists() or time.time()-cache.joinpath("requested").stat().st_mtime > 8:
                continue
            layout = current_layout()
            if layout is None:
                continue
            if layout != displayed:
                gaps.apply(layout.gap_order)
                rooms.apply(layout.room_order)
                cones.apply(layout.cone_order)
                ball.set_home(data, *layout.ball_xy)
                if layout.panda_task:
                    scene.place_panda_task(model, data, task, pencil, cup, **layout.panda_task)
                    rooms.rebase_task_objects((pencil, cup))
                displayed = layout
            mujoco.mj_forward(model,data)
            renderer.update_scene(data,camera=camera,scene_option=options)
            image = Image.fromarray(renderer.render())
            mark_robot(image,renderer.scene.camera[0],data.xpos[pelvis])
            temp = cache / "frame.tmp"
            image.save(temp,format="JPEG",quality=83)
            temp.replace(cache/"overhead.jpg")


if __name__ == "__main__":
    main()
