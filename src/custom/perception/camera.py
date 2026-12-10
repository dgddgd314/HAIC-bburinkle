"""공식 G1 카메라 TF와 설정한 영상의 광학축 사이 회전을 계산한다."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from scipy.spatial.transform import Rotation

from ros2_bridge.tools.sensors import load_sensors


def camera_pitch_correction():
    """센서 설정과 제공 URDF의 고정 카메라 각도 차이를 광학 좌표계에서 보정한다."""
    src = Path(__file__).resolve().parents[2]
    urdf = src / "environment/robots/description/g1_description/g1_sensors.urdf"
    origin = ET.parse(urdf).find("./joint[@name='camera_link_joint']/origin")
    nominal = float(origin.attrib["rpy"].split()[1])
    configured = load_sensors(src / "custom/robot.yaml")["g1"]["camera"]["pitch_deg"]
    return Rotation.from_euler("x", nominal - math.radians(configured)).as_matrix()
