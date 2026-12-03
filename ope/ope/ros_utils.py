"""Conversions between numpy and ROS 2 messages (requires a ROS 2 environment)."""
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import Image

from ope.utils import H_from_Rt, R_to_quat, quat_to_R


def Rt_to_TransformS(R, t, start_frame="base_link", target_frame="end_effector") -> TransformStamped:
    q = R_to_quat(R)
    msg = TransformStamped()
    msg.transform.translation.x = float(t[0])
    msg.transform.translation.y = float(t[1])
    msg.transform.translation.z = float(t[2])
    msg.transform.rotation.w = float(q[0])
    msg.transform.rotation.x = float(q[1])
    msg.transform.rotation.y = float(q[2])
    msg.transform.rotation.z = float(q[3])
    msg.header.stamp = rclpy.time.Time().to_msg()
    msg.header.frame_id = start_frame
    msg.child_frame_id = target_frame
    return msg

def H_to_TransformS(H, start_frame="base_link", target_frame="end_effector") -> TransformStamped:
    R, t = H[:3, :3], H[:3, 3]
    return Rt_to_TransformS(R, t, start_frame=start_frame, target_frame=target_frame)

def TransformS_to_H(msg: TransformStamped) -> np.ndarray:
    r, tr = msg.transform.rotation, msg.transform.translation
    R = quat_to_R(np.array([r.w, r.x, r.y, r.z]))
    t = np.array([tr.x, tr.y, tr.z])
    return H_from_Rt(R, t)

def img_np_to_ros(img: np.ndarray, encoding="passthrough") -> Image:
    return CvBridge().cv2_to_imgmsg(img, encoding=encoding)

def img_ros_to_np(image_msg: Image, encoding="passthrough") -> np.ndarray:
    return CvBridge().imgmsg_to_cv2(image_msg, desired_encoding=encoding)
