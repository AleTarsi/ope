"""Start the object pose estimation service (sam6d/scripts/srv_ope.py).

Usage:
    ros2 launch ope ope.launch.py [setup:=<name>]

Services: /pose_estimation, /segment, /ope/load_model, /ope/unload_model
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    setup = DeclareLaunchArgument(
        "setup",
        default_value=os.environ.get("SETUP_NAME", "Default"),
        description="Configuration folder to load from config/<setup>/ (app_params.yaml, cameras.yaml)",
    )

    pose_service = Node(
        package="sam6d",
        executable="srv_ope.py",
        name="pose_service",
        output="screen",
        emulate_tty=True,
        # ope.paths reads the setup from SETUP_NAME
        additional_env={"SETUP_NAME": LaunchConfiguration("setup")},
    )

    return LaunchDescription([setup, pose_service])
