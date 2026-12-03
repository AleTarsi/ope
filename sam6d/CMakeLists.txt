cmake_minimum_required(VERSION 3.10)
project(sam6d)

find_package(ament_cmake REQUIRED)

# The `sam6d` Python package itself is installed by pixi (editable, see pixi.toml);
# this ROS package only provides the service executable for `ros2 run sam6d srv_ope.py`.
install(PROGRAMS
  scripts/srv_ope.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
