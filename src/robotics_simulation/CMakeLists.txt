cmake_minimum_required(VERSION 3.8)
project(robotics_simulation)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY worlds protos urdf launch config
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
