# Cooperative Robotics Project

Damascus University
Faculty of Information Technology Engineering
Artificial Intelligence Department
Academic Year 2026-2027

## Overview

A cooperative two-robot system implemented using
Webots, ROS 2 Jazzy and Python.

Robot 1 reads an eight-color matrix, picks colored
cubes in order, and delivers them to their assigned
target zones.

Robot 2 transfers cubes across the central platform.

Robot 1 must not cross the center line while
carrying a cube.

## Environment

- Windows 11
- WSL2
- Ubuntu 24.04 LTS
- ROS 2 Jazzy
- Webots R2025a
- Python 3.12
- Webots ROS 2 2025.0.0

## Build

    source /opt/ros/jazzy/setup.bash
    colcon build --symlink-install
    source install/setup.bash

## Project Packages

- robotics_interfaces
- robotics_simulation
- robotics_perception
- robotics_control
- robotics_mission
- robotics_bringup

## Development Status

- F00: Environment Verification - Passed
- F01: Project Initialization - In Progress
- F02: Environment Construction - Pending
