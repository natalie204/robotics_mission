#!/usr/bin/env bash

set -eo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

source /opt/ros/jazzy/setup.bash

cd "$WORKSPACE"

echo "Building robotics workspace..."

colcon build --symlink-install

echo "Build completed successfully."
echo "Run: source install/setup.bash"
