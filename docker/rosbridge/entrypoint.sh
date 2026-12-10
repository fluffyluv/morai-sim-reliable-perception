#!/usr/bin/env bash
set -eo pipefail
# ROS setup hooks inspect optional unset variables on a fresh installation.
# Apply nounset only after those hooks establish the ROS environment.
source /opt/ros/noetic/setup.bash
source /ws/devel/setup.bash
set -u
exec "$@"
