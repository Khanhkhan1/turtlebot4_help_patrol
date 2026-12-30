#!/usr/bin/env bash
# Builds gz_pose_server (optional: moves Gazebo models ~10x faster than the `ign service` CLI)
# against Ignition Transport 11 / Msgs 8: Linux from the system (pkg-config), macOS from the conda env.
set -e
cd "$(dirname "$0")"
if [ -n "$CONDA_PREFIX" ] && [ "$(uname)" = Darwin ]; then
  P=$CONDA_PREFIX
  clang++ -std=c++17 -O2 gz_pose_server.cc -o gz_pose_server \
    -I$P/include/ignition/transport11 -I$P/include/ignition/msgs8 -I$P/include/ignition/math6 -I$P/include \
    -L$P/lib -Wl,-rpath,$P/lib -lignition-transport11 -lignition-msgs8 -lprotobuf
else
  g++ -std=c++17 -O2 gz_pose_server.cc -o gz_pose_server \
    $(pkg-config --cflags --libs ignition-transport11 ignition-msgs8 ignition-math6)
fi
echo "built $(pwd)/gz_pose_server"
