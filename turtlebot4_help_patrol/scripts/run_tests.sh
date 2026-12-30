#!/usr/bin/env bash
# Unit tests of the pure-Python parts (projection, labels, incident grid). The ROS pytest
# plugins do not load with this pytest version, hence PYTEST_DISABLE_PLUGIN_AUTOLOAD.
cd "$(dirname "$0")/.." && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=.:$PYTHONPATH python3 -m pytest -q test "$@"
