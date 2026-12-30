import os
from glob import glob

from setuptools import setup

package_name = "turtlebot4_help_patrol"


def tree(src):
    """data_files entries for every file under src (keeps sub-directories)."""
    out = {}
    for path in glob(os.path.join(src, "**", "*"), recursive=True):
        if os.path.isfile(path):
            out.setdefault(os.path.join("share", package_name, os.path.dirname(path)), []).append(path)
    return list(out.items())


setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ] + tree("launch") + tree("config") + tree("worlds") + tree("models") + tree("maps") + tree("scenarios") + tree("rviz") + tree("weights"),
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Khanhkhan1",
    maintainer_email="khanh20022810@gmail.com",
    description="TurtleBot 4 help patrol: people on the floor, gestures, alerts (sim + real robot)",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "people_perception = turtlebot4_help_patrol.people_perception:main",
            "people_tracker = turtlebot4_help_patrol.people_tracker:main",
            "help_manager = turtlebot4_help_patrol.help_manager:main",
            "feedback = turtlebot4_help_patrol.feedback:main",
            "scenario_runner = turtlebot4_help_patrol.scenario:main",
            "evaluator = turtlebot4_help_patrol.evaluator:main",
            "report_generator = turtlebot4_help_patrol.report_generator:main",
        ],
    },
)
