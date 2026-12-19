from glob import glob

from setuptools import find_packages, setup


package_name = "aruco_throw_alignment"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/config", glob("config/*.rviz")),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ashveenb",
    maintainer_email="323394969+vedant-ucb@users.noreply.github.com",
    description="Estimate an ArUco throw target and align a UR7e backswing.",
    license="MIT",
    extras_require={"test": ["pytest"]},
    entry_points={
        "console_scripts": [
            "align = aruco_throw_alignment.alignment_node:main",
            "capture_pose = aruco_throw_alignment.capture_pose:main",
            "perception_capture = aruco_throw_alignment.perception_capture:main",
            "perception_eval = aruco_throw_alignment.perception_eval:main",
            "calibration_capture = aruco_throw_alignment.calibration_capture:main",
            "calibration_eval = aruco_throw_alignment.calibration_eval:main",
            "intrinsics_check = aruco_throw_alignment.intrinsics_check:main",
            "characterize_capture = aruco_throw_alignment.characterize_capture:main",
            "characterize_eval = aruco_throw_alignment.characterize_eval:main",
        ],
    },
)
