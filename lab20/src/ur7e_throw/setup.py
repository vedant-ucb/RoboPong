from glob import glob

from setuptools import find_packages, setup


package_name = "ur7e_throw"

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
        ("share/" + package_name + "/data", glob("data/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ashveenb",
    maintainer_email="323394969+vedant-ucb@users.noreply.github.com",
    description="Guarded pose capture and dry throw feasibility tests for a UR7e.",
    license="MIT",
    extras_require={"test": ["pytest"]},
    entry_points={
        "console_scripts": [
            "capture_pose = ur7e_throw.capture_pose:main",
            "dry_throw = ur7e_throw.dry_throw:main",
            "fitted_throw = ur7e_throw.fitted_throw:main",
            "pick_throw = ur7e_throw.pick_throw:main",
            "aruco_throw = ur7e_throw.aruco_throw:main",
        ],
    },
)
