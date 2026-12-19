import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _camera(realsense_launch, align_depth):
    """The RealSense launch, scoped so it sees only publish_tf.

    An included launch normally inherits every launch argument given on the command line
    (execute, handoff, yes, config, launch_rviz), and rs_launch.py prints a 'Parameter ... is not
    supported' warning for each one it does not know. forwarding=False starts the include with an
    empty set of launch configurations, so the CLI arguments reach only the alignment node.
    """
    include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(realsense_launch),
        # Lab 21 publishes Lab 7's wrist-to-optical transform directly. Disable the camera
        # driver's TF tree to avoid two parents for the optical frame.
        launch_arguments={
            "publish_tf": "false",
            # Set by the group below; the default covers the unscoped fallback.
            "align_depth.enable": LaunchConfiguration("align_depth.enable", default=align_depth),
            # Depth only when it is recorded: the alignment uses color alone, and the depth stream
            # doubles the USB load (the camera dropped off USB mid-run on 2026-12-08).
            "enable_depth": LaunchConfiguration("enable_depth", default=align_depth),
        }.items(),
    )
    try:
        # The only configurations let through; rs_launch.py reads them directly.
        return GroupAction([include], scoped=True, forwarding=False,
                           launch_configurations={"align_depth.enable": align_depth,
                                                  "enable_depth": align_depth})
    except TypeError:  # launch older than Humble: no forwarding flag, warnings but same behaviour
        return include


def generate_launch_description():
    package_share = get_package_share_directory("aruco_throw_alignment")
    realsense_launch = os.path.join(
        get_package_share_directory("realsense2_camera"),
        "launch",
        "rs_launch.py",
    )
    moveit_launch = os.path.join(
        get_package_share_directory("ur_moveit_config"),
        "launch",
        "ur_moveit.launch.py",
    )

    config = LaunchConfiguration("config")
    execute = LaunchConfiguration("execute")
    assume_yes = LaunchConfiguration("yes")
    handoff = LaunchConfiguration("handoff")
    target_id = LaunchConfiguration("target_id")
    align = LaunchConfiguration("align")
    launch_rviz = LaunchConfiguration("launch_rviz")
    align_depth = LaunchConfiguration("align_depth")

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "config",
                default_value=os.path.join(package_share, "config", "alignment.yaml"),
            ),
            DeclareLaunchArgument("execute", default_value="false"),
            DeclareLaunchArgument("yes", default_value="false"),
            # true: stop after publishing /throw_target/pose (no backswing) for lab20's aruco_throw.
            DeclareLaunchArgument("handoff", default_value="false"),
            # Under ros2 launch the node has no terminal to type into, so answer from the CLI:
            # yes:=true for the yes/no prompts and target_id:=N for the tag (-1 = ask).
            DeclareLaunchArgument("target_id", default_value="-1"),
            # align:=false starts only the camera, MoveIt and RViz; run the node yourself with
            #   ros2 run aruco_throw_alignment align --execute --handoff
            # to answer its prompts in a normal terminal.
            DeclareLaunchArgument("align", default_value="true"),
            DeclareLaunchArgument("launch_rviz", default_value="true"),
            # align_depth:=true streams depth and publishes it aligned to color (perception_capture
            # records it). Default false: no depth stream at all.
            DeclareLaunchArgument("align_depth", default_value="false"),
            _camera(realsense_launch, align_depth),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(moveit_launch),
                launch_arguments={
                    "ur_type": "ur7e",
                    "launch_rviz": "false",
                }.items(),
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2_moveit",
                output="log",
                condition=IfCondition(launch_rviz),
                arguments=["-d", os.path.join(package_share, "config", "lab21.rviz")],
            ),
            Node(
                package="aruco_throw_alignment",
                executable="align",
                name="aruco_throw_alignment",
                condition=IfCondition(align),
                output="screen",
                emulate_tty=True,
                # Use the system OpenCV/NumPy that ROS and cv_bridge are built against. The pip
                # OpenCV in ~/.local (opencv_contrib_python 4.6 written over opencv_python 5.0)
                # segfaults in cv2.aruco.detectMarkers on the first camera frame.
                additional_env={"PYTHONNOUSERSITE": "1"},
                arguments=[
                    "--config",
                    config,
                    "--execute",
                    execute,
                    "--yes",
                    assume_yes,
                    "--handoff",
                    handoff,
                    "--target-id",
                    target_id,
                ],
            ),
        ]
    )
