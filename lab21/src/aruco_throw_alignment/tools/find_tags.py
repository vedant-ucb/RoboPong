#!/usr/bin/env python3
"""Which ArUco/AprilTag families and IDs can the wrist camera see right now?

The alignment scan only reports tags from markers.dictionary (DICT_5X5_250) whose ID is listed
under markers.targets; everything else is dropped without a log line. Point the camera at your
tags (jog the arm, or run this during the scan) and run:

    python3 src/aruco_throw_alignment/tools/find_tags.py
    python3 src/aruco_throw_alignment/tools/find_tags.py --topic /camera/camera/color/image_raw --seconds 20

It tries every common dictionary on each frame and prints each family/ID it sees (once), plus
whether the alignment config would accept it.
"""
import argparse
import time
from pathlib import Path

import cv2
import rclpy
import yaml
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

FAMILIES = [
    'DICT_4X4_50', 'DICT_4X4_100', 'DICT_4X4_250', 'DICT_4X4_1000',
    'DICT_5X5_50', 'DICT_5X5_100', 'DICT_5X5_250', 'DICT_5X5_1000',
    'DICT_6X6_50', 'DICT_6X6_100', 'DICT_6X6_250', 'DICT_6X6_1000',
    'DICT_7X7_50', 'DICT_7X7_100', 'DICT_7X7_250', 'DICT_7X7_1000',
    'DICT_ARUCO_ORIGINAL', 'DICT_APRILTAG_16h5', 'DICT_APRILTAG_25h9',
    'DICT_APRILTAG_36h10', 'DICT_APRILTAG_36h11',
]
CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'alignment.yaml'


def detector(name):
    dictionary_id = getattr(cv2.aruco, name)
    if hasattr(cv2.aruco, 'getPredefinedDictionary'):
        dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    else:
        dictionary = cv2.aruco.Dictionary_get(dictionary_id)
    params = (cv2.aruco.DetectorParameters() if hasattr(cv2.aruco, 'DetectorParameters')
              else cv2.aruco.DetectorParameters_create())
    if hasattr(cv2.aruco, 'ArucoDetector'):
        d = cv2.aruco.ArucoDetector(dictionary, params)
        return lambda image: d.detectMarkers(image)[1]
    return lambda image: cv2.aruco.detectMarkers(image, dictionary, parameters=params)[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--topic', default='/camera/camera/color/image_raw')
    ap.add_argument('--seconds', type=float, default=15.0)
    ap.add_argument('--config', type=Path, default=CONFIG)
    args = ap.parse_args()
    raw = yaml.safe_load(args.config.read_text())
    want_family = raw['markers']['dictionary']
    want_ids = {int(t['id']) for t in raw['markers']['targets']}
    detectors = {name: detector(name) for name in FAMILIES if hasattr(cv2.aruco, name)}
    bridge, seen, frames = CvBridge(), {}, [0]

    def on_image(msg):
        frames[0] += 1
        image = bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
        for name, detect in detectors.items():
            ids = detect(image)
            if ids is None:
                continue
            for marker_id in ids.reshape(-1).tolist():
                if (name, marker_id) not in seen:
                    seen[(name, marker_id)] = True
                    ok = name == want_family and marker_id in want_ids
                    why = ('ACCEPTED by the scan' if ok else
                           f'ignored: not {want_family}' if name != want_family else
                           f'ignored: ID {marker_id} not in markers.targets {sorted(want_ids)}')
                    print(f'  {name:22s} id {marker_id:4d}   {why}', flush=True)

    rclpy.init()
    node = rclpy.create_node('find_tags')
    node.create_subscription(Image, args.topic, on_image, 5)
    print(f'Looking for tags on {args.topic} for {args.seconds:.0f} s '
          f'(the scan accepts {want_family} IDs {sorted(want_ids)}) ...', flush=True)
    until = time.monotonic() + args.seconds
    try:
        while rclpy.ok() and time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if frames[0] == 0:
        print('No images received: is the camera running and is the topic right?')
    elif not seen:
        print(f'{frames[0]} images, no tag of any family: the camera is not seeing the tags '
              '(at the search pose it looks mostly down; check the image in RViz or rqt_image_view).')
    # Note: a 5x5_50 tag also decodes in 5x5_100/250/1000 (same first IDs), so several lines may
    # name one physical tag; the accepted line is the one that matters.


if __name__ == '__main__':
    main()
