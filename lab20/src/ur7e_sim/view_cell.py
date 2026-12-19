"""Open the cell in the MuJoCo viewer, arm at the start of the 1.70 m throw.

    DISPLAY=:1 .venv/bin/python view_cell.py

Close the window to exit. Nothing here commands the robot.
"""
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ur7e_throw'))

from cell_scene import (  # noqa: E402
    CABINET_DEPTH_M, CABINET_HEIGHT_M, CABINET_WIDTH_M, FRONT_WALL_M, PEDESTAL_HEIGHT_M,
    PEDESTAL_RADIUS_M, REAR_WALL_M, TABLE_HEIGHT_M, TABLE_LENGTH_M, TABLE_NEAR_M, load_cell_scene,
)
from hande_model import JOINTS  # noqa: E402
from ur7e_throw.whip import load_whip  # noqa: E402

THROW = Path(__file__).resolve().parents[1] / 'ur7e_throw' / 'config' / 'range_v6' / 'throw_range_1p70m.yaml'


def main():
    model, data = load_cell_scene()
    plan, _ = load_whip(THROW)
    arm = np.array([model.jnt_qposadr[model.joint(name).id] for name in JOINTS])
    data.qpos[arm] = plan.state(0.0)[0]
    mujoco.mj_forward(model, data)
    print('Cell. The throw flies along +x, between the walls:')
    print(f'  pedestal   diameter {PEDESTAL_RADIUS_M * 2:.2f} m, height {PEDESTAL_HEIGHT_M:.2f} m')
    print(f'  cabinet    {CABINET_DEPTH_M:.2f} m deep from the back edge of the pedestal, '
          f'{CABINET_WIDTH_M:.2f} m wide, {CABINET_HEIGHT_M:.2f} m tall')
    print(f'  rear wall  inner face at y = {-REAR_WALL_M:.2f} m')
    print(f'  front wall inner face at y = {FRONT_WALL_M:.2f} m')
    print(f'  table      y = {TABLE_NEAR_M:.2f} to {FRONT_WALL_M:.2f} m, '
          f'{TABLE_LENGTH_M:.2f} m along the throw, top at {TABLE_HEIGHT_M:.2f} m')
    print('Close the MuJoCo window to exit.')
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = (0.1, 0.0, 0.7)
        viewer.cam.distance = 3.4
        viewer.cam.azimuth = 110
        viewer.cam.elevation = -22
        viewer.sync()
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)


if __name__ == '__main__':
    main()
