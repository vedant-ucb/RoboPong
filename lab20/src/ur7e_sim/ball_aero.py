"""Quadratic drag, Magnus lift, and spin damping for a 40 mm ping-pong ball.

The drag scale matches the force already applied in the sim stepper:
0.5 * 1.225 * 0.47 = 0.287875, times the cross-section pi * (0.02 m)^2.
Magnus uses lift coefficient equal to the spin parameter r|ω|/|v|. Spin damping
uses the same dynamic pressure with a dimensionless spin coefficient of 0.5.
"""
import math

import numpy as np

RADIUS_M = 0.02
MASS_KG = 0.0027
# Thin spherical shell, I = (2/3) m r^2.
SHELL_INERTIA = (2.0 / 3.0) * MASS_KG * RADIUS_M ** 2
AIR_DENSITY = 1.225
DRAG_COEFFICIENT = 0.47
# C_L = r|ω|/|v|, so this factor is 1 in F = 0.5 ρ C_L A |v|^2 * unit(ω × v).
MAGNUS_COEFFICIENT = 1.0
SPIN_COEFFICIENT = 0.5
AREA = math.pi * RADIUS_M ** 2
DYNAMIC = 0.5 * AIR_DENSITY * AREA


def aero_wrench(linear_velocity, angular_velocity):
    """World-frame force and torque at the ball centre. Both inputs are 3-vectors."""
    velocity = np.asarray(linear_velocity, dtype=float)
    spin = np.asarray(angular_velocity, dtype=float)
    speed = float(np.linalg.norm(velocity))
    drag = -DYNAMIC * DRAG_COEFFICIENT * speed * velocity
    magnus = DYNAMIC * MAGNUS_COEFFICIENT * RADIUS_M * np.cross(spin, velocity)
    rate = float(np.linalg.norm(spin))
    torque = -DYNAMIC * SPIN_COEFFICIENT * RADIUS_M ** 3 * rate * spin
    return drag + magnus, torque
