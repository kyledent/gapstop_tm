import numpy as np
from .rotate_linear import rotate_linear


def sum_rotations(vol, angles, center, binary=False):
    sum_vol = np.zeros_like(vol)
    for i in range(angles.size):
        if binary:
            sum_vol += rotate_linear(vol, angles[i], center) >= 0.9
        else:
            sum_vol += rotate_linear(vol, angles[i], center)
    return sum_vol
