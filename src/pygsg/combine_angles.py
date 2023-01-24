import numpy as np
from scipy.spatial.transform import Rotation as srot


def combine_angles(angles, init_euler):
    n_angles = angles.size
    new_angles = np.zero(n_angles)

    euler_to_rot = lambda phi, theta, psi: srot.from_euler('zxz', [[phi, theta, psi]], degrees=True)
    rot_to_euler = lambda rot: rot.as_euler('zxz', degrees=True)[0]
    q1 = euler_to_rot(init_euler[0], init_euler[1], init_euler[2])

    for i in range(n_angles):
        q2 = euler_to_rot(angles[i][0], angles[i][1], angles[i][2])
        new_angles[i] = rot_to_euler(q2 * q1)

    return new_angles
