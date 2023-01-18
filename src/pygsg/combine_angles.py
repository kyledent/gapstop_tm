import numpy as np
from .euler2quaternion import euler2quaternion
from .quaternion_multiply import quaternion_multiply
from .quaternion2euler import quaternion2euler


def combine_angles(angles, init_euler):
    n_angles = angles.ndim
    new_angles = np.zero(n_angles)

    # TODO: question: is init_eunler's dimension different from 3? same as angles's 2nd axis
    q1 = euler2quaternion(init_euler[0], init_euler[1], init_euler[2])

    for i in range(n_angles):
        q2 = euler2quaternion(angles[i][0], angles[i][1], angles[i][2])
        temp_q = quaternion_multiply(q2, q1)

        # TODO: question: should I remove phi, psi, and the? i.e. new_angle = quaternion2euler
        phi, the, psi = quaternion2euler(temp_q)
        new_angles[i] = phi, the, psi

    return new_angles
