import numpy as np


def get_cyclic_angles(n_fold):
    phi = np.linspace(0, 360, n_fold + 1)[:-1]

    angles = np.zeros((n_fold, 3))
    for i in range(n_fold):
        angles[i] = [phi[i], 0, 0]

    return angles
