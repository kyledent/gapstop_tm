import numpy as np


def get_dihedral_angles(n_fold):
    phi = np.linspace(0, 360, n_fold + 1)[:-1]

    angles = np.zeros(n_fold * 2, 3)

    # TODO: check: slightly modified
    # TODO: swap: theta and psi
    for i in range(n_fold):
        angles[2 * i] = [phi[i], 0, 0]
        angles[2 * i + 1] = [phi[i], 180, 0]

    return angles
