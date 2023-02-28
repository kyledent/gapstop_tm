import numpy as np
from .rotate_structure import rotate_structure
def rotate_linear(vol, eulers, center=()):
    dims = vol.size

    center = np.array(center)
    if center.size() == 0:
        center = np.floor(dims / 2)
    else:
        center -= 1

    if eulers.size() != 3:
        raise ValueError('ACHTUNG!!! Incorrect number of input eulers!!!')

    is_double = vol.dtype == np.dtype('double')
    if is_double:
        vol = np.astype(np.single)

    rvol = np.zeros(dims, 'single')
    rvol = rotate_structure(vol, np.single(eulers))

    if is_double:
        rvol = np.astype(np.double)

    return rvol
