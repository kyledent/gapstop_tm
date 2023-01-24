import numpy as np

def rotate_cubic(vol, eulers, center=()):
    dims = vol.shape
    center = np.array(center)
    if center.size == 0:
        center = np.floor()
