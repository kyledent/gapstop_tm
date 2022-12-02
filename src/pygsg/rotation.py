import jax.numpy as np
from jax.scipy.interpolate import RegularGridInterpolator

def rot3(image, euler, center):
    """Rotate image around 'center' by angles 'euler'."""

    # some angle transformations
    euler = euler * np.pi / 180
    cos   = np.cos(euler)
    sin   = np.sin(euler)

    # rotation matrix
    phi = 0; psi = 1; theta = 2
    rm = np.array([
        [
          cos[psi]*cos[phi] - cos[theta]*sin[psi]*sin[phi],
         -cos[psi]*sin[phi] - cos[theta]*sin[psi]*cos[phi],
          sin[theta]*sin[psi]
        ],
        [
          sin[psi]*cos[phi] + cos[theta]*cos[psi]*sin[phi],
         -sin[psi]*sin[phi] + cos[theta]*cos[psi]*cos[phi],
         -sin[theta]*cos[psi]
        ],
        [
         sin[theta]*sin[phi],
         sin[theta]*cos[phi],
         cos[theta]
        ]
    ])

    # grid
    x = np.arange(0, image.shape[0]) - center[0]
    y = np.arange(0, image.shape[1]) - center[1]
    z = np.arange(0, image.shape[2]) - center[2]
    xx, yy, zz = np.meshgrid(x,y,z, indexing='ij')

    # rotate grid (TODO: maybe einsum works faster with jit?)
    rgrid = np.dot(rm.T, np.array([xx.ravel(), yy.ravel(), zz.ravel()]))

    # interpolate image
    interp = RegularGridInterpolator((x,y,z), image, bounds_error=False, fill_value=0)
    rimage = interp(rgrid.T)

    return rimage.reshape(image.shape)

def rotate_volume(vol, euler, center=None):
    """Convenience wrapper around rot3 to mimick matlab interface."""

    if center is None:
        center = np.floor(np.array(vol.shape) / 2)

    return rot3(vol, euler, center)
    
