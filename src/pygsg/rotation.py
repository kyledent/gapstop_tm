import jax.numpy as np
from jax.scipy.ndimage import map_coordinates

def rot3(image, euler, center):
    """Rotate image around 'center' by (zxz-extrinsic) euler-angles 'euler'.

    For the rotations, this function assumes the coordinate system to be
    mapped to the shape of 'image' as 'image.shape <-> (z,y,x). This is
    consistent with the mrc standard's default specification and also
    how mrcfile understands arrays.
    """

    #TODO: check for proper center.shape here.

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

    # grid coordinates (with standard mrc coordinates definition)
    z,y,x = np.mgrid[0:image.shape[0],0:image.shape[1],0:image.shape[2]]
    grid  = np.array([x.ravel(), y.ravel(), z.ravel()])
  
    # apply the reverse rotation, so we can do the proper push-forward action
    # on the volume by interpolation below
    rgrid = np.dot(rm.T, grid-center[(2,1,0),np.newaxis])
    rgrid = rgrid[(2,1,0),:] + center[:,np.newaxis]

    rimage = map_coordinates(image, rgrid, order=1)

    return rimage.reshape(image.shape)

def rotate_volume(vol, euler, center=None):
    """Convenience wrapper around rot3 to mimick matlab interface."""

    if center is None:
        center = np.floor(np.array(vol.shape) / 2)

    return rot3(vol, euler, center)
    
