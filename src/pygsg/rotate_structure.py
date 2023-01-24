import numpy as np
from scipy.spatial.transform import Rotation as srot
from scipy.ndimage import affine_transform

def rotate_structure(map,
        rotation=None,
        rotation_angles=None,
        coord_space='zxz',
        transpose_rotation=False,
        degrees=True,
        spline_order=3):
    # create transaltion to the center of the box
    T = np.eye(4)
    structure_center = np.asarray(map.shape) // 2
    T[:3, -1] = structure_center

    rot_matrix = np.eye(4)

    if rotation is not None:

        if transpose_rotation:
            rot_matrix[0:3, 0:3] = rotation.as_matrix().T
        else:
            rot_matrix[0:3, 0:3] = rotation.as_matrix()

    elif rotation_angles is not None:

        rot = srot.from_euler(coord_space, rotation_angles, degrees=degrees)
        rot_matrix[0:3, 0:3] = rot.as_matrix().T

    else:

        raise ValueError('Either rotation_angles or rotation has to be specified!!!')

    final_matrix = T @ rot_matrix @ np.linalg.inv(T)

    rot_struct = np.empty(map.shape)
    affine_transform(input=map, output=rot_struct, matrix=final_matrix, order=spline_order)

    return rot_struct