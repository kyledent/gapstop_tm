import numpy as np
from .get_cyclic_angles import get_cyclic_angles
from .get_dihedral_angles import get_dihedral_angles
from .get_octahedral_angles import get_octahedral_angles
from .get_icosahedral_angles import get_icosahedral_angles
from .combine_angles import combine_angles
from .sum_rotations import sum_rotations


def symmetrize_volume(vol, symmetry='c1', init_euler=np.empty(0), center=np.array([]), reweight=True, binary=False):

    lower_symmetry = symmetry.lower()
    if lower_symmetry == 'c1':
        return vol

    if lower_symmetry == 'c':
        c_sym = np.double(symmetry[1:-1])
        angles = get_cyclic_angles(c_sym)
    elif lower_symmetry == 'd':
        c_sym = np.double(symmetry[1:-1])
        angles = get_dihedral_angles(c_sym)
    elif lower_symmetry == 'o':
        angles = get_octahedral_angles()
    elif lower_symmetry == 'i':
        angles = get_icosahedral_angles()
    else:
        raise TypeError("ACHTUNG!!! Invalid symmetry operator!!!")

    if not init_euler.size == 0:
        angles = combine_angles(angles, init_euler)

    sym_vol = sum_rotations(vol, angles, center, binary)

    if reweight:
        sym_wei = sum_rotations(np.ones(vol.shape, vol.dtype), angles, center)
        sym_vol = sym_vol / sym_wei
    else:
        sym_vol = sym_vol / angles.size
    return sym_vol
