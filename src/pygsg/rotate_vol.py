from .rotate_linear import rotate_linear
from .rotate_cubic import rotate_cubic

def rotate_vol(vol, eulers, center=(), mode='linear'):
    if mode == 'linear':
        return rotate_linear(vol, eulers, center)
    elif mode == 'cubic':
        return rotate_cubic(vol, eulers, center)
    else:
        raise ValueError('ACHTUNG!!! Unsupported rotation mode!!! Only "linear" or "cubic" supported!!!')