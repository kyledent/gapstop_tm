import numpy as np


def check_param(array, field):
    attr = getattr(array, field, None)
    if attr:
        if len(attr) > 0 and attr != 'none':
            if attr.dtype == np.dtype('bool'):
                return attr
            else:
                return True
    return False
