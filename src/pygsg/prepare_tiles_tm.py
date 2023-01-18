import numpy as np


from .check_param import check_param

def prepare_tiles_tm(p, f, v):

    if check_param(p, 'apply_laplacian'):
        v.tile = np

    # TODO: implement prepare_tiles_tm
    raise NotImplementedError