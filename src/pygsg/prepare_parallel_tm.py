import mrcfile as mrc
import numpy as np
from .check_param import check_param
from .tm_check_mask import tm_check_mask
from .determine_tile_size import determine_tile_size
from .get_tm_coords import get_tm_coords


def prepare_parallel_tm(p, o, s):
    header = mrc.read(p.tomo_name)

    o.tomo_size = np.double([header.nx, header.ny, header.nz])

    if check_param(p, 'tomo_mask_name'):
        tm_check_mask(o, p)
    elif hasattr(o, 'bounds'):
        delattr(o, 'bounds')

    determine_tile_size(p, o, s)
    get_tm_coords(p, o, s)