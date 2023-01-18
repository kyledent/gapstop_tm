import emfile as em
import mrcfile as mrc
from .check_param import check_param


def write_vol(o, s, rootdir, filename, data):
    path = f'{rootdir}/{filename}'
    if s.vol_ext == '.em':
        em.write(path, data)
    else:
        if check_param(o, 'pixelsize'):
            mrc.write(path, data, True, o.pixelsize)
        else:
            mrc.write(path, data)
