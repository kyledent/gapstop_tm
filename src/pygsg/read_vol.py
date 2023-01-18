import emfile as em
import mrcfile as mrc


def read_vol(s, rootdir, filename):
    path = f'{rootdir}/{filename}'
    try:
        if s.vol_ext == '.em':
            return em.read(path)
        elif s.vol_ext in ('.mrc', '.rec', '.st', 'ali'):
            return mrc.read(path)
    except Exception:
        raise IOError(f'ACHTUNG!!! Error reading file {filename}!!!')
