from os.path import exists
from .read_tm_param import read_tm_param


def update_tm_param(s, rootdir, param_name):
    # TODO: Remove the unused s?
    if exists(f'{rootdir}/{param_name}'):
        try:
            return read_tm_param(rootdir, param_name)
        except Exception:
            raise RuntimeError(f'Achtung!!!! Error reading parameter file: {param_name}')
    else:
        raise FileNotFoundError(f'Achtung!!! {param_name} does not exist!!!')
