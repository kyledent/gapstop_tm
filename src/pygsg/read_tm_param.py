import starfile


def read_tm_param(root_dir, param_file_name):
    try:
        s = starfile.read(root_dir + param_file_name)
    except Exception:
        raise IOError(f'ACHTUNG!!! Error reading {param_file_name}!!!')

    return s
