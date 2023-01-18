import starfile
# from .evaluate_field_types import evaluate_field_types
from .get_ordered_tm_input_fields import get_ordered_tm_input_fields


def read_tm_param(root_dir, param_file_name):
    try:
        # s = star_read(root_dir + param_file_name, False, [], 'stopgap_tm_parameters')
        # def read(filename: PathLike, read_n_blocks: int = None, always_dict: bool = False):
        # gsg_star_read(star_name, parsenum, fieldtypes, data_block)
        s = starfile.read(root_dir + param_file_name)
    except Exception:
        raise IOError(f'ACHTUNG!!! Error reading {param_file_name}!!!')

    field_types = get_ordered_tm_input_fields
    return s
