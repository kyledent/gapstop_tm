from os.path import exists
from .read_settings_override import read_settings_override


def get_tm_settings(s, rootdir, override_name):
    default_settings = {
        'tempdir': 'temp/',
        'inputdir': 'inputs/',
        'outputdir': 'outputs/',
        'vol_ext': '.mrc',
        'fourier_crop': True,
        'scoring_fcn': 'flcf',
        'write_raw': False
    }

    for setting in default_settings:
        setattr(s, default_settings, default_settings[setting])

    if exists(f'{rootdir}/{override_name}'):
        overrides = read_settings_override(rootdir, override_name)

    for i in range(len(overrides)):
        pass

    # TODO: implement get_tm_settings
    raise NotImplementedError
