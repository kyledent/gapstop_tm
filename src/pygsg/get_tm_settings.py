import numbers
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

    keys_set = set(default_settings.keys())
    for setting in keys_set:
        setattr(s, setting, default_settings[setting])

    if exists(f'{rootdir}/{override_name}'):
        overrides = read_settings_override(rootdir, override_name)

        for setting in keys_set.union(overrides.keys()):
            if isinstance(default_settings[setting], numbers.Number):
                parameter = float(overrides[setting])
            elif isinstance(default_settings[setting], bool):
                if overrides[setting] in [0, 'false', '0']:
                    parameter = False
                elif overrides[setting] in [1, 'true', '1']:
                    parameter = True
                else:
                    raise ValueError(f"Invalid {setting} setting")
            else:
                parameter = overrides[setting]
            setattr(s, default_settings[setting], parameter)
    return s
