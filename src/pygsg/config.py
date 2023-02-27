"""Handle parameters and settings."""
import pathlib

import numpy as np
import pandas as pd
import starfile

_params_fields = {
    'rootdir':         str,
    'tempdir':         str,
    'tmpl':            str,
    'tomo_name':       str,
    'tomo_num':        int,
    'tomo_mask_name':  str,
    'wedgelist_name':  str,                  
    'tmpl_name':       str,
    'mask_name':       str,
    'symmetry':        str,
    'anglist_name':    str,
    'tilelist_name':   str,
    'smap_name':       str,
    'omap_name':       str,
    'tmap_name':       str,
    'lp_rad':          float,
    'lp_sigma':        float,
    'hp_rad':          float,
    'hp_sigma':        float,
    'binning':         int,
    'calc_exp':        bool,
    'calc_ctf':        bool,
    'apply_laplacian': bool,
    'noise_corr':      float,
}

# '_seetings_fields' can be derived by applying 'type'
_settings = {
    'tempdir':      pathlib.Path('temp/'),
    'inputdir':     pathlib.Path('inputs/'),
    'outputdir':    pathlib.Path('outputs/'),
    'vol_ext':      '.mrc',
    'fourier_crop': True,
    'scoring_fcn':  'flcf',
    'write_raw':    False,
}

# helpers to aggregate on wedgelist
def _unique(x):
    u = x.unique()
    if not len(u) == 1:
        raise ValueError(f"wedgelist item {x.name} must be unique.")
    return u[0]

def _array(x):
    return x.values

# in addition to the type info this also has aggregation info
_wedgelist_fields = {
    'tomo_num':      (int, _unique),
    'pixelsize':     (float, _unique),
    'tomo_x':        (int, _unique), 
    'tomo_y':        (int, _unique), 
    'tomo_z':        (int, _unique), 
    'z_shift':       (float, _unique), 
    'tilt_angle':    (float, _array),
    'defocus':       (float, _array),
    'defocus1':      (float, _array),
    'defocus2':      (float, _array),
    'astig_ang':     (float, _array),
    'pshift':        (float, _array),
    'exposure':      (float, _array),
    'voltage':       (float, _unique),
    'amp_contrast':  (float, _unique),
    'cs':            (float, _unique),
}

def read_params(param_file):
    """Read parameters from star-file."""

    params = starfile.read(param_file)
    n = len(params)
    if not n == 1:
        msg = f"params must be unique but have length {n}"
        raise ValueError(msg)

    if 'tempdir' in params.columns:
        msg = f"'tempdir' specified in {params_file}. This parameter " + \
               "conflicts with tm_settings.txt and will be removed in " + \
               "future versions of stopgap. Use 'tempdir' from settings."
        raise DeprecationWarning(msg)

    types  = {c: _params_fields[c] for c in params.columns}
    params = params.astype(types).iloc[0]

    #TODO: add some print out (after some verbosity level is introduced)
    #TODO: inform about or drop unused parameters

    return params.to_dict()

def read_settings(settings_file):
    """Read settings in case available."""

    if not settings_file.exists():
        return _settings

    # read settings table and transpose to frame with columns as keys
    settings = pd.read_table(settings_file, sep="=", header=None).T
    settings = settings.set_axis(settings.iloc[0].values, axis='columns')
    settings = settings.drop(0)

    types  = {c: type(_settings[c]) for c in settings.columns}
    settings = settings.astype(types).iloc[0]

    #TODO: add some print out (after some verbosity level is introduced)

    return _settings | settings.to_dict()

def read_config(rootdir, param_name, settings_name="tm_settings.txt"):
    """Read config files.

    Read params and settings and return as single dict. params update
    settings in case.
    """
    params    = read_params(rootdir / param_name)
    settings  = read_settings(rootdir / "tm_settings.txt")
    return settings | params

def read_wedgelist(wedgelist_file, mode='compact'):
    """Read wedgelist information."""

    wl = starfile.read(wedgelist_file, always_dict=True)

    if not 'stopgap_wedgelist' in wl:
        raise KeyError("wedgelist must contain block 'stopgap_wedgelist'")
    wl = wl['stopgap_wedgelist']

    types  = {c: _wedgelist_fields[c][0] for c in wl.columns}
    wl = wl.astype(types)

    def _agg_full(x):
        return _array(x)

    def _agg_compact(x):
        return _wedgelist_fields[x.name][1](x)

    if mode == 'full':
        raise DeprecationWarning("aggregation mode 'full' might be removed.")
        _agg = _agg_full
    elif mode == 'compact':
        _agg = _agg_compact
    else:
        raise ValueError("Unsupported aggregation '{mode}' for wedgelist.")

    if not len(wl.pixelsize.unique()) == 1:
        msg = "wedgelist pixelsize must be unique but is not."
        raise RuntimeError(msg)

    #TODO: add some print out (after some verbosity level is introduced)

    #TODO: in the original code 'defocus1', 'defocus2' and 'astig_angle' are
    # plugged together to replace 'defocus' but only in 'compact mode. So either
    # mode 'full' or this obscure 'feature' are incompatible with the algorithm;
    # throw an error here for the moment in case
    if all([c in wl.columns for c in ['defocus1', 'defocus2', 'astig_angle']]):
        msg = "wedgelist contains 'defocus' AND ('defocus1', 'defocus2', " + \
              "'astig_angle'). This case is currently not handled."
        raise RuntimeError(msg)

    return wl.agg(_agg).to_dict()

def read_angles(angles_file):
    """Read angles information."""
    return np.loadtxt(angles_file, delimiter=",", usecols=[0,1,2])
