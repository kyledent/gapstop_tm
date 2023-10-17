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

# '_settings_fields' can be derived by applying 'type'
_settings = {
    'tempdir':      'temp/',
    'inputdir':     'inputs/',
    'outputdir':    'outputs/',
    'vol_ext':      '.mrc',
    'fourier_crop': True,
    'scoring_fcn':  'flcf',
    'write_raw':    False,
    'tiling':       "legacy_fix",
}

# helpers to aggregate on wedgelist
def _unique(x):
    u = x.unique()
    if not len(u) == 1:
        raise ValueError(f"wedgelist item {x.name} must be unique.")
    return u[0]

def _array(x):
    #TODO: it would be nicer to have the array columns as real arrays
    return list(x)

# in addition to the type info this also has aggregation info.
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
        raise RuntimeWarning(msg)

    types  = {c: _params_fields[c] for c in params.columns}
    params = params.astype(types).iloc[0]

    print("\n-- Parameters:")
    print(f"read parameters from {param_file}")
    print(params.to_string(name=False))

    return params

def read_settings(settings_file):
    """Read settings in case available."""

    if not isinstance(settings_file, pathlib.Path):
        settings_file = pathlib.Path(settings_file)

    # default
    settings = pd.Series(
        _settings,
        name="settings",
        index=pd.Index(_settings.keys()),
    )

    # update from settings_file
    print("\n-- Settings:")
    if settings_file.exists():
        update = pd.read_csv(
            settings_file,
            sep="=",
            header=None,
            index_col=0,
            names=["key", "val"],
        ).val

        # process boolean fields explicitly
        true_  = ["true", "1", "yes"]
        false_ = ["false", "0", "no"]
        for k in ["fourier_crop", "write_raw"]: 
            v = update.get(k)
            if v is None:
                continue
            if not v.lower() in true_ + false_:
                msg = f"Unknow transformation from {update[v]} to boolean."
                " Use one of {true_+false_} for {v}."
                raise ValueError(msg)
            update[k] = True if v.lower() in true_ else False

        settings = update.combine_first(settings)

        print(f"upated settings from {settings_file}")
    else:
        print("using default settings")

    print(settings.to_string(name=False))

    return settings

def read_config(param_name, settings_name="tm_settings.txt"):
    """Read config files.

    Read params and settings and return as single dict. params overrule
    settings in case.
    """
    params   = read_params(param_name)
    settings = read_settings(params["rootdir"] + "/tm_settings.txt")

    return params.combine_first(settings)

def read_wedgelist(wedgelist_file):
    """Read wedgelist information."""

    wl = starfile.read(wedgelist_file, always_dict=True)

    if not 'stopgap_wedgelist' in wl:
        raise KeyError("wedgelist must contain block 'stopgap_wedgelist'")
    wl = wl['stopgap_wedgelist']

    types  = {c: _wedgelist_fields[c][0] for c in wl.columns}
    wl = wl.astype(types)

    if not len(wl.pixelsize.unique()) == 1:
        msg = "wedgelist: 'pixelsize' must be unique but is not."
        raise RuntimeError(msg)

    #TODO: in the original code 'defocus1', 'defocus2' and 'astig_angle' are
    # plugged together to replace 'defocus' but not further used. So throw an
    # error here for the moment in case
    if all([c in wl.columns for c in ['defocus1', 'defocus2', 'astig_angle']]):
        msg = "wedgelist contains 'defocus' AND ('defocus1', 'defocus2', " + \
              "'astig_angle'). This case is currently not handled."
        raise RuntimeError(msg)

    wl_groups = wl.groupby("tomo_num")
    agg       = {key: _wedgelist_fields[key][1] for key in wl.columns}

    #TODO: add some print out (after some verbosity level is introduced)

    return wl_groups.agg(agg).drop(labels="tomo_num", axis=1)

def read_angles(angles_file):
    """Read angles information."""
    return np.loadtxt(angles_file, delimiter=",", usecols=[0,1,2])
