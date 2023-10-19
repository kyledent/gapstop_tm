import pathlib 

import numpy as np
import pytest

from pygsg.config import read_params, _params_fields
from pygsg.config import read_settings, _settings
from pygsg.config import read_wedgelist, _wedgelist_fields
from pygsg.config import read_angles
from pygsg.config import read_config

_params_fields = """_rootdir
_tomo_name
_tomo_num
_tomo_mask_name
_wedgelist_name
_tmpl_name
_mask_name
_symmetry
_anglist_name
_smap_name
_omap_name
_tmap_name
_lp_rad
_lp_sigma
_hp_rad
_hp_sigma
_binning
_calc_exp
_calc_ctf
_apply_laplacian
_noise_corr
"""

_params_vals = " root/  tomo.mrc  100  tomo_mask.mrc  wedge_list.star  tmpl.em  mask.em  c1  anglist.csv  scores  angles  noise_corr  6.0  3.0  1.0  2.0  1  True  True  False  1.0"

_test_params = f"""
data_stopgap_tm_parameters

loop_
{_params_fields}
{_params_vals}
"""

_test_settings = """
vol_ext=.em
fourier_crop=false
tiling=new
"""

_test_angles="""
45,0,90
37,4,20
"""

_test_wedgelist = """
data_stopgap_wedgelist

loop_
_tomo_num
_pixelsize
_tomo_x
_tomo_y
_tomo_z
_z_shift
_tilt_angle
_defocus
_exposure
_voltage
_amp_contrast
_cs

  100     1.0    10    20    30     0.0     -89.0100       3.3002     215.0108     300.0000       0.0700       2.7000
  100     1.0    10    20    30     0.0     -87.0100       3.3645     212.4548     300.0000       0.0700       2.7000
  100     1.0    10    20    30     0.0     -84.0100       3.3990     201.7838     300.0000       0.0700       2.7000
  100     1.0    10    20    30     0.0     -81.0100       3.4729     198.2278     300.0000       0.0700       2.7000
  111     1.0    10    20    30     0.0     -89.0100       3.3002     215.0108     300.0000       0.0700       2.7000
  111     1.0    10    20    30     0.0     -87.0100       3.3645     212.4548     300.0000       0.0700       2.7000
  111     1.0    10    20    30     0.0     -84.0100       3.3990     201.7838     300.0000       0.0700       2.7000
"""

@pytest.fixture(scope='module')
def wdir(tmp_path_factory):
    """Get a working directory for this module's test."""
    return tmp_path_factory.mktemp('test-config')

def test_params(wdir):
    """Test reading of params from star-file."""

    # write test params
    params_file = wdir / "tm_params.star"
    with params_file.open(mode="w") as fp:
        fp.write(_test_params)

    params = read_params(params_file)

    index_string = "_" + "\n_".join(params.index) + "\n"
    vals_string = " " + "  ".join([str(i) for i in params.values])

    assert index_string == _params_fields
    assert vals_string == _params_vals

def test_settings(wdir):
    """Test reading of settings 'key-value' file."""

    # write test settings
    settings_file = wdir / "tm_settings.txt"
    with settings_file.open(mode="w") as fp:
        fp.write(_test_settings)

    settings = read_settings(settings_file)

    ref = {
        'fourier_crop': False,
        'inputdir': 'inputs/',
        'outputdir': 'outputs/',
        'scoring_fcn': 'flcf',
        'tempdir': 'temp/',
        'tiling': 'new',
        'vol_ext': '.em',
        'write_raw': False
    }

    assert settings.to_dict() == ref

def test_wedgelist(wdir):
    """Test reading of wedgelist information from star-file."""

    # write test wedgelist
    wedge_file = wdir / "wedges.star"
    with wedge_file.open(mode="w") as fp:
        fp.write(_test_wedgelist)

    wl = read_wedgelist(wedge_file)
    
    assert len(wl) == 2

    # check whether types are correctly transformed
    for r in wl.iterrows():
        for k,v in r[1].items():
            assert isinstance(v, _wedgelist_fields[k][0]) or \
                all([isinstance(vi, _wedgelist_fields[k][0]) for vi in v])

def test_angles(wdir):

    # write test angles
    angle_file = wdir / "anglist.csv"
    with angle_file.open(mode="w") as fp:
        fp.write(_test_angles)

    angles = read_angles(angle_file)

    ref = np.array([
        [45, 0, 90],
        [37, 4, 20]
    ])

    assert (angles == ref).all()

def test_config(wdir):

    subdir = wdir / 'full-config'
    subdir.mkdir()
    
    # write test params
    params_file = subdir / "tm_params.star"
    with params_file.open(mode="w") as fp:
        fp.write(_test_params)

    # write test settings
    settings_file = subdir / "tm_settings.txt"
    with settings_file.open(mode="w") as fp:
        fp.write(_test_settings)

    conf = read_config(subdir / "tm_params.star")

    assert len(conf) == 29
