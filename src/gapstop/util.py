"""pygssg common utils."""
import pathlib
import regex

import mrcfile
import emfile
import starfile
import numpy as np
import pandas as pd

from . import cryocat_geom as geom

def read_volume(fname):
    """Read volume from cryo-files."""
    if isinstance(fname, str):
        fname = pathlib.Path(fname)

    ext = fname.suffix
    if ext == ".em":
        return emfile.read(fname)[1]
    elif ext in [".mrc", ".rec"]:
        return mrcfile.read(fname)
    else:
        raise ValueError("Unknown file format: {}".format(ext))

def write_volume(fname, vol, voxel_size=1):
    """Write volume as cryo file."""

    if isinstance(fname, str):
        fname = pathlib.Path(fname)

    ext = fname.suffix
    if ext == ".em":
        # voxelsize is ignored in the matlab code, so it is here
        emfile.write(fname, vol, overwrite=True)
    elif ext in [".mrc", ".rec"]:
        mrcfile.write(fname, vol, voxel_size=voxel_size, overwrite=True)
    else:
        raise ValueError("Unknown file format: {}".format(ext))

def tomo_size_from_mrc(fname):
    """Get tomogram size from mrcfile."""
    with mrcfile.open(fname, header_only=True) as mrc:
        tomo_size = np.array(mrc.header[["nz", "ny", "nx"]].tolist())
    return tomo_size

def batch_params(tomo_list, template_name, outfile=None):
    """Create multiline input parameters from template."""
    nums = np.loadtxt(tomo_list, dtype=int)
    if not nums.ndim == 1:
        msg = "tomo_list has wrong number of dimensions. Must be linear."
        raise ValueError(msg)

    if len(nums) == 0:
        raise ValueError("tomo_list is empty.")

    template = starfile.read(template_name)

    if not len(template) == 1:
        msg = "Wrong number of lines in batch-template. Must be 1."
        raise ValueError(msg)

    # find token
    name  = template.loc[0, "tomo_name"]
    token = regex.findall("\$[xX]+", name)

    if len(token) == 0:
        msg = "Impossible to identify token in tomo-name-template."
        raise ValueError(msg)

    utoken = np.unique(token)
    if not len(utoken) == 1:
        msg = "Token with different lengths found in template."
        raise ValueError(msg)

    tok = utoken[0]

    if len(tok) < len(str(max(nums))):
        msg = "Misspecified tomo-name-template. " \
              "Token is shorter than maximum tomo-num."
        raise ValueError(msg)

    out = pd.DataFrame()
    for i,tn in enumerate(nums):
        out  = out.append(template, ignore_index=True)
        fill = f"{tn:0>{len(tok)-1}d}"
        out.loc[i, ["tomo_name", "tomo_num"]] = (
            name.replace(tok, fill),
            tn
        )

    if outfile is None:
        outfile = pathlib.Path(template_name)
        outfile = out_name.with_suffix(f".batch{outfile.suffix}")
    starfile.write(out, outfile)

    print(f"Created multiline parameters: {outfile}")

    return outfile

def generate_angles(
    angincr,
    phi_angincr,
    angiter=None,
    phi_angiter=None,
    symmetry=1,
):
    """Create angles from cryocat_geom."""

    # angincr -> cone_sampling
    # angiter -> _angiter * _angincr * 2 = cone_angle; default: 360
    # phi_angincr -> inplane_sampling
    # phi_angiter -> phi_angiter * phi_angincr * 2 = inplane_angle; default: 360

    cone_angle = 360.0
    if not angiter is None:
        cone_angle = angiter * angincr * 2

    inplane_angle = 360
    if not phi_angiter is None:
        inplane_angle = phi_angiter * phi_angincr * 2

    return geom.generate_angles(
        cone_angle,
        angincr,
        inplane_angle,
        phi_angincr,
        symmetry,
    )
