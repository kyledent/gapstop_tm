"""pygssg common utils."""
import pathlib

import mrcfile
import emfile
import starfile
import numpy as np
import pandas as pd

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

def batch_params(tomo_list, template_name):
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

    tok = "XXXXX"

    name_templ = template.loc[0, "tomo_name"]
    if name_templ.find(tok) == -1:
        msg = f"Template must contain '{tok}' placeholder in tomo_name."
        raise ValueError(msg)

    out = pd.DataFrame()
    for i,tn in enumerate(nums):
        out = out.append(template, ignore_index=True)
        out.loc[i, ["tomo_name", "tomo_num"]] = (
            name_templ.replace(tok, str(tn)),
            tn
        )

    out_name = pathlib.Path(template_name)
    out_name = out_name.with_suffix(f".batch{out_name.suffix}")
    starfile.write(out, out_name)

    print(f"Created multiline parameters: {out_name}")

    return out_name
        


