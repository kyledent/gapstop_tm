"""pygssg common utils."""
import pathlib

import mrcfile
import emfile
import numpy as np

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
