"""pygssg common utils."""
import pathlib

import mrcfile
import emfile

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

def write_volume(fname, vol):
    """Write volume as cryo file."""

    if isinstance(fname, str):
        fname = pathlib.Path(fname)

    ext = fname.suffix
    if ext == ".em":
        emfile.write(fname, vol, overwrite=True)
    elif ext in [".mrc", ".rec"]:
        mrcfile.write(fname, vol, voxel_size=1, overwrite=True)
    else:
        raise ValueError("Uknown file format: {}".format(ext))
