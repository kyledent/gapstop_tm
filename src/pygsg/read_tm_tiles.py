"""Read tile/mask from mrcfile."""
import warnings
import numpy as np
import mrcfile

# warn since this feature is in contrast to how mrcfile treats data
msg = "Due to compatibility with gsg_read_tm_tiles, read_tm_tiles also " + \
      "transposes the extracted tile! This might change in the future."

def read_tm_tiles(p, o, ftype):
    """Read tile or mask as given by 'ftype'.

    Parameters
    ----------    

    o: dict-like
        Stopgap input/output (stopgap 'o').
    p: dict-like
        Stopgap parameters (stopgap 'p').
    ftype: string
        One of 'tomo' or 'mask' to specify reading of tomogram or mask.

    Returns
    -------
    out: numpy.ndarray
        Array with the tomogram tile or mask.
    """
    warnings.warn(msg, category=RuntimeWarning)

    if ftype == "tomo":
        fname = p["tomo_name"]
    elif ftype == "mask":
        fname = p["tomo_mask_name"]
    else:
        raise ValueError("Unknown file description: {}".format(ftype))

    if "full_tilesize" in o.keys():
        tilesize = tuple(o["full_tilesize"][0].astype("int"))
    else:
        tilesize = tuple(o["tilesize"][0].astype("int"))

    # extraction and pasting corners
    t = o["procnum"]
    # TODO
    # as long as o comes from matlab here the indices must be fixed for the
    # fact that matlab counts from 1 and indexing is inclusive like '[a,b]'
    # whereas in python it is '[a,b['. This leads to the fact that only the
    # start index has to be decremented!
    extract_start = o["c"]["es"][t].astype("int") - 1
    extract_end   = o["c"]["ee"][t].astype("int")
    paste_start   = o["c"]["ts"][t].astype("int") - 1
    paste_end     = o["c"]["te"][t].astype("int")

    with mrcfile.mmap(fname) as mrc:
        tile = np.ones(tilesize, dtype=np.float32) * mrc.header.dmean
        paste = tuple([slice(paste_start[i], paste_end[i]) for i in range(3)])
        extract = tuple([slice(extract_start[i], extract_end[i]) for i in range(3)])
        tile[paste] = mrc.data.T[extract]

    return tile
