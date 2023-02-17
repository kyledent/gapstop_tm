"""Setting up stopgap template matching."""

from .config import read_params, read_settings, read_wedgelist

def setup(rootdir, param_name, n_tiles=None, random_seed=None):
    """Setup data structures to run template matching.
    
    Parameters
    ----------
    rootdir: pathlib.Path or str
        Root directory containing simulation parameters and input- and
        output folders.
    param_name: str
        Filename of the input parameters.
    n_tiles: int
        Number of tiles the tomogram is decomposed into.
    random_seed: str (optional)
        Filename containing a random seed used for deterministic simulation
        setup during testing.
    """

    # read config files
    params    = read_params(rootdir / param_name)
    settings  = read_settings(rootdir / "tm_settings.txt")
    wedgelist = read_wedgelist(rootdir / s["inputdir"] / p["wedgelist_name"])

    # parse_tm_directories intentionally skipped
