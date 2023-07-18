"""Setting up stopgap template matching."""

from .config import read_config, read_wedgelist, read_angles
from .prepare_template import get_template_and_mask
from .dd import compute_tiles
from .filter import generate_bpf
from .pr import init_phase_randomization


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
    params    = read_config(rootdir, param_name)
    rootdir   = params["rootdir"]
    wl_name   = rootdir / params["inputdir"] / params["wedgelist_name"]
    ang_name  = rootdir / params["inputdir"] / params["anglist_name"]
    wedgelist = read_wedgelist(wl_name)
    angles    = read_angles(ang_name)
    # TODO: decide where these go; was part of gsg_refresh_wedgelist (would be
    # read_wedgelist now) but should move somewhere more transparent
    #o.pixelsize = o.wedgelist(1).pixelsize.*p.binning;
    #o.unbinned_pixelsize = o.wedgelist(1).pixelsize;

    # parse_tm_directories functionality integrated in read_config now

    tmpl, mask = get_template_mask(params)
    # TODO: decide what to do with o.tmpl_size (is tmp.shape[3]; was part of
    # gsg_refresh_templates; get_template_mask now)

    c, tilesize = compute_tiles(params, n_tiles, tmpl)

    tmpl_bpf, tile_bpf = generate_bpf([tmpl.shape, tilesize], params)

    pr_tmpl = init_phase_randomization(tmpl, tmpl_bpf, params)
