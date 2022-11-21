"""Port of gsg_prepare_tiles_tm."""
import jax.numpy as np

from .del2 import del2

def prepare_tiles_tm(p, f, tile):
    """Prepare tile for template matching."""

    if "apply_laplacian" in p.keys() and p["apply_laplacian"]:
        tile = del2(tile)

    ft_tile = np.fft.fftn(tile)

    # Apply filter
    ft_tile   = ft_tile * f["tile_filt"]
    ft_tile   = ft_tile.at[0,0,0].set(0)
    filt_tile = np.real(np.fft.ifftn(ft_tile))

    # Store results
    v = {
        "tile":      tile,
        "ft_tile":   ft_tile,
        "conjTile":  np.conj(ft_tile),
        "conjTile2": np.conj(np.fft.fftn(filt_tile**2)),
    }

    return v
