"""Calculate flcf-scores.

This module provides the public API `stopgap_parallel_tm` which provides
the score calculation. This functionality is batched over a number of
tiles given by available accelerator devices.
"""
import pathlib
from functools import partial

import jax.numpy as np
from jax import vmap, pmap, lax

from .read_tm_tiles import read_tm_tiles
from .rotation import rotate_volume

def _get_padsize(tile, padded_size):
    """Non-jittable calculation of per-tile padsize.

    Computing the padsize from the target tilesize and the size of the template
    cannot be done inside a jit since the padsize would be depending on a
    traced array.
    """
    pad    = np.array(padded_size) - np.array(tile.shape)
    after  = pad // 2
    before = after + ( pad % 2 )
    # the following looks a little overly complicated but like this it
    # works equally for jax.DeviceArray as well as numpy.ndarray
    return tuple([(i.item(), j.item()) for i,j in zip(before, after)])
    
def _normalize_under_mask(vol, mask):
    """Normalize ref[mask] to standard normal distribution."""

    m = np.nanmean(np.where(mask > 0, vol, np.nan))
    s = np.nanstd(np.where(mask > 0, vol, np.nan), ddof=1)
    vol = vol - m
    vol = vol / s
    return vol * mask;

def _autocorrelation(vol, mask=None):
    
    if not mask is None:
        vol = vol * mask

    # compute autocorrelation function
    ft   = np.fft.fftn(vol)
    corr = ft * np.conj(ft)
    acf  = np.real(np.fft.ifftn(corr))

    # shift and rescale
    acf = np.fft.ifftshift(acf) / acf[0,0,0]

    return acf

def _calculate_flcf(mref, mask, conjTarget, conjTarget2):
    """Calculate fast local correlation function.

    Original documentation:
    A function to calculate the "Roseman" style fast-local correlation
    function (doi:10.1016/S0304-3991(02)00333-9). The exact derivation I used
    comes from a combination of (doi:10.1016/S0304-3991(02)00333-9) and
    DYNAMO.

    Parameters
    ----------
    mref: array-like
        Masked and normalized reference; this has mean 0 and stdev
        1 for the pixels under the mask. 
    mask: array-like
        Mask applied to reference.
    conjTarget: array-like
        The complex conjugate of the Fourier transform of the target.
    conjTarget2: array-like
        The complex conjugate of the Fourier transform of the square of
        the target. 
    
    Returns
    -------
    out: jax.DeviceArray
        Map with correlation coefficients.
    """

    boxsize = np.array(mref.shape)
    n_pix = np.sum(mask)

    # Calculate initial Fourier transforms
    mref = np.fft.fftn(mref)
    mask = np.fft.fftn(mask)

    # Calculate numerator of equation
    numerator = np.real(np.fft.ifftn(mref * conjTarget))

    # Calculate denominator in three steps
    sigma_a = np.real(np.fft.ifftn(mask * conjTarget2) / n_pix)
    sigma_b = np.real(np.fft.ifftn(mask * conjTarget) / n_pix)**2
    denominator = n_pix * np.sqrt(sigma_a - sigma_b)

    # Shifted FLCL map
    cc_map = np.real(numerator / denominator)

    # Calculate map and do a much of flips to get orientation correct...
    cen    = np.floor(boxsize / 2).astype(int) + 1
    cc_map = np.flip(cc_map)
    cc_map = np.roll(cc_map, cen, (0,1,2))

    return cc_map

@partial(
    vmap,
    in_axes=(None,) * 7 + (0, None),
    out_axes=(None,0),
)
def _calculate_scores(
    euler,
    tmpl,
    mask,
    padsize,
    conj_tile,
    conj_tile2,
    tmpl_filt,
    pr_tmpl = None,
    scoring_fcn = None,
):
    """Computing scores mapped over angles and noise-maps."""

    # Rotate volumes
    rot_tmpl = rotate_volume(tmpl, euler)
    rot_mask = rotate_volume(mask, euler)
    rot_mask = np.where(rot_mask < np.exp(-2.0), 0.0, rot_mask)

    # Filter rotated template
    rot_tmpl = np.real(np.fft.ifftn(np.fft.fftn(rot_tmpl) * tmpl_filt))

    # Pad rotated volumes
    rot_tmpl = np.pad(rot_tmpl, padsize)
    rot_mask = np.pad(rot_mask, padsize)

    # Normalize under mask
    rot_tmpl = _normalize_under_mask(rot_tmpl, rot_mask)

    # Calculate CC
    score_map = _calculate_flcf(rot_tmpl, rot_mask, conj_tile, conj_tile2)

    # Calculate SCF
    if scoring_fcn == "scf":
        acf         = _autocorrelation(rot_tmpl, rot_mask)
        acf         = _normalize_under_mask(acf, rot_mask)
        conj_score  =  np.conj(np.fft.fftn(score_map))
        conj_score2 =  np.conj(np.fft.fftn(score_map**2))
        score_map   = _calculate_flcf(acf, rMask, conj_score, conj_score2)

    # Calculate noise correlation
    noise_map = np.zeros_like(score_map)[np.newaxis,:]
    if not pr_tmpl is None:
        # Rotate and filter
        rra_tmpl = rotate_volume(pr_tmpl, euler)
        rra_tmpl = np.real(np.fft.ifftn(np.fft.fftn(rra_tmpl) * tmpl_filt))
        rra_tmpl = np.pad(rra_tmpl, padsize)

        # Normalize under mask
        rra_tmpl = _normalize_under_mask(rra_tmpl, rot_mask)

        # Calculate CC
        noise_map = _calculate_flcf(rra_tmpl, rot_mask, conj_tile, conj_tile2)

    return score_map, noise_map

def _prepare_tiles_tm(tile, tile_filt, apply_laplacian=False):
    """Prepare tiles tm without posf interface."""

    if apply_laplacian:
        tile = del2(tile)

    ft_tile = np.fft.fftn(tile)

    # Apply filter
    ft_tile   = ft_tile * tile_filt
    ft_tile   = ft_tile.at[0,0,0].set(0)
    filt_tile = np.real(np.fft.ifftn(ft_tile))

    conj_tile  = np.conj(ft_tile)
    conj_tile2 = np.conj(np.fft.fftn(filt_tile**2))

    return conj_tile, conj_tile2

@partial(
    pmap,
    in_axes=(0,) + (None,) * 10,
    static_broadcasted_argnums=[4,8,9],
)
def _stopgap_parallel_tm(
    tile,
    ang_list,
    tmpl,
    mask,
    padsize,
    tmpl_filt,
    tile_filt,
    pr_tmpl,
    scoring_fcn,
    apply_laplacian,
):
    """Score calculation batched over tiles."""

    conj_tile, conj_tile2 = _prepare_tiles_tm(
        tile,
        tile_filt,
        apply_laplacian,
    )

    # scores as function of angles
    eval_scores = lambda x: _calculate_scores(
        x,
        tmpl,
        mask,
        padsize,
        conj_tile,
        conj_tile2,
        tmpl_filt,
        pr_tmpl,
        scoring_fcn,
    )

    zeros  = np.zeros_like(tile)

    def _agg(carry, i):
        """scan-collate scores/angles/noise with lax.scan."""
        scores, angles, noise = carry
        scores_, noise_ = eval_scores(ang_list[i])
        scores_  = lax.max(scores_, scores)
        max_idx   = lax.argmax(np.stack([scores, scores_]), 0, np.int32)
        angles_  = np.where(max_idx == 1, i, angles)
        noise_, _  = lax.scan(
            lambda a,b: (lax.max(a,b), None),
            zeros-2,
            np.vstack([noise[np.newaxis,:], noise_])
        )
        return (scores_, angles_, noise_), None

    # init scan with (scores, angles, noise)
    init   = (zeros-2, zeros.astype(np.int32)-1, zeros-2)
    (scores, angles, noise), _ = lax.scan(_agg, init, np.arange(len(ang_list)))

    # apply noise corrections
    scores_raw = scores
    if not pr_tmpl is None:
        scores = (scores - noise) / ( 1.0 - noise )
        scores = np.where(scores > 0, scores, 0)

    return scores, angles, noise, scores_raw

def stopgap_parallel_tm(p, o, s, f, tile_nums):
    """Dispatch score calculation over a batch of tiles.

    Parameters
    ----------
    p: dict-like
        stopgap p.
    o: dict-like
        stopgap o.
    s: dict-like
        stopgap s.
    f: dict-like
        stopgap f.
    tile_nums: list-like
        Batch of tile indices to process in batch.

    Returns
    -------
    score_map: jax.DeviceArray
        Array with (noise-corrected) correlation coefficients.
    angle_map: jax.DeviceArray
        Array with angles for maximal correlation coefficients.
    noise_map: jax.DeviceArray
        Array with maximal noise correction coefficients.
    raw_score_map: jax.DeviceArray
       Raw (uncorrected) correlation coefficients.
    """
    # batch of tiles
    tiles = []
    for t in tile_nums:
      o["procnum"] = t # TODO: legacy nameing 'procnum' should go away
      tiles.append(read_tm_tiles(p, o, "tomo").T)
    tiles = np.stack(tiles)

    # prepare data
    # TODO: fix transposition issue once matlab setup is gone
    angles          = np.array(o["ang"][0].T)
    tmpl            = np.array(o["tmpl"][0].T)
    mask            = np.array(o["mask"][0].T)
    tilesize        = np.array(o["tilesize"][0][[2,1,0]]).astype(int)
    tile_filt       = np.array(f["tile_filt"].T)
    tmpl_filt       = np.array(f["tmpl_filt"].T)
    scoring_fcn     = s["scoring_fcn"]
    noise_corr      = o["noise_corr"]
    apply_laplacian = p["apply_laplacian"]
    padsize         = _get_padsize(tmpl, tilesize)
    if noise_corr:
        pr_tmpl = np.stack([np.array(pr.T) for pr in o["pr_tmpl"][0]])
    else:
        pr_tmpl = None

    score_map, angle_map, noise_map, scores_raw = _stopgap_parallel_tm(
        tiles,
        angles,
        tmpl,
        mask,
        padsize,
        tmpl_filt,
        tile_filt,
        pr_tmpl,
        scoring_fcn,
        apply_laplacian,
    )

    return score_map, angle_map, noise_map, scores_raw
