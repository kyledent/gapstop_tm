import numpy as np
from scipy.interpolate import interp1d
from .generate_frequencyarray import generate_frequencyarray
from .calculate_1d_crop_idx import calculate_1d_crop_idx
from .ctf import ctf


def generate_tm_ctf_filter(o, f):
    f.full_size = np.max((o.wedgelist.tomo_x, o.wedgelist.tomo_y, o.wedgelist.tomo_z))

    f.freq_1d_full = generate_frequencyarray(np.zeros((1, f.full_size)), o.pixelsize)

    freq_1d_crop = generate_frequencyarray(np.zeros((1, f.full_size)), o.pixelsize)

    f.freq_1d_full = freq_1d_crop[o.tmpl_cen:o.tmpl_size]

    f.fcrop_idx = calculate_1d_crop_idx(f.full_size, o.tmpl_size)

    n_ang = np.shape(o.wedgelist[f.wedge_idx].defocus, 1)

    if not hasattr(o.wedgelist[f.wedge_idx], 'pshift'):
        pshift = np.zeros((n_ang, f.full_size))
    else:
        pshift = np.tile(o.wedgelist[f.wedge_idx].pshift, (1, f.full_size))

    famp = o.wedgelist[f.wedge_idx].amp_contrast
    cs = o.wedgelist[f.wedge_idx].cs
    evk = o.wedgelist[f.wedge_idx].voltage

    full_freq = np.tile(f.freq_1d_full, (n_ang, 1))
    def_array = np.tile(o.wedgelist[f.wedge_idx].defocus, (1, f.full_size))
    full_ctf = np.abs(ctf(def_array, pshift, famp, cs, evk, full_freq))

    f_idx = np.tile(f.fcrop_idx, (n_ang, 1))
    ft_ctf = np.fft.fft(full_ctf, (), 2)
    crop_shape = (n_ang, o.tmpl_size)
    crop_ft_ctf = np.transpose(ft_ctf[f_idx], crop_shape) * (o.tmpl_size / f.full_size)
    crop_ctf = np.real(np.fft.ifft(crop_ft_ctf, (), 2))

    f.crop_ctf = crop_ctf[:, o.tmpl_cen, o.tmpl_size]

    ctf_filt = np.zeros((o.tmpl_size, o.tmpl_size, o.tmpl_size), 'single')

    for i in range(n_ang):
        F = interp1d(f.freq_1d_full, f.crop_ctf[i], kind='cubic', fill_value='extrapolate')
        interp = F(f.freq_array(f.slice_idx[i]))

        ctf_filt[f.slice_idx[i]] = ctf_filt[f.slice_idx[i]] + interp

    ctf_filt[np.isnan(ctf_filt)] = 0
    f.ctf_filt = ctf_filt * f.slice_weight

    return f