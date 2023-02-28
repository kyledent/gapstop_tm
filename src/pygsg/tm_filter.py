import numpy as np
from .check_param import check_param
from .generate_frequencyarray import generate_frequencyarray
from .generate_tm_wedgemask_slices import generate_tm_wedgemask_slices
from .generate_tm_exposure_filter import generate_tm_exposure_filter
from .generate_tm_ctf_filter import generate_tm_ctf_filter

class TMFilter:
    def __init__(self, p, o, s):

        print('Generating filters')

        self.calc_ctf = False
        self.calc_exposure = False
        self.calc_cosine = False

        if check_param(p, 'calc_ctf'):
            if hasattr(o.wedgelist, 'defocus') and hasattr(o.wedgelist, 'pixelsize'):
                self.calc_ctf = True
            else:
                raise AttributeError(f'{s.nn} ACHTUNG!!! Insufficient wedgelist information to calculate CTF filter!!!')

        if check_param(p, 'calc_exp'):
            if hasattr(o.wedgelist, 'exposure') and hasattr(o.wedgelist, 'pixelsize'):
                self.calc_exposure = True
            else:
                raise AttributeError(f'{s.nn} ACHTUNG!!! Insufficient wedgelist information to calculate exposure filter!!!')

        if np.any([self.calc_ctf, self.calc_exposure]):
            tmpl_size = o.tmpl_size
            freq_array = generate_frequencyarray(np.zeros((tmpl_size, tmpl_size, tmpl_size)), o.pixelsize)
            self.freq_array = np.fft.ifftshift(freq_array)

        self.wedge_idx = np.argwhere(np.array(o.wedgelist.tomo_num) == p.tomo_num)

        generate_tm_wedgemask_slices(o, self)

        self.tmpl_filt = self.bin_wedge * o.tmpl_bpf
        self.tile_filt = self.tile_bin_wedge * o.tile_bpf

        if self.calc_exposure:
            f = generate_tm_exposure_filter(o, self)
            f.tmpl_filt = self.tmpl_filt * self.exp_filt

        if self.calc_ctf:
            generate_tm_ctf_filter(o, self)
            self.tmpl_filt = self.tmpl_filt * self.ctf_filt
