import numpy as np
from .check_param import check_param
def initialize_phase_randomization(p, o):
    if check_param(p, 'noise_corr'):
        o.noise_corr = p.noise_corr
    else:
        o.noise_corr = 0

    if o.noise_corr:
        print("Initialize parameters for phase-randomization...")
        o.pt_idx = np.nonzero(o.tmpl_bpf)
        o.n_pt_pix = o.pt_idx[0].size

        # o.pr_tmpl = ?

        ft = np.fft.fftn(o.tmpl[0])
        amp = np.abs(ft[o.pt_idx])
        phase = np.exp(1j * np.angle(ft[o.pt_idx]))

        o.pr_tmpl = np.zeros(o.noise_corr)

        for j in range(o.noise_corr):
            # Mersenne Twister random generator
            rng = np.random.MT19937(np.round(o.rseed/j))
            r_idx = o.pt_idx[rng.permutation(o.n_pt_pix)]

            ftTmpl = np.zeros((o.tmpl_size, ) * 3, 'single')
            ftTmpl[r_idx] = amp * phase
            o.pr_tmpl[j] = np.real(np.fft.ifftn(ftTmpl))

    return o