import numpy as np

def calculate_flcf(mref, mask, conjTarget, conjTarget2):

    boxsize = mref.size
    n_pix = np.sum(mask)

    mref = np.fft.fftn(mref)
    mask = np.fft.fftn(mask)

    numerator = np.real(np.fft.ifftn(mref * conjTarget))

    sigma_a = np.real(np.ifftn(mask * conjTarget2)  / n_pix)
    sigma_b = np.real(np.ifftn(mask * conjTarget) / n_pix) ** 2
    denominator = n_pix * np.sqrt(sigma_a - sigma_b)

    cc_map = np.real(numerator / denominator)

    cen = np.floor(boxsize / 2) + 1
    cc_map = np.flip(np.flip(np.flip(cc_map, 1), 2), 3)
    cc_map = np.roll(cc_map, cen)

    return cc_map