import numpy as np

def autocorreclation(vol, mask = 1):

    vol = vol * mask

    n_dims = vol.shape

    if n_dims == 1:
        fft_i = np.fft.fft
        ifft_i = np.fft.ifft
    elif n_dims == 2:
        fft_i = np.fft.fft2
        ifft_i = np.fft.ifft2
    else:
        fft_i = np.fft.fftn
        ifft_i = np.fft.ifftn
    
    ft = fft_i(vol)
    corr = ft * np.conj(ft)
    acf = np.real(ifft_i(corr))

    return acf