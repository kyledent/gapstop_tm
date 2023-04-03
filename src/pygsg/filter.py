"""Generate filters for tile and template."""

import numpy as np


def _frequencyarray(shape, pixelsize):
    """Magnitude of n-dim fftfreq."""
    freqs = np.array(
        np.meshgrid(
            *[np.fft.fftshift(np.fft.fftfreq(n,pixelsize)) for n in shape],
            indexing='ij',
        )
    )
    return np.sqrt(np.sum(freqs**2, axis=0))
