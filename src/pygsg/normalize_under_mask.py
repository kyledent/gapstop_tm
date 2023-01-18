import numpy as np

def normalize_under_mask(ref, mask):

    m_idx = mask > 0
    n_pix = np.sum(mask)

    m = np.mean(ref[m_idx])
    s = np.std(ref[m_idx])

    ref = ref - m
    ref = ref / s
    ref = ref * mask

    return ref, n_pix, m_idx