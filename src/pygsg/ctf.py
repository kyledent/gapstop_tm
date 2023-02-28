import numpy as np


def ctf(df, pshiftdeg, famp, cs, evk, f):
    df *= 1e4
    cs *= 1e7
    pshift = pshiftdeg * np.pi / 180

    h = 6.62606957e-34
    c = 299792458
    erest = 511000
    v = evk * 1000
    echarge = 1.602e-19
    lmda = (c * h) / np.sqrt(((2 * erest) + v ** 2) * (echarge ** 2) ) * 10 ** 10

    w = (1 - (famp ** 2)) ** 0.5

    v = (pi * lmda * f ** 2) * (df - 0.5 * lmda ** 2 * f ** 2 * cs) + pshift
    return w * np.sin(v) + famp * np.cos(v)