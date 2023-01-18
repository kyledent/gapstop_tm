import numpy as np
import starfile


def refresh_wedgelist(p, o):
    o.wedgelist = starfile.read(f'{p.rootdir + o.inputdir}/{p.wedgelist_name}')

    if not np.all(o.wedgelist.pixelsize == o.wedgelist[0].pixelsize):
        raise ValueError('ACHTUNG!!! Not all pixelsizes in wedgelist are the same')

    o.pixelsize = o.wedgelist[0].pixelsize * p.binning
    o.unbinned_pixelsize = o.wedgelist[0].pixelsize
