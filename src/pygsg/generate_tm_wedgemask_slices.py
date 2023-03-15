import numpy as np
from .rotate_structure import rotate_structure
from .crop_image import crop_image

def generate_tm_wedgemask_slices(o, f):

    tilt_angle = o.wedgelist[f.wedge_idx].tilt_angle
    n_tilts = tilt_angle.size

    max_tile = max(o.tilesize[[0, 2]])
    max_tile_cen = int(np.floor(max_tile / 2) + 1)

    img = np.zeros((max_tile, max_tile), 'single')
    img[:, max_tile_cen] = 1

    bpf_idx = o.tmpl_bpf.flatten() > 0

    f.slice_idx = np.zeros((n_tilts, 1))

    f.slice_weight = np.zeros((o.tmpl_size, o.tmpl_size, o.tmpl_size), 'single')
    weight = np.zeros((o.tmpl_size ** 3, 1), 'single')

    tile_bin_slice = np.zeros(o.tilesize[[0, 2]], 'single')

    for i in range(n_tilts):
        r_img = rotate_structure(np.insert(img, obj=max_tile, values=0, axis=1).T, rotation_angles=(tilt_angle, 0, 0))

        crop_r_img = np.single(crop_image(r_img, (o.tmpl_size, o.tmpl_size)) > np.exp(-2))
        slice_vol = np.fft.ifftshift(np.transpose(np.tile(crop_r_img, (1, 1, o.tmpl_size)), [0,2,1]))
        slice_idx = np.logical_and(slice_vol, bpf_idx)
        weight = weight + slice_idx
        f.slice_idx[i] = np.nonzero(slice_idx)

        r_img = np.fft.fftshift(np.fft.fft2(r_img))
        new_img = np.real(np.fft.ifft2(np.fft.ifftshift(crop_image(r_img, o.tilesize[[1, 3]]))))
        new_img = new_img / np.max(new_img)

        new_img = np.single(new_img > np.exp(-2))
        tile_bin_slice = tile_bin_slice + new_img

    tile_bin_slice = np.single(tile_bin_slice > 0)
    f.tile_bin_wedge = np.fft.ifftshift(np.transpose(np.tile(tile_bin_slice, (1, 1, o.tilesize[1])), [0, 2, 1]))

    weight = np.reshape(weight, (o.tmpl_size, o.tmpl_size, o.tmpl_size))
    w_idx = (weight > 0)

    f.slice_idx[w_idx] = 1 / weight[w_idx]

    f.tile_bin_wedge = np.single[w_idx]

    return f
