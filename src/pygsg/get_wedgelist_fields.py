def get_wedgelist_fields():
    return [
        ['tomo_num', 'num', 'single'],
        ['pixelsize', 'num', 'single'],
        ['tomo_x', 'num', 'single'],
        ['tomo_y', 'num', 'single'],
        ['tomo_z', 'num', 'single'],
        ['z_shift', 'num', 'single'],
        ['tilt_angle', 'num', 'array'],
        ['defocus', 'num', 'array'],
        ['defocus1', 'num', 'array'],
        ['defocus2', 'num', 'array'],
        ['astig_ang', 'num', 'array'],
        ['pshift', 'num', 'array'],
        ['exposure', 'num', 'array'],
        ['voltage', 'num', 'single'],
        ['amp_contrast', 'num', 'single'],
        ['cs', 'num', 'single'],
    ]
