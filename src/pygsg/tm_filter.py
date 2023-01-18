from .check_param import check_param


class TMFilter:
    def __init__(self, p, o, s):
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
