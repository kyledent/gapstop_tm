from .parse_tm_directories import parse_tm_directories
from .refresh_wedgelist import refresh_wedgelist
from .refresh_templates import refresh_templates
from .prepare_parallel_tm import prepare_parallel_tm


class TMObject:
    def __init__(self, n_cores, p, s):
        self.n_cores = n_cores

        parse_tm_directories(p, self, s)
        refresh_wedgelist(p, self)
        refresh_templates(p, self, s)
        prepare_parallel_tm(p, self, s)
