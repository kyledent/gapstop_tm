from .parse_tm_directories import parse_tm_directories
from .refresh_wedgelist import refresh_wedgelist
from .refresh_templates import refresh_templates
from .prepare_parallel_tm import prepare_parallel_tm


class TMObject:
    def __int__(self, n_cores, p, s):
        self.n_cores = n_cores

        parse_tm_directories(self, p, s)
        refresh_wedgelist(self, p)
        refresh_templates(self, p)
        prepare_parallel_tm(self, p, s)
