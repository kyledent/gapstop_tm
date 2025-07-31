"""Storage for gapstop."""
import os
import pathlib
import json

import numpy as np
import fasteners

class TileQueue:
    """Simple file-based tile management queue for parallel processesing."""
    def __init__(self, name, n, overwrite=True, n_iter=1):
        self.name = pathlib.Path(name)
        self.lock = fasteners.InterProcessLock(
            self.name.with_suffix(".lock")
        )
        with self.lock:
            if overwrite:
                queue = {
                    "pending": int("1"*n*n_iter, 2),
                    "finished": 0,
                    "skipped": 0,
                    "n_tiles": n,
                    "n_iter": n_iter,
                }
                with open(self.name, "w") as fp:
                    json.dump(queue, fp)
            else:
                # get unfinished items
                with open(self.name, "r") as fp:
                    queue = json.load(fp)
                n      = queue["n_tiles"]
                n_iter = queue["n_iter"]
                queue["pending"] = int("1"*n*n_iter, 2) - queue["finished"]
                with open(self.name, "w") as fp:
                    json.dump(queue, fp)

        self.n_tiles = n
        self.n_iter  = n_iter

    def _pop(self,n):
        t = []
        with self.lock:
            with open(self.name, "r") as fp:
                queue = json.load(fp)

            q  = queue["pending"]
            s  = queue["skipped"]
            while len(t) != n:
                ti = q.bit_length() - 1
                if ti < 0:
                    break
                q &= ~(1 << ti)
                if (s >> (ti%self.n_tiles)) & 1:
                    continue
                t.append(ti)

            queue["pending"] = q
            with open(self.name, "w") as fp:
                json.dump(queue, fp)

        return t

    def _finish(self, t, skipped=False):
        if not (isinstance(t, list) or isinstance(t, tuple)):
            t = [t]
        if not isinstance(skipped, bool):
            raise RuntimeError("skipped must be bool!")
        if not len(t) == 0:
            with self.lock:
                with open(self.name, "r") as fp:
                    queue = json.load(fp)
                    for ti in t:
                        queue["finished"] |= (1<<ti)
                        queue["skipped"]  |= (skipped<<(ti%self.n_tiles))
                with open(self.name, "w") as fp:
                    json.dump(queue, fp)

    def process(self, n, check=None):

        def _get_n(tiles=(), skipped=()):
            if len(tiles) == n:
                return tiles, skipped
            if check is None:
                return tuple(self._pop(n)), ()
            tn = self._pop(1)
            if len(tn) == 0:
                return tiles, skipped
            if check(tn[0]%self.n_tiles):
                return _get_n(tiles+(tn[0],), skipped)
            else:
                return _get_n(tiles, skipped+(tn[0],))
        
        t,s = _get_n()
        self._finish(s, skipped=True)
        while len(t) != 0:
            self._finish(s, skipped=True)
            yield [ti%self.n_tiles for ti in t], [ti//self.n_tiles for ti in t]
            self._finish(t)
            t,s = _get_n()

    @property
    def status(self):
        with open(self.name, "r") as fp:
            queue = json.load(fp)
        queue["pending"]  = queue["pending"].bit_count()
        queue["finished"] = queue["finished"].bit_count()
        queue["skipped"]  = queue["skipped"].bit_count()
        return queue

    def processed_tiles(self):
        with open(self.name, "r") as fp:
            queue = json.load(fp)
        n = self.n_tiles
        i = self.n_iter
        t = queue["finished"]
        s = queue["skipped"]
        c = sum([s<<j*n for j in range(i)]) | t
        if not n*i == c.bit_count():
            raise RuntimeError("Not all tiles have been consumed.")
        s += sum([s<<(j*n) for j in range(1,i)])
        p = c - s # tiles consumed and not skipped
        return np.unique(
            [i%n for i,v in enumerate(format(p,'b')[::-1]) if v == '1']
        )

class TiledDataset:
    """Dataset that is stored as tiles in the filesystem.

    Such Dataset rely on tiles being processed by single processes
    only. So no guards on parallel access are implemented here!
    """

    def __init__(self, name):
        """Initialize dataset."""
        self.name = pathlib.Path(name)
        self.name.mkdir(exist_ok=True, parents=True)

    def __setitem__(self, i, tile):
        """Write tile i."""
        np.savez(self.name / f"{i:d}", tile)

    def __getitem__(self, i):
        """Get tile i."""
        tname = self.name / f"{i:d}.npz"
        if not tname.exists():
            raise IndexError(f"tile {i} not in the dataset.")
        return np.load(tname)["arr_0"]

    def size(self):
        return len([n for n in os.listdir(self.name) if n.endswith(".npz")])

    def remove(self):
        for f in os.listdir(self.name):
            os.remove(self.name / f)
        self.name.rmdir()

class TileStore:
    """Storage of tiled maps."""

    def __init__(self, root):
        """Initialize store under root."""
        self.name      = pathlib.Path(root)
        self.datasets  = {}

        self.name.mkdir(parents=True, exist_ok=True)

    def __getitem__(self, k):
        return self.datasets[k]
                  
    def create_dataset(self, name):
        """Append a dataset to the store."""
        if name in self.datasets:
            raise ValueError(f"Dataset {name} already exists in store.")
        td = TiledDataset(self.name / name)
        self.datasets[name] = td
        return td

    def size(self, check=False):
        if len(self.datasets) == 0:
            return 0
        l = {k: v.size() for k,v in self.datasets.items()}
        err = f"Inconsistent number of tiles stored in datasets:\n{l}"
        l = set(l.values())
        if check:
            assert len(l) == 1, err
        return max(l)

    def remove(self):
        for d in self.datasets.values():
            d.remove()
        self.name.rmdir()
