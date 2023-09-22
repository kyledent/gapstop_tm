# Stopgap python

Port of the stopgap-matlab to python.

## Installation

```bash
git clone https://gitlab.mpcdf.mpg.de/bturo/sg_tm_gpu.git
pip install sg_tm_gpu/
```

Consider installation with `--user` or using a virtual environment.

## Usage

See `sg_tm --help` for a short help message.

Since currently the setup of the 'posf' data structures is done with
matlab, matlab's python engine must be installed.

Run template matching:

```bash
sg_tm -r <rootdir> -p <param_name> [-n <num_tiles>] \
      [--random-seed <random_seed>]
```

The selection of the `-n` parameter currently is not handled in a robust
way. It must be an integral multiple of the number the number of MPI ranks
times the number of allocated GPUs per rank.

### MPI support

When using multiple ranks with, e.g., slurm, by default all ranks will get
access to all allocated GPUs. Since jax by default allocates 90% of the GPU
memory (for each rank) this will lead to OOM errors. It is thus necessary to
either reduce the memory preallocation done by jax (see [here](
https://jax.readthedocs.io/en/latest/gpu_memory_allocation.html)) or bind
GPUs explicitly to ranks. With slurm this can, e.g., be achieved with
`--gpu-bind=[verbose,]per_task:X` to bind each rank to the number `X` of GPUs.

### Tiling

Different mechanism for tiling can be set in the settings file with the
'tiling' keyword. Valid values are 'legacy' (replicating the original matlab
source), 'legacy\_fix' (fixing a bug in the legacy tiling) and 'new' (a new
implementation that is more balanced than the legacy version). By default,
currently 'legacy\_fix' is set but the idea is to swith to new in the near
future.
