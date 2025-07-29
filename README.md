# Gapstop(TM)

GPU Accelerated Python Stopgap for Template Matching

**gapstop** is able to leverage the power of GPU accelerated multi-node HPC
systems to be efficiently used for template matching. It speeds up template
matching by using a multiprocess-parallel layout and offloading the compute-
heavy correlation kernel to one or more accelerator devices per process
using [JAX](https://github.com/google/jax).

## Installation

Gapstop can be installled with pip:
```bash
pip install "gapstop @ git+https://gitlab.mpcdf.mpg.de/bturo/gapstop_tm.git"
```

### Dependencies

Gapstop requires the following dependencies:

* `jax` and `jaxlib`. A CPU-only version of gapstop can be readily
  installed by specifying the optional `[cpu]` dependency, e.g.:
  ```bash
  pip install "gapstop[cpu] @ git+https://gitlab.mpcdf.mpg.de/bturo/gapstop_tm.git"
  ```
  To use gapstop with cuda-support, specifying the dependency-label `cuda12` will
  automatically pull in jax with cuda support. For more information on GPU suppprt,
  please refer to the [jax documentation ](https://jax.readthedocs.io/en/latest).

## Usage

See `gapstop --help` for a short help message.

Run template matching:

```bash
gapstop run_tm [-n <num_tiles>] [--random-seed <random_seed>] param_name
```

For a more detailed introduction please have a look at the
[documentation](https://bturo.pages.mpcdf.de/gapstop_tm/index.html).
