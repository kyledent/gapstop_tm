.. gapstop documentation master file, created by
   sphinx-quickstart on Fri Nov 10 11:07:02 2023.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to GAPSTOP's documentation!
===================================

**GAPSTOP**:sup:`TM` is GPU-Accelerated Python STOPgap for
Template Matching.

**GAPSTOP** is able to leverage the power of GPU accelerated multi-node HPC
systems to be efficiently used for template matching. It speeds up template
matching by using an MPI-parallel layout and offloading the compute-heavy
correlation kernel to one or more accelerator devices per MPI-process
using `jax <https://github.com/google/jax>`_.

Installation
------------

GAPSTOP can be installled with pip:

.. code-block:: Bash

   pip install "gapstop @ git+https://gitlab.mpcdf.mpg.de/bturo/gapstop_tm.git"

Dependencies
^^^^^^^^^^^^

Beside some python-only dependencies that can be handled automatically by pip,
gapstop explicitly depends on:

* MPI and an MPI-enabled version of HDF5. When available, ``mpi4py`` and
  ``h5py`` will be installed automatically by pip. In order for the build-process
  to pick up the correct installation, some custom configuration might be
  necessary, please refer to the `h5py docs
  <https://docs.h5py.org/en/latest/build.html#custom-installation>`_

* GAPSTOP depends on jax. Please refer to the
  `jax documentation <https://jax.readthedocs.io/en/latest>`_ for
  information on the installation of jax on your system. A CPU-only version of
  gapstop can be installed by specifying the optional ``[cpu]`` dependency,
  e.g.:

  .. code-block:: Bash

     pip install "gapstop[cpu] @ git+https://gitlab.mpcdf.mpg.de/bturo/gapstop_tm.git"

Usage
-----

See ``gapstop --help`` for a short help message.

For a more detailed introduction please have a look at the :ref:`usage`.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   usage

* :ref:`genindex`
* :ref:`search`
