.. gapstop documentation master file, created by
   sphinx-quickstart on Fri Nov 10 11:07:02 2023.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

:html_theme.sidebar_secondary.remove:

.. toctree::
   :maxdepth: 1
   :hidden:

   User Guide <usage>
   Tutorial <tutorials/index>
   Installation <installation>


********************
**GAPSTOP**:sup:`TM` 
********************


GPU-Accelerated Python STOPgap for Template Matching
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^


**GAPSTOP** is able to leverage the power of GPU accelerated multi-node HPC
systems to be efficiently used for template matching. It speeds up template
matching by using an MPI-parallel layout and offloading the compute-heavy
correlation kernel to one or more accelerator devices per MPI-process
using `jax <https://github.com/google/jax>`_.




Usage
-----

See ``gapstop --help`` for a short help message.

For a more detailed introduction please have a look at the :ref:`usage`.

* :ref:`genindex`
* :ref:`search`
