segger
======

Cell segmentation for imaging-based spatial transcriptomics as graph-based transcript–cell assignment.

.. image:: ../segger_overview.png
   :alt: segger overview

.. epigraph::

   Segger is a graph neural network (GNN)-based method that formulates cell segmentation in imaging-based spatial transcriptomics (iST) as a problem of transcript–cell assignment. Rather than relying solely on geometric proximity, Segger assumes that a transcript belongs to a cell if it is consistent both with its local spatial context and with the gene expression programs that define cell identity, as captured in a shared latent representation.

   -- `Heidari, Moorman, et al. (2025) <https://www.biorxiv.org/content/10.1101/2025.03.14.643160v3>`_

.. note::

   This release uses `cuspa <https://github.com/NVIDIA/cuspa>`_, which we developed together with NVIDIA, to support atera-scale,
   billion-transcript whole-transcriptome datasets. It requires CUDA 13 and Python 3.13.

`Preprint <https://www.biorxiv.org/content/10.1101/2025.03.14.643160v3.full.pdf>`_ | `GitHub <https://github.com/dpeerlab/segger>`_

Contributing
------------

See `CONTRIBUTING.md <https://github.com/dpeerlab/segger/blob/main/CONTRIBUTING.md>`_.

Citation
--------

If you use segger in your research, please cite:

    Heidari, E., Moorman, A., et al. Segger: Fast and accurate cell segmentation of imaging-based spatial transcriptomics data. *bioRxiv* (2025). https://doi.org/10.1101/2025.03.14.643160

.. code-block:: bibtex

   @article{heidari2025segger,
     title={Segger: Fast and accurate cell segmentation of imaging-based spatial transcriptomics data},
     author={Heidari, Elyas and Moorman, Andrew and others},
     journal={bioRxiv},
     year={2025},
     doi={10.1101/2025.03.14.643160}
   }


.. toctree::
   :maxdepth: 3
   :hidden:

   installation
   how-to
   outputs
   common-issues
   api/index
   changelog
