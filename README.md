# segger

[![Release](https://img.shields.io/github/v/release/dpeerlab/segger)](https://github.com/dpeerlab/segger/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-Read%20the%20Docs-8CA1AF?logo=readthedocs&logoColor=white)](https://segger-segmentation.readthedocs.io/en/latest/)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org/)
[![CUDA 13](https://img.shields.io/badge/CUDA-13-76B900)](https://developer.nvidia.com/cuda-toolkit)
[![Powered by cuspa](https://img.shields.io/badge/powered%20by-cuspa-76B900)](https://github.com/NVIDIA/cuspa)

Cell segmentation for imaging-based spatial transcriptomics as graph-based transcript–cell assignment.

![segger overview](https://raw.githubusercontent.com/dpeerlab/segger/main/segger_overview.png)

> Segger is a graph neural network (GNN)-based method that formulates cell segmentation in imaging-based spatial transcriptomics (iST) as a problem of transcript–cell assignment. Rather than relying solely on geometric proximity, Segger assumes that a transcript belongs to a cell if it is consistent both with its local spatial context and with the gene expression programs that define cell identity, as captured in a shared latent representation.
>
> — [Heidari, Moorman, et al. (2025)](https://www.biorxiv.org/content/10.1101/2025.03.14.643160v3)

> [!NOTE]
> This release uses [`cuspa`](https://github.com/NVIDIA/cuspa), which we developed together with NVIDIA, to support atera-scale,
> billion-transcript whole-transcriptome datasets. It requires CUDA 13 and Python 3.13.

Full documentation - installation, quickstart, outputs, API reference, etc.:
[segger-segmentation.readthedocs.io](https://segger-segmentation.readthedocs.io/en/latest/)

## Installation

**segger** requires CUDA 13 and Python 3.13.

```bash
uv pip install segger
```

For conda, pixi, installing from source and older CUDA versions, see the [installation docs](https://segger-segmentation.readthedocs.io/en/latest/installation.html).

### Container

On HPC clusters, run the Docker image with Apptainer/Singularity. Pull it once (about 10-20 minutes), then run on a GPU node with `--nv`:

```bash
export APPTAINER_CACHEDIR=/path/to/cachedir
apptainer pull segger.sif docker://sailmskcc/segger:latest
apptainer exec --nv segger.sif segger --help
```

For Docker, see [Use a container](https://segger-segmentation.readthedocs.io/en/latest/installation.html#use-a-container).

## Usage

```bash
segger segment \
  -i /path/to/your/ist/data/ \
  -o /path/to/save/outputs/ \
  --export anndata boundaries  # optional (e.g. anndata, boundaries, xeniumranger, ...)
```

See [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb) for an end-to-end walkthrough.

If you run into a problem, first check the [GitHub issues](https://github.com/dpeerlab/segger/issues) and the [known issues](https://segger-segmentation.readthedocs.io/en/latest/common-issues.html) in the docs.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Preprint

[Heidari, E., Moorman, A., et al. Segger: Fast and accurate cell segmentation of imaging-based spatial transcriptomics data. *bioRxiv* (2026).](https://www.biorxiv.org/content/10.1101/2025.03.14.643160v3.full.pdf)

## Citation

If you use segger in your research, please cite:

```bibtex
@article{heidari2026segger,
  title={Segger: Fast and accurate cell segmentation of imaging-based spatial transcriptomics data},
  author={Heidari, Elyas and Moorman, Andrew and others},
  journal={bioRxiv},
  year={2026},
  doi={10.1101/2025.03.14.643160v3}
}
```
