# Changelog

## [1.1.0] - 2026-12-18

Adds support for 10x Atera, keeps the cells consistent across exported elements, and makes the
Docker image work with nf-core/spatialxe.

### Added
- `10x_atera` platform: reads Atera `transcripts.zarr.zip` and `cells.zarr.zip` directly (#123).
- `segger export`: an `exceeds_min_counts` column, folded into `filtered`, and for `spatialdata`
  a `segger_cell_id_assigned` column that is null where `filtered` is False (#124).
- Docker and Apptainer images ship `procps` and set `CUPY_CACHE_DIR`, so nf-core/spatialxe can run
  them (#119).

### Changed
- Xenium and Atera readers merge multiple nuclei in one cell into a single polygon: the concave
  hull of all nuclei, unioned with the nuclei. Single-nucleus cells are unchanged (#123).
- The Docker image no longer has a `segger` entrypoint: run
  `docker run <image> segger segment ...` (#119).
- When several platforms match an input directory, the error names them and asks for
  `--platform` (#126).
- Docs cite the bioRxiv preprint (v3) instead of the methods description PDF, which is removed.

### Fixed
- `segger export` elements share one set of cells: `--min-counts` (default 3) applies to all
  elements, not only `spatialdata` (#124).
- `segger segment` no longer fails on gene panels smaller than `--node-representation-dim`
  (default 128). Both PCAs cap their components to the numbers of genes and cells and warn when
  they do; the model width is unchanged (#121).

Thanks to @enric-bazz for reporting #120 and fixing it in #121, to @nilchia and @LazDaria for
reporting #122, and to @EliHei2 for the platform-detection idea in #64.

[1.1.0]: https://github.com/dpeerlab/segger/releases/tag/v1.1.0

## [1.0.0] - 2026-11-19

First stable release with `cuspa` acceleration, scaling to atera-scale datasets and integrating
with community tools like Sopa. It skips `v0.4.0-manuscript`: a pre-stable version used only for
the manuscript, which already included the `cuspa` acceleration that is now cleanly integrated here.

### Added
- `standard` input format for data prepared by other tools (e.g. Sopa), `segger segment --platform`
  to choose the input format, and `segger.segment()` for in-memory transcripts and boundaries (#107).
- `segger export xeniumranger`: transcript assignment CSV and boundary GeoJSON for
  `xeniumranger import-segmentation` (#89).
- `segger segment --export <elements>` runs `segger export` after segmentation (default `anndata`) (#110).
- PyPI packaging: package metadata, sdist contents and README image links are set up for publishing `segger` to PyPI (`uv pip install segger`) (#113).
- MIT license (#112).
- Docs: PyData theme, restructured how-to (#112), and a common-issues entry on rebuilding `cuspa`
  for multiple GPU architectures (#114).

### Changed
- cuSpatial is replaced by `cuspa` for point-in-polygon joins and by `fastquadtree` for quadtree
  tiling; tile indexing uses CSR pointers (#91).
- CUDA 13 / Python >=3.13 is the only supported install path. CUDA 12 users: use `v0.3.0` (#91).
- Lower memory: multiple meassures to lower memory footprint and support large vectors exceeding int32 (#91).
- The export element `transcripts` is renamed `transcripts-filtered` (#110).
- `segger export` smooths boundaries by default: `--chaikin-iterations` is now 2 (was 0) (#109).
- `segger segment` logs its main steps at INFO and keeps Lightning's logs for `--debug`.
  `scanpy>=1.13` is required (#111).

### Fixed
- Predict shows a progress bar with an estimated batch count and reaches 100% when done (#108, #115).
- Predict no longer crashes on empty batches and keeps the full graph off the GPU; label counting
  supports more than 2^31 entries on GPU (#115).
- `segger export transcripts-filtered` writes only the `filtered` transcripts by default (#112).
- `FastTripletSelector` no longer modifies the datamodule's cluster similarity tensor (#105).
- Warnings printed by `segger segment`: AnnData views modified in place, scanpy's deprecated
  `normalize_total(layer=...)`, and `torch.jit` and Lightning deprecation notices (#111).
- RAPIDS dependencies must be `>=26`, otherwise `uv` would resolve to empty placeholder wheels (#91).
- `gene_missing_strategy="remove"` and the `gene_corr_reference` raw-count and `genes_min_counts`
  checks (#91).

### Removed
- `--save-anndata` and `segger_anndata.h5ad`; use `segger export anndata` (#110).
- `--cells-boundaries-file` and `--nucleus-boundaries-file`; use `--boundaries` and `--transcripts` (#107).
- The cuda121 environment (#91).

Thanks to @Intron7 for `cuspa`, @jtetrea for the CSR tile indexing design, @alihamraoui
for the segger API, @lemonardo1 for the `FastTripletSelector` fix, and @aelhossiny for the
multi-GPU `cuspa` build.

[1.0.0]: https://github.com/dpeerlab/segger/releases/tag/v1.0.0

## [0.4.0-manuscript] - 2026-10-30

Pre-stable precursor of 1.0.0, branched off the main history; the version used for the revised manuscript.

[0.4.0-manuscript]: https://github.com/dpeerlab/segger/releases/tag/v0.4.0-manuscript

## [0.3.1] - 2026-10-14

Bugfixes and reader updates for the CUDA 12 install, released before the 0.4.0 move to
CUDA 13.

### Added
- `MerscopePreprocessor` reads Vizgen MERSCOPE datasets: `detected_transcripts.csv` or
  `transcripts.parquet`, cell/nucleus assignments, and cell/nucleus boundary parquets (#60).
- `CosMXPreprocessor` reads real NanoString CosMX exports: CSV or parquet transcripts,
  columns resolved by candidate names, and cell/nucleus polygons from masks (#63).
- `segger segment` options `--transcripts-cell-id`, `--cells-boundaries-file` and
  `--nucleus-boundaries-file` for a custom cell-assignment column and boundary files (#98).
- `--segmentation-mode {nucleus,cell}` on `segger segment` selects the
  segmentation used for training edges (#98).
- `imagecodecs` dependency for LZW-compressed TIFFs (#99).

### Changed
- `segger segment` creates the output directory if it's missing. Its parent must exist.

### Fixed
- Spatialdata export, which broke in 0.3.0 (#95).
- Export treats a missing `converged` column as True, so outputs from older versions still
  export (#95).
- `segger segment` drops cells without a matching boundary, and their transcripts, with a
  warning instead of failing an assert (#99).
- MultiPolygons and polygons with holes are reduced to the largest part's exterior ring
  before conversion (#99).
- `edge_index` is cast to int64 for all edge types, so uint32 indices from cudf/cuspatial
  no longer break partitioning (#99).

Thanks to @EliHei2 for the MERSCOPE and CosMX readers.

[0.3.1]: https://github.com/dpeerlab/segger/releases/tag/v0.3.1

## [0.3.0] - 2026-09-15

### Added
- `segger export spatialdata`: appends segger's per-transcript columns to an existing
  SpatialData store's `transcripts` element in place, and adds `cell_boundaries_segger`
  (shapes) and `table_segger` (table) elements. Element names are configurable with
  `--sdata-transcripts-name`, `--sdata-cell-boundaries-name`, and `--sdata-table-name`.
- `-i/--source-path` is now optional on `segger export`, falling back to joining source
  transcripts for legacy (pre-v0.2.0) segmentation outputs.
- `--min-counts` filter on `segger export`, enforced at `>= 3` for the `spatialdata` element
  since boundaries need at least 3 points.
- An optional `z` coordinate threaded through export and the training writer.
- Cell-boundary generation now runs in parallel across CPUs.
- Sphinx documentation on ReadTheDocs: installation, quickstart, outputs, API reference,
  and a common-issues page.

### Changed
- `segger segment` pins the Lightning Trainer to a single device by default, avoiding the
  crash multi-GPU SLURM allocations used to trigger.
- `export.py` relies directly on the `filtered` column instead of re-deriving it.

### Fixed
- Quadtree leaf boundaries now match cuSpatial's actual clamped scale.
- Spatialdata export: pre-existing segger columns are dropped before merging transcripts,
  and base-element transformations are propagated correctly.
- In-place spatialdata overwrite, and `row_index` is dropped from the written transcripts.
- Parallel boundary generation: fixed list unpacking and worker count.
- Spatialdata export elements are now written in place, avoiding a dask-expr crash.

Thanks to @enric-bazz for the initial SpatialData reader and writer code; to @EliHei2
for the export CLI, the boundary constructor, and the AnnData table export; to
@mossishahi for the initial AnnData export and boundary writers; to @MeyerBender for
critical feedback on the implementation design; and to @quentinblampey and
@alihamraoui for feedback on SOPA and dependency tracking.

[0.3.0]: https://github.com/dpeerlab/segger/releases/tag/v0.3.0

## [0.2.0] - 2026-08-21

First tagged release. Marks the current `main` state of the segger pipeline.

### Added
- Command-line interface (`segger`), with a `segment` entry point.
- `segger export` for scverse-compatible output, including a SOPA export path.
- `--save_anndata` option to export an AnnData object from the segmentation output
  (written as `adata.h5ad`).
- Cell-boundary generation via Delaunay pruning, with a configurable `connectivity`
  parameter; optional boundary smoothing (off by default).
- `--debug` mode with predict-only and segment-only stages, plus extensive debug
  checkpoints and logging throughout prediction and segmentation.
- `convergence` column and `max_iter` callback for `threshold_li`; configurable
  quantile fill for genes that fail to converge.
- Positional-embedding and embedding-normalization flags; morphology
  representation option.
- Batched segmentation-graph construction for large inputs.

### Changed
- Threshold calculation reworked into an iterative loop; `group_by`-based
  thresholding (~5x speedup); default fill changed to Q50 for non-converged genes.
- Lowered default cell-expansion ratio; refactored the segmentation writer and CLI.
- RMM/NVIDIA allocators are configured only when running the CLI.

### Fixed
- Handle shapely errors from invalid polygons.
- Tiling: fall back to a smaller margin instead of dropping tiles.
- CLI argument bugs; corrected the `segment --debug` default; removed
  un-segmented transcripts from threshold calculations.
- `quadtree.py` max-depth handling.

[0.2.0]: https://github.com/dpeerlab/segger/releases/tag/v0.2.0
