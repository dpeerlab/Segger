segger export
==============

Positional arguments select which elements to write (default: ``anndata boundaries``):

- ``anndata`` — cell x gene table (``adata.h5ad``), obs indexed by cell id.
- ``transcripts-filtered`` — per-transcript cell assignments (``transcripts.parquet``), post-filtering.
- ``boundaries`` — one polygon per cell (``cell_boundaries.parquet``), GeoParquet.
- ``spatialdata`` — adds the above elements into an existing SpatialData Zarr store. See :doc:`../how-to`.
- ``xeniumranger`` — xenium-ranger compatible table (``xenium_transcript_assignment.csv`` and
  ``xenium_cell_boundaries.geojson``), plus the ``xeniumranger import-segmentation`` command to
  run after. See :doc:`../how-to`.

``sopa`` exports: ``anndata`` + ``boundaries`` (the default) is enough. There is an ongoing effort
to implement segger natively into `sopa <https://github.com/prism-oncology/sopa/issues/431>`_. Run
``segger export --help`` for the full list.

.. list-table::
   :header-rows: 1

   * - Flag
     - Default
     - Description
   * - ``-s, --segmentation-path``
     - *required*
     - Path to ``segger_segmentation.parquet``, written by ``segger segment`` (see :doc:`../outputs`).
   * - ``-i, --source-path``
     - None
     - The same IST dataset directory passed to ``segger segment -i`` (see :doc:`../how-to`).
       Needed for segger v0.2.0 outputs, which predate inline ``x``/``y``/``feature_name``
       columns, and for the ``xeniumranger`` element (raw transcript IDs and the import command).
   * - ``-o, --output-directory``
     - None
     - Directory the selected elements are written to. Required unless the only element being
       exported is ``spatialdata``.
   * - ``--sdata``
     - None
     - Existing SpatialData Zarr store to edit in place, e.g. built with ``spatialdata-io`` (see
       :doc:`../how-to`). Required for the ``spatialdata`` element.
   * - ``--sdata-transcripts-name``
     - transcripts
     - Existing points element in ``--sdata`` to append segger's columns to.
   * - ``--sdata-cell-boundaries-name``
     - cell_boundaries_segger
     - Shapes element segger's cell boundaries are written to.
   * - ``--sdata-table-name``
     - table_segger
     - Table element segger's AnnData is written to.
   * - ``--method``
     - delaunay
     - Cell-polygon method for boundaries (``delaunay`` or ``convex_hull``); recommended default.
   * - ``--chaikin-iterations``
     - 2
     - `Chaikin corner-cutting <https://www.cs.unc.edu/~dm/UNC/COMP258/LECTURES/Chaikins-Algorithm.pdf>`_
       iterations to round boundaries (``0`` disables).
   * - ``--include-all-transcripts``
     - unset
     - Overrides each element's default transcript filtering. Unset: ``anndata``, ``boundaries`` and
       ``transcripts-filtered`` use only transcripts segger's ``filtered`` column marks as kept;
       ``spatialdata`` and ``xeniumranger`` use all of them.
       ``--include-all-transcripts`` makes every element use all transcripts;
       ``--no-include-all-transcripts`` restricts every element to filtered ones.
   * - ``--min-counts``
     - 3
     - Minimum assigned transcripts a cell must have to be included in every element; transcripts of
       dropped cells get ``exceeds_min_counts=False`` and ``filtered=False``. Must be ``>= 3``, since
       boundaries need ``>= 3`` points.
