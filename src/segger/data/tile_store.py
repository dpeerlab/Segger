from __future__ import annotations

from pathlib import Path
import logging
import os
import shutil

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from .csr import index_to_ptr
from .tiling import Tiling
from ..io import TrainingTranscriptFields

logger = logging.getLogger(__name__)


class TileStore:
    """Node columns grouped by tile: tile `i` is rows `ptr[nt][i]:ptr[nt][i+1]`.

    This is the only thing the tile datasets read from. The in-memory backend
    reorders the columns once (in place in `nodes`), so a tile is a contiguous
    slice. A disk backend only has to keep `ptr`, `n_tiles`, `span` and `read`.

    Parameters
    ----------
    nodes : {'tx': {...}, 'bd': {...}}
        Columns per node type, as returned by `setup_nodes`. Both need 'pos';
        'tx' also has 'bd_idx' (row of its 'bd', -1: none). Reordered in place;
        `bd_idx` is remapped to the new 'bd' order.
    tiling : Tiling
        Assigns each node to a tile (-1 is an error: tiles cover all nodes).
    """

    def __init__(self, nodes: dict[str, dict[str, torch.Tensor]], tiling: Tiling):
        self.nodes = nodes
        self.n_tiles = len(tiling.tiles)
        self.ptr, self.perm, self._ptr = {}, {}, {}
        for nt in ('bd', 'tx'):
            cols = nodes[nt]
            ptr, perm = index_to_ptr(tiling.label(cols['pos']), n_buckets=self.n_tiles)
            perm = perm.long()
            for name in cols:
                cols[name] = cols[name][perm]
            self.ptr[nt], self.perm[nt] = ptr, perm
            self._ptr[nt] = ptr.tolist()

        # bd_idx pointed at the old bd order
        new_pos = torch.empty_like(self.perm['bd'])
        new_pos[self.perm['bd']] = torch.arange(len(new_pos))
        bd_idx = nodes['tx']['bd_idx']
        nodes['tx']['bd_idx'] = torch.where(
            bd_idx >= 0, new_pos[bd_idx.long().clamp(min=0)], -1
        ).to(bd_idx.dtype)

    def sizes(self, nt: str) -> torch.Tensor:
        """Number of nodes in each tile."""
        return self.ptr[nt].diff()

    def span(self, nt: str, tile: int) -> tuple[int, int]:
        """Row range `[start, end)` of `tile`."""
        return self._ptr[nt][tile], self._ptr[nt][tile + 1]

    def read(
        self,
        nt: str,
        tiles: list[int],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Row ids and columns of the nodes in `tiles`.

        `tiles` ascend, so the ids ascend too: a node's position in `ids` is
        its local index, and `searchsorted` maps global to local ids.
        """
        ids = torch.cat([torch.arange(*self.span(nt, t)) for t in tiles])
        return ids, {k: v[ids] for k, v in self.nodes[nt].items()}


class DiskTileStore(TileStore):
    """`TileStore` whose transcript columns live in parquet on disk.

    Built by `build_disk_store`: 'tx' rows (`transcript_columns` output, with
    the cell encoding remapped to the tile-ordered 'bd' rows) are stored in
    tile order, so a tile is a contiguous slice read on demand; 'bd' (one
    row per cell) stays in memory. Reads use pyarrow, not polars: polars'
    thread pool deadlocks in dataloader workers forked after the parent used
    it. Each process opens the files itself, on first read.
    """

    def __init__(
        self,
        directory: Path,
        tx_ptr: torch.Tensor,
        bd_nodes: dict[str, torch.Tensor],
        bd_ptr: torch.Tensor,
        bd_perm: torch.Tensor,
    ):
        self.directory = Path(directory)
        self.nodes = {'bd': bd_nodes}
        self.n_tiles = len(tx_ptr) - 1
        self.ptr = {'tx': tx_ptr, 'bd': bd_ptr}
        self._ptr = {nt: p.tolist() for nt, p in self.ptr.items()}
        self.perm = {'bd': bd_perm}
        # every row group of every file, in row order: (file, group, first row)
        self._files = sorted(self.directory.glob('*.parquet'))
        self._groups = [
            (f, g, md.row_group(g).num_rows)
            for f, path in enumerate(self._files)
            for md in [pq.read_metadata(path)]
            for g in range(md.num_row_groups)
        ]
        self._group_start = np.cumsum([0] + [n for *_, n in self._groups])
        self._schema = pq.read_schema(self._files[0])
        self._handles, self._pid = None, None

    def _handle(self, f: int) -> pq.ParquetFile:
        if self._pid != os.getpid():
            self._handles, self._pid = {}, os.getpid()
        if f not in self._handles:
            self._handles[f] = pq.ParquetFile(self._files[f])
        return self._handles[f]

    def _read_rows(self, start: int, end: int) -> pa.Table:
        """Rows `[start, end)`, from the row groups that hold them."""
        g0 = int(np.searchsorted(self._group_start, start, 'right')) - 1
        g1 = int(np.searchsorted(self._group_start, end, 'left'))
        by_file = {}
        for f, g, _ in self._groups[g0:g1]:
            by_file.setdefault(f, []).append(g)
        table = pa.concat_tables(
            self._handle(f).read_row_groups(gs) for f, gs in by_file.items()
        )
        return table.slice(start - int(self._group_start[g0]), end - start)

    def read(self, nt, tiles):
        if nt != 'tx':
            return super().read(nt, tiles)
        spans = [self.span(nt, t) for t in tiles]
        ids = torch.cat([torch.arange(s, e) for s, e in spans])
        # neighboring tiles are often adjacent in tile order: one read per run
        runs = []
        for s, e in spans:
            if runs and runs[-1][1] == s:
                runs[-1][1] = e
            else:
                runs.append([s, e])
        table = pa.concat_tables(
            [self._schema.empty_table()]
            + [self._read_rows(s, e) for s, e in runs if e > s]
        )
        return ids, arrow_transcript_tensors(table)


_SIGNED = {np.dtype(u): np.dtype(i) for u, i in [
    (np.uint8, np.int16), (np.uint16, np.int32), (np.uint32, np.int64), (np.uint64, np.int64),
]}


def arrow_transcript_tensors(table: pa.Table) -> dict[str, torch.Tensor]:
    """`transcript_tensors` of a pyarrow table, without polars."""
    f = TrainingTranscriptFields()

    def col(name, array=None):
        values = (table[name] if array is None else array).to_numpy()
        # widen unsigned ints as polars' `to_torch` does (copies: arrow is read-only)
        return torch.from_numpy(values.astype(_SIGNED.get(values.dtype, values.dtype)))

    return {
        'x': col(f.gene_encoding),
        'cluster': col(f.gene_cluster),
        'index': col(f.row_index),
        'pos': torch.stack([col(f.x), col(f.y)], dim=1),
        'bd_idx': col(f.cell_encoding, pc.fill_null(pc.cast(table[f.cell_encoding], pa.int32()), -1)),
    }


def build_disk_store(
    columns_path: Path,
    bd_nodes: dict[str, torch.Tensor],
    max_tile_size: int,
    directory: Path,
    bucket_size: int = 100_000_000,
    row_group_size: int = 2 ** 16,
) -> tuple[DiskTileStore, "QuadTreeTiling"]:
    """Tile transcripts streamed from parquet into a tile-ordered parquet store.

    Memory stays at about one batch or one bucket of rows:
    1. A quadtree is built on a sample of positions (with the full extent).
    2. One streaming pass labels each transcript with its tile and sinks the
       rows to parquet partitioned by bucket (a contiguous range of tiles).
    3. Each bucket is sorted by tile (rows keep their input order within a
       tile, as in `TileStore`) and written as the next file of the store.
    Empty leaves are dropped from the tiling, as in `QuadTreeTiling`.

    Parameters
    ----------
    columns_path : Path
        Parquet of `transcript_columns` output.
    bd_nodes : dict
        'bd' node tensors (in memory); reordered by tile here.
    max_tile_size : int
        Quadtree leaf capacity, in nodes.
    directory : Path
        Where the store (and temporary bucket files) go.
    """
    from .tiling import QuadTreeTiling
    from ..geometry import quadtree_leaf_bounds
    from ..geometry.quadtree import MAX_QUADTREE_POINTS

    tx_fields = TrainingTranscriptFields()
    directory = Path(directory)
    if directory.exists():
        shutil.rmtree(directory)
    buckets_dir = directory / 'buckets'
    buckets_dir.mkdir(parents=True)

    # 1. quadtree from a sample, with the extent of all positions
    lf = pl.scan_parquet(columns_path)
    schema = lf.collect_schema()
    stats = lf.select(
        pl.len().alias('n'),
        pl.col(tx_fields.x).min().alias('x0'), pl.col(tx_fields.y).min().alias('y0'),
        pl.col(tx_fields.x).max().alias('x1'), pl.col(tx_fields.y).max().alias('y1'),
    ).collect(engine='streaming').row(0, named=True)
    n_tx, bd_pos = stats['n'], bd_nodes['pos']
    extent = (
        min(stats['x0'], float(bd_pos[:, 0].min())), min(stats['y0'], float(bd_pos[:, 1].min())),
        max(stats['x1'], float(bd_pos[:, 0].max())), max(stats['y1'], float(bd_pos[:, 1].max())),
    )
    step = max(1, n_tx // MAX_QUADTREE_POINTS)
    sample = (
        lf.select(tx_fields.x, tx_fields.y).gather_every(step)
        .collect(engine='streaming').to_torch()
    )
    sample = torch.vstack([sample, bd_pos])
    bounds = quadtree_leaf_bounds(
        sample, max_tile_size, extent=extent, n_total=n_tx + len(bd_pos),
    )
    tiling = QuadTreeTiling.from_bounds(bounds)
    n_tiles = len(bounds)
    logger.debug(f"Quadtree from {len(sample):,}/{n_tx + len(bd_pos):,} points: {n_tiles} leaves")

    # buckets: contiguous tile ranges of about `bucket_size` rows (by the sample)
    est = torch.bincount(tiling.label(sample), minlength=n_tiles).double()
    before = (est.cumsum(0) - est) * (n_tx / max(1, len(sample)))
    tile_bucket = (before / bucket_size).long().numpy()
    n_buckets = int(tile_bucket.max()) + 1
    del sample, est, before

    # 2. label rows and sink them to parquet partitioned by bucket
    def label(xy: pl.Series) -> pl.Series:
        return pl.Series(tiling.label(xy.struct.unnest().to_torch()).numpy().astype(np.int32))

    lf.with_row_index('_row').with_columns(
        pl.struct(tx_fields.x, tx_fields.y)
        .map_batches(label, return_dtype=pl.Int32, is_elementwise=True)
        .alias('_label'),
    ).sink_parquet(
        pl.PartitionBy(
            buckets_dir,
            key={'_bucket': pl.col('_label').map_batches(
                lambda s: pl.Series(tile_bucket[s.to_numpy()]),
                return_dtype=pl.Int64, is_elementwise=True,
            )},
        ),
        mkdir=True, engine='streaming',
    )
    per_tile = pl.scan_parquet(buckets_dir, hive_partitioning=True).group_by('_label').len().collect(engine='streaming')
    counts = torch.zeros(n_tiles, dtype=torch.int64)
    counts[per_tile['_label'].to_torch().long()] = per_tile['len'].to_torch().long()

    # drop empty leaves (counting cells too) and relabel
    bd_labels = tiling.label(bd_pos)
    occupied = (counts + torch.bincount(bd_labels, minlength=n_tiles)) > 0
    if not occupied.all():
        logger.warning(f"Dropping {int((~occupied).sum())} empty quadtree leaf tile(s)")
        tiling = QuadTreeTiling.from_bounds(bounds[occupied.numpy()])
    relabel = (occupied.cumsum(0) - 1).numpy()
    tx_ptr = torch.cat([torch.zeros(1, dtype=torch.int64), counts[occupied].cumsum(0)])

    # cells: in memory, grouped by tile as in TileStore
    bd_ptr, bd_perm = index_to_ptr(torch.from_numpy(relabel)[bd_labels], n_buckets=len(tx_ptr) - 1)
    bd_perm = bd_perm.long()
    bd_nodes = {k: v[bd_perm] for k, v in bd_nodes.items()}
    new_pos = torch.empty_like(bd_perm)
    new_pos[bd_perm] = torch.arange(len(bd_perm))

    # 3. sort each bucket by tile (by input order within a tile, as in
    # `TileStore`) and write it as the next file of the store
    tx_dir = directory / 'tx'
    tx_dir.mkdir()
    ce = tx_fields.cell_encoding
    buckets = pl.scan_parquet(buckets_dir, hive_partitioning=True)
    for b in range(n_buckets):
        (
            buckets.filter(pl.col('_bucket') == b).sort('_label', '_row')
            .with_columns(pl.lit(pl.Series(new_pos.numpy())).gather(pl.col(ce)).cast(schema[ce]).alias(ce))
            .drop('_row', '_label', '_bucket')
            .sink_parquet(tx_dir / f'{b:06d}.parquet', row_group_size=row_group_size)
        )
        logger.debug(f"Wrote bucket {b + 1}/{n_buckets} to the tile store")
    offset = pl.scan_parquet(tx_dir).select(pl.len()).collect().item()
    assert offset == n_tx == int(tx_ptr[-1]), (offset, n_tx, int(tx_ptr[-1]))
    shutil.rmtree(buckets_dir)

    store = DiskTileStore(tx_dir, tx_ptr, bd_nodes, bd_ptr, bd_perm)
    return store, tiling
