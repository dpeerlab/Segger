from __future__ import annotations

from pathlib import Path
import logging
import os
import shutil

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
import zarr

from .csr import index_to_ptr
from .tiling import Tiling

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
    """`TileStore` whose transcript columns live in a zarr store on disk.

    Built by `build_disk_store`: 'tx' columns are stored in tile order, so a
    tile is a contiguous slice read on demand; 'bd' (one row per cell) stays
    in memory. Each process opens the zarr arrays itself, on first read:
    zarr's I/O thread does not survive the fork into dataloader workers.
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
        self._arrays, self._pid = None, None

    @property
    def arrays(self) -> dict:
        if self._pid != os.getpid():
            root = zarr.open_group(self.directory, mode='r')
            self._arrays = {name: arr for name, arr in root.arrays()}
            self._pid = os.getpid()
        return self._arrays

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
        cols = {
            name: torch.from_numpy(np.concatenate([arr[s:e] for s, e in runs]))
            for name, arr in self.arrays.items()
        }
        return ids, cols


def build_disk_store(
    columns_path: Path,
    bd_nodes: dict[str, torch.Tensor],
    max_tile_size: int,
    directory: Path,
    batch_size: int = 50_000_000,
    bucket_size: int = 100_000_000,
    chunk_size: int = 2 ** 16,
) -> tuple[DiskTileStore, "QuadTreeTiling"]:
    """Tile transcripts streamed from parquet into a tile-ordered zarr store.

    Memory stays at about one batch or one bucket of rows:
    1. A quadtree is built on a sample of positions (with the full extent).
    2. One pass labels each batch of transcripts with its tile and appends
       the rows to a bucket file; buckets are contiguous ranges of tiles.
    3. Each bucket is sorted by tile (stably: rows keep their order within
       a tile, as in `TileStore`) and written to its place in the store.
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
        Where the zarr store (and temporary bucket files) go.
    """
    from .tiling import QuadTreeTiling
    from .utils.nodes import transcript_tensors
    from ..geometry import quadtree_leaf_bounds
    from ..geometry.quadtree import MAX_QUADTREE_POINTS
    from ..io import TrainingTranscriptFields

    tx_fields = TrainingTranscriptFields()
    directory = Path(directory)
    if directory.exists():
        shutil.rmtree(directory)
    buckets_dir = directory / 'buckets'
    buckets_dir.mkdir(parents=True)

    # 1. quadtree from a sample, with the extent of all positions
    lf = pl.scan_parquet(columns_path)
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

    # 2. label batches and append rows to their bucket's files
    counts = torch.zeros(n_tiles, dtype=torch.int64)
    dtypes, shapes = {}, {}
    pf = pq.ParquetFile(columns_path)
    for batch in pf.iter_batches(batch_size=batch_size):
        cols = transcript_tensors(pl.from_arrow(batch))
        labels = tiling.label(cols['pos'])
        counts += torch.bincount(labels, minlength=n_tiles)
        cols = {k: v.numpy() for k, v in cols.items()}
        cols['label'] = labels.numpy().astype(np.int32)
        dtypes = {k: v.dtype for k, v in cols.items()}
        shapes = {k: v.shape[1:] for k, v in cols.items()}
        bucket = tile_bucket[cols['label']]
        order = np.argsort(bucket, kind='stable')
        bounds_b = np.searchsorted(bucket[order], np.arange(n_buckets + 1))
        for b in range(n_buckets):
            rows = order[bounds_b[b]:bounds_b[b + 1]]
            if len(rows) == 0:
                continue
            for name, values in cols.items():
                with open(buckets_dir / f'{b}.{name}', 'ab') as f:
                    values[rows].tofile(f)
        logger.debug(f"Bucketed {int(counts.sum()):,}/{n_tx:,} transcripts")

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
    new_pos = new_pos.numpy()

    # 3. sort each bucket by tile and write it to its place in the store
    root = zarr.open_group(directory / 'tx', mode='w')
    arrays = {
        name: root.create_array(
            name, shape=(n_tx, *shapes[name]), dtype=dtypes[name],
            chunks=(chunk_size, *shapes[name]), shards=(chunk_size * 16, *shapes[name]),
            compressors=None, fill_value=0,
        )
        for name in dtypes if name != 'label'
    }
    offset = 0
    for b in range(n_buckets):
        path = buckets_dir / f'{b}.label'
        if not path.exists():
            continue
        label = relabel[np.fromfile(path, dtype=np.int32)]
        order = np.argsort(label, kind='stable')
        n = len(order)
        for name, arr in arrays.items():
            file = buckets_dir / f'{b}.{name}'
            values = np.fromfile(file, dtype=dtypes[name]).reshape(-1, *shapes[name])[order]
            if name == 'bd_idx':
                values = np.where(values >= 0, new_pos[np.maximum(values, 0)], -1).astype(values.dtype)
            arr[offset:offset + n] = values
            file.unlink()
        path.unlink()
        offset += n
        logger.debug(f"Wrote {offset:,}/{n_tx:,} transcripts to the tile store")
    assert offset == n_tx == int(tx_ptr[-1]), (offset, n_tx, int(tx_ptr[-1]))
    shutil.rmtree(buckets_dir)

    store = DiskTileStore(directory / 'tx', tx_ptr, bd_nodes, bd_ptr, bd_perm)
    return store, tiling
