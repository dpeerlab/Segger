from torch_geometric.loader import DynamicBatchSampler
from torch_geometric.data import HeteroData
from torch.utils.data import Dataset
from tqdm import tqdm
import geopandas as gpd
import logging
import torch

from .utils.neighbors import kdtree_neighbors, tile_prediction_edges
from .csr import query_ptr
from .tile_store import TileStore
from .tiling import Tiling

logger = logging.getLogger(__name__)


def _tile_edges(
    tx: dict[str, torch.Tensor],
    bd_ids: torch.Tensor,
    max_k: int,
    max_dist: float,
    workers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """tx-tx kNN and tx->bd reference edges of one tile, in local indices.

    `tx` are the transcript columns of the tile; `bd_ids` the ascending store
    ids of its boundaries. A transcript whose cell is not among them has no
    reference edge.
    """
    pos = tx['pos']
    if len(pos):
        tx_edges, _ = kdtree_neighbors(
            pos.numpy(), max_k, max_dist, workers=workers,
        )
    else:
        tx_edges = torch.empty(2, 0, dtype=torch.long)

    g = tx['bd_idx'].long()
    if len(bd_ids):
        slot = torch.searchsorted(bd_ids, g).clamp(max=len(bd_ids) - 1)
        hit = (g >= 0) & (bd_ids[slot] == g)
        belongs = torch.stack([hit.nonzero().squeeze(1), slot[hit]])
    else:
        belongs = torch.empty(2, 0, dtype=torch.long)
    return tx_edges.long(), belongs


def _tile_graph(
    cols: dict[str, dict[str, torch.Tensor]],
    edges: dict[tuple[str, str, str], torch.Tensor],
) -> HeteroData:
    """Assemble a tile's HeteroData; `bd_idx` holds global ids, so it stays out."""
    tile = HeteroData()
    for nt, c in cols.items():
        for name, value in c.items():
            if name != 'bd_idx':
                tile[nt][name] = value
        tile[nt].num_nodes = len(c['pos'])
    for et, edge_index in edges.items():
        tile[et].edge_index = edge_index
    return tile


class TileFitDataset(Dataset):
    """Training tiles: item `i` is tile `i` of the store, with edges built from it.

    Edges never cross tiles, and nodes within `margin` of a tile boundary get
    `mask=False` (they pass messages, but carry no loss).

    Parameters
    ----------
    store : TileStore
    tiling : Tiling
        Only read for its tile bounds; not kept (it holds GPU objects).
    margin : float
        Distance from a tile boundary within which nodes are masked.
    max_k, max_dist : int, float
        kNN parameters of the tx-tx graph.
    """
    def __init__(
        self,
        store: TileStore,
        tiling: Tiling,
        margin: float,
        max_k: int,
        max_dist: float,
    ):
        self.store = store
        self.inner = torch.as_tensor(tiling._tile_bounds(margin), dtype=torch.float32)
        self.max_k = max_k
        self.max_dist = max_dist

        # Edges are unknown until built: bound them by k tx-tx edges per
        # transcript plus its one reference edge, for batching.
        self.edge_bounds = (store.sizes('tx') * (max_k + 1)).tolist()

    def __len__(self) -> int:
        return self.store.n_tiles

    def __getitem__(self, idx: int) -> HeteroData:
        """Subgraph of tile `idx`."""
        ids, cols = {}, {}
        lo, hi = self.inner[idx, :2], self.inner[idx, 2:]
        for nt in ('tx', 'bd'):
            ids[nt], cols[nt] = self.store.read(nt, [idx])
            pos = cols[nt]['pos']
            cols[nt]['mask'] = ((pos > lo) & (pos < hi)).all(dim=1)

        # single-threaded kNN: dataloader workers already run in parallel
        tx_edges, belongs = _tile_edges(
            cols['tx'], ids['bd'], self.max_k, self.max_dist, workers=1,
        )
        return _tile_graph(cols, {
            ('tx', 'neighbors', 'tx'): tx_edges,
            ('tx', 'belongs', 'bd'): belongs,
        })


class TilePredictDataset(Dataset):
    """Prediction tiles: item `i` is tile `i` plus a margin, with edges built from it.

    Nodes come from the tile and its neighboring tiles, cut to the tile grown
    by `margin`. `predict_mask` marks the nodes of the tile itself.

    Parameters
    ----------
    store : TileStore
    tiling : Tiling
        Only read for tile bounds and neighbors; not kept.
    margin : float
        Distance the tile boundaries are grown by.
    geometry : gpd.GeoSeries
        Geometry per 'bd' node, in store order, to link transcripts to.
    max_k, max_dist : int, float
        kNN parameters of the tx-tx graph.
    prediction_max_k : int
        kNN parameter of the tx->bd graph ('uniform' mode).
    mode : str
        Prediction graph mode.
    """
    def __init__(
        self,
        store: TileStore,
        tiling: Tiling,
        margin: float,
        geometry: gpd.GeoSeries,
        max_k: int,
        max_dist: float,
        prediction_max_k: int,
        mode: str,
    ):
        self.store = store
        self.geometry = geometry
        self.max_k = max_k
        self.max_dist = max_dist
        self.prediction_max_k = prediction_max_k
        self.mode = mode

        # Neighboring tiles, and each tile grown by the margin
        self.neighbors = tiling.neighbors(margin)
        self.outer = torch.as_tensor(
            tiling.bounds + [-margin, -margin, margin, margin],
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        """Number of tiles in the dataset."""
        return self.store.n_tiles

    def __getitem__(self, idx: int) -> HeteroData:
        """Subgraph of tile `idx` and its margin."""
        if idx < 0 or idx >= len(self):
            raise IndexError(
                f"Requested {idx}, but tiling only contains {len(self)} tiles."
            )
        tiles = query_ptr(self.neighbors, idx).sort().values.tolist()
        lo, hi = self.outer[idx, :2], self.outer[idx, 2:]

        ids, cols = {}, {}
        for nt in ('tx', 'bd'):
            ids[nt], cols[nt] = self.store.read(nt, tiles)
            pos = cols[nt]['pos']

            # the tile's own nodes lie in the margin by definition, so only
            # the neighbors' nodes need the box test
            start, end = self.store.span(nt, idx)
            own = (ids[nt] >= start) & (ids[nt] < end)
            keep = own | ((pos >= lo) & (pos < hi)).all(dim=1)
            ids[nt] = ids[nt][keep]
            cols[nt] = {k: v[keep] for k, v in cols[nt].items()}
            cols[nt]['predict_mask'] = own[keep]

        tx_edges, belongs = _tile_edges(
            cols['tx'], ids['bd'], self.max_k, self.max_dist, workers=-1,
        )
        candidates = tile_prediction_edges(
            cols['tx']['pos'],
            self.geometry.iloc[ids['bd'].numpy()].reset_index(drop=True),
            self.prediction_max_k,
            self.mode,
        )
        return _tile_graph(cols, {
            ('tx', 'neighbors', 'tx'): tx_edges,
            ('tx', 'belongs', 'bd'): belongs,
            ('tx', 'neighbors', 'bd'): candidates,
        })


class DynamicBatchSamplerPatch(DynamicBatchSampler):
    """Prediction batch sampler with an estimated tqdm progress bar."""

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        # estimate batch count (multiple tiles are batched per iteration)
        n = len(self.dataset)
        ids = range(0, n, max(1, n // 50))
        est = max(1, round(n * sum(self.dataset[i].num_edges for i in ids) / len(ids) / self.max_num))
        bar = tqdm(total=est, desc="Predicting")
        for batch in super().__iter__():
            yield batch
            bar.update()
            # hold the bar below 100% until the sampler is actually done.
            if bar.n >= 0.95 * bar.total:
                bar.total = int(bar.n / 0.95) + 1
        bar.total = bar.n
        bar.close()

