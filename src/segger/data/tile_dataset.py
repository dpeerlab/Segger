from torch_geometric.data import HeteroData
from torch.utils.data import Dataset
import geopandas as gpd
import logging
import torch

from .utils.neighbors import kdtree_neighbors, tile_prediction_edges
from .csr import query_ptr
from .tile_store import TileStore
from .tiling import Tiling

logger = logging.getLogger(__name__)


def _in_box(pos: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Points inside the closed box [lo, hi]."""
    return ((pos >= lo) & (pos <= hi)).all(dim=1)


def _tile_edges(
    tx: dict[str, torch.Tensor],
    halo_pos: torch.Tensor,
    bd_ids: torch.Tensor,
    max_k: int,
    max_dist: float,
    workers: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """tx-tx kNN and tx->bd reference edges of one region, in local indices.

    `tx` are the transcript columns of the region; `halo_pos` the positions of
    the other transcripts within `max_dist` of it. No neighbor lies farther
    than `max_dist`, so with the halo in the tree each region transcript gets
    its neighbors from the whole dataset; edges into the halo are then
    dropped. This is the full-dataset kNN graph cut to the region.

    `bd_ids` are the ascending store ids of the region's boundaries. A
    transcript whose cell is not among them has no reference edge.
    """
    pos = tx['pos']
    if len(pos):
        tx_edges, _ = kdtree_neighbors(
            torch.cat([pos, halo_pos]).numpy(), max_k, max_dist,
            query=pos.numpy(), workers=workers,
        )
        tx_edges = tx_edges[:, tx_edges[1] < len(pos)]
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

        # kNN halo: tiles within `max_dist`, and each tile grown by it
        self.halo_neighbors = tiling.neighbors(max_dist)
        self.halo = torch.as_tensor(
            tiling.bounds + [-max_dist, -max_dist, max_dist, max_dist],
            dtype=torch.float32,
        )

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

        others = [t for t in query_ptr(self.halo_neighbors, idx).sort().values.tolist() if t != idx]
        if others:
            _, halo = self.store.read('tx', others, columns=['pos'])
            halo_pos = halo['pos'][_in_box(halo['pos'], self.halo[idx, :2], self.halo[idx, 2:])]
        else:
            halo_pos = cols['tx']['pos'][:0]

        # single-threaded kNN: dataloader workers already run in parallel
        tx_edges, belongs = _tile_edges(
            cols['tx'], halo_pos, ids['bd'], self.max_k, self.max_dist, workers=1,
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

        # Neighboring tiles (out to the kNN halo), and each tile grown by
        # the margin, and by the margin plus the halo
        self.neighbors = tiling.neighbors(margin + max_dist)
        self.outer = torch.as_tensor(
            tiling.bounds + [-margin, -margin, margin, margin],
            dtype=torch.float32,
        )
        self.halo = self.outer + torch.tensor([-max_dist, -max_dist, max_dist, max_dist])

        # Edge bound per tile for batching, from exact transcript counts: k
        # tx-tx edges and one reference edge per transcript, plus ~one
        # candidate edge per transcript of the tile itself (not its margin)
        own = store.sizes('tx')
        margin_tx = torch.tensor([self._count_margin_tx(i) for i in range(store.n_tiles)])
        self.edge_bounds = (own * (max_k + 2) + margin_tx * (max_k + 1)).tolist()

    def _count_margin_tx(self, idx: int) -> int:
        """Transcripts of the neighboring tiles inside tile `idx`'s margin."""
        others = [t for t in query_ptr(self.neighbors, idx).sort().values.tolist() if t != idx]
        if not others:
            return 0
        _, cols = self.store.read('tx', others, columns=['pos'])
        pos = cols['pos']
        lo, hi = self.outer[idx, :2], self.outer[idx, 2:]
        return int(((pos >= lo) & (pos < hi)).all(dim=1).sum())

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
            if nt == 'tx':
                halo_pos = pos[~keep & _in_box(pos, self.halo[idx, :2], self.halo[idx, 2:])]
            ids[nt] = ids[nt][keep]
            cols[nt] = {k: v[keep] for k, v in cols[nt].items()}
            cols[nt]['predict_mask'] = own[keep]

        tx_edges, belongs = _tile_edges(
            cols['tx'], halo_pos, ids['bd'], self.max_k, self.max_dist, workers=1,
        )
        # only the tile's own transcripts are predicted; margin ones just
        # pass messages, so they need no candidates
        candidates = tile_prediction_edges(
            cols['tx']['pos'],
            self.geometry.iloc[ids['bd'].numpy()].reset_index(drop=True),
            self.prediction_max_k,
            self.mode,
            mask=cols['tx']['predict_mask'],
        )
        return _tile_graph(cols, {
            ('tx', 'neighbors', 'tx'): tx_edges,
            ('tx', 'belongs', 'bd'): belongs,
            ('tx', 'neighbors', 'bd'): candidates,
        })
