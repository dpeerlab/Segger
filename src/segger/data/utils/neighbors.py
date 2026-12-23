from numpy.typing import ArrayLike
from scipy.spatial import KDTree
from typing import Literal
import geopandas as gpd
import shapely
import polars as pl
import numpy as np
import cupy as cp
import cugraph
import torch
import cuml
import cudf

from ...io import TrainingBoundaryFields


def phenograph_rapids(
    X: ArrayLike,
    n_neighbors: int,
    min_size: int = -1,
    **kwargs,
) -> np.ndarray:
    """TODO: Add description.
    """
    X = cp.array(X)
    model = cuml.neighbors.NearestNeighbors(n_neighbors=n_neighbors)
    model.fit(X)
    _, indices = model.kneighbors(X)

    n, k = indices.shape
    edges = cudf.concat([
        cudf.Series(np.repeat(np.arange(n), k), name='source', dtype="int32"),
        cudf.Series(indices.flatten(), name='destination', dtype="int32"),
    ], axis=1)
    G = cugraph.from_cudf_edgelist(edges)
    
    # Build jaccard-weighted graph in GPU
    jaccard_edges = cugraph.jaccard(G, edges[['source', 'destination']])
    G = cugraph.from_cudf_edgelist(jaccard_edges, *jaccard_edges.columns)
    
    # Cluster jaccard-weighted graph
    result, _ = cugraph.louvain(G, **kwargs)
    
    # Sort clusters by size
    sizes = result['partition'].value_counts()
    sizes.loc[:] = cp.where(sizes > min_size, cp.arange(len(sizes)), -1)
    result['partition'] = result['partition'].map(sizes)
    
    # Sort by vertex (e.g. cell)
    return result.sort_values('vertex')['partition'].values.get()


def knn_to_edge_index(
    neighbor_table: torch.Tensor,
    padding_value: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert a dense neighbor table (with padding) into COO edge index.

    Parameters
    ----------
    neighbor_table : (N, K) long tensor
        Sampled neighbor table with N used as padding value.

    Returns
    -------
    edge index : (2, E) long tensor
    index pointer  : (N+1,) long tensor
    """
    with torch.no_grad():
        N, K   = neighbor_table.shape
        if padding_value is None:
            padding_value = N
        device = neighbor_table.device

        valid  = neighbor_table != padding_value
        flat   = valid.view(-1).nonzero(as_tuple=False).squeeze(1)
        col    = neighbor_table.view(-1)[flat]
        row    = flat // K

        edge_index = torch.stack([row, col])

        deg = valid.sum(dim=1)
        index_ptr = torch.cat(
            (torch.zeros(1, dtype=torch.long, device=device), deg.cumsum(0))
        )
        del valid, flat, col, row, deg

    return edge_index, index_ptr


def edge_index_to_knn(
    edge_index: torch.Tensor,
    padding_value: int | None = None,
) -> torch.Tensor:
    """TODO: Add description.
    """
    _, lengths = torch.unique_consecutive(
        edge_index[0],
        return_counts=True,
    )
    B = lengths.size(0)
    L = lengths.max()
    neighbor_table = edge_index[0].new_full((B, L), -1)
    
    row = torch.repeat_interleave(
        torch.arange(B, device=neighbor_table.device),
        lengths
    )
    start = torch.cumsum(lengths, 0) - lengths
    col = torch.arange(edge_index[0].size(0), device=neighbor_table.device)
    col -= torch.repeat_interleave(start, lengths)

    neighbor_table[row, col] = edge_index[1]

    return neighbor_table


def kdtree_neighbors(
    points: np.ndarray,
    max_k: int,
    max_dist: float,
    chunk_size: int = 2_000_000,
    query: np.ndarray | None = None,
    workers: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wrapper for KDTree kNN and conversion to edge_index COO format.
    TODO: Add description.
    """

    # init
    max_memory = 0
    q = points if query is None else query
    N = q.shape[0]

    # build tree
    tree = KDTree(points, leafsize=100)

    # TODO: Remove index pointer - is unused
    edge_indices = []
    for i in range(0, N, chunk_size):
        # get neighbors
        _, indices = tree.query(
            q[i:i+chunk_size],
            k=max_k,
            distance_upper_bound=max_dist,
            workers=workers,
        )
        indices = torch.from_numpy(indices.copy()) # copy release numpy arra

        # get edges
        edge_index, _ = knn_to_edge_index(indices, padding_value=len(points)) # [0] is row-idx of source, [1] is col-idx of destination
        edge_index[0] += i # shift row-idx by chunk offset
        edge_indices.append(edge_index)

    del indices, edge_index # remove big tensors before concatenation
    del tree # 9GB for 600M transcripts

    edge_indices = torch.cat(edge_indices, dim=1)
    return edge_indices, None


def prediction_geometry(
    bd: gpd.GeoDataFrame,
    buffer_ratio: float,
    mode: Literal['nucleus', 'cell', 'uniform'] = 'cell',
) -> gpd.GeoSeries:
    """One geometry per boundary node (in `bd` order) to link transcripts to.

    Buffered polygons, or centroids in 'uniform' mode.
    """
    bd_fields = TrainingBoundaryFields()
    boundary_type = (bd_fields.nucleus_value if mode == "nucleus"
                     else bd_fields.cell_value)
    polygons = bd[bd[bd_fields.boundary_type] == boundary_type].geometry
    if mode == "uniform":
        return polygons.centroid.reset_index(drop=True)
    buffer_dists = np.sqrt(polygons.area / np.pi) * buffer_ratio
    return polygons.buffer(buffer_dists).reset_index(drop=True)


def tile_prediction_edges(
    points: torch.Tensor,
    geometry: gpd.GeoSeries,
    max_k: int,
    mode: Literal['nucleus', 'cell', 'uniform'] = 'cell',
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """tx->bd candidate edges (2, E) between (N, 2) `points` and `geometry`.

    In the shape modes, only points in `mask` (all if None) get candidates.
    """
    if len(points) == 0 or len(geometry) == 0:
        return torch.empty(2, 0, dtype=torch.long)

    # Uniform kNN graph
    if mode == "uniform":
        edge_index, _ = kdtree_neighbors(
            points=points.numpy(),
            query=geometry.get_coordinates().values,
            max_k=max_k,
            workers=1,
        )
        return edge_index.long()

    # Shape-based graph, on the CPU: this runs in dataloader workers, which
    # are forked and cannot use CUDA. 'within' = strictly inside, like the
    # GPU 'contains' query; a tile has few polygons, so the tree is cheap.
    idx = torch.arange(len(points)) if mask is None else mask.nonzero().squeeze(1)
    pairs = torch.from_numpy(geometry.sindex.query(
        shapely.points(points[idx].numpy()), predicate='within',
    )).long()
    pairs[0] = idx[pairs[0]]
    return pairs
