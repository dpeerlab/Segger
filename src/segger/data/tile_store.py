from __future__ import annotations

import torch

from .csr import index_to_ptr
from .tiling import Tiling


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
        columns: list[str] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Row ids and columns (all if None) of the nodes in `tiles`.

        `tiles` ascend, so the ids ascend too: a node's position in `ids` is
        its local index, and `searchsorted` maps global to local ids.
        """
        ids = torch.cat([torch.arange(*self.span(nt, t)) for t in tiles])
        cols = self.nodes[nt] if columns is None else {k: self.nodes[nt][k] for k in columns}
        return ids, {k: v[ids] for k, v in cols.items()}
