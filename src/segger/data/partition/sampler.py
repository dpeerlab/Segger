from typing import List, Iterator, Optional
import random
import torch
import math


def best_fit_decreasing(
    items: List[float],
    bin_capacity: float,
    skip_too_big: bool = False,
) -> List[List[int]]:
    """Implements the Best-Fit Decreasing (BFD) bin packing algorithm.

    BFD works by first sorting all items from largest to smallest. Then, each 
    item is placed into the bin where it fits most tightly (i.e., the bin with 
    the least remaining capacity that can still hold the item).

    Parameters
    ----------
    items : list of float
        A list of the sizes of items to be packed.
    bin_capacity : float
        The capacity of each bin.
    skip_too_big : bool, optional
        If True, items larger than `bin_capacity` or <= 0 are ignored instead 
        of raising an error. Defaults to False.

    Returns
    -------
    list of list of int
        A list of bins, where each bin is a list of the original indices of the 
        items it contains.

    Raises
    ------
    ValueError
        If any item has a size greater than `bin_capacity` or less than or 
        equal to 0, and `skip_too_big` is False.

    """
    if skip_too_big:
        indexed_items = [
            (val, i) for i, val in enumerate(items)
            if 0 < val <= bin_capacity
        ]
    else:
        if not all(0 < item <= bin_capacity for item in items):
            raise ValueError(
                f"At least one tile has size 0 or greater than bin_capacity ({bin_capacity})."
                f"\n- Smallest item: {min(items)}"
                f"\n- Largest item: {max(items)}"
                f"\nIncrease bin with --max-edges-per-batch (Currently {bin_capacity}), use --skip-too-big to ignore these items, or decrease --max-nodes-per-tile"
            )
        indexed_items = [(val, i) for i, val in enumerate(items)]

    # Sort items by size in descending order.
    indexed_items.sort(key=lambda x: x[0], reverse=True)

    bins: List[List[int]] = []
    bin_capacities: List[float] = []

    for item_val, item_idx in indexed_items:
        best_bin_idx = -1
        min_remaining_space = float('inf')
        # Find the best bin for the current item.
        for i, capacity in enumerate(bin_capacities):
            if capacity >= item_val:
                remaining_space = capacity - item_val
                if remaining_space < min_remaining_space:
                    min_remaining_space = remaining_space
                    best_bin_idx = i
        # If a suitable bin was found, place the item there.
        if best_bin_idx != -1:
            bins[best_bin_idx].append(item_idx)
            bin_capacities[best_bin_idx] -= item_val
        # Otherwise, open a new bin for the item.
        else:
            bins.append([item_idx])
            bin_capacities.append(bin_capacity - item_val)

    return bins


def first_fit_decreasing_bucketed(
    items: List[float],
    bin_capacity: float,
    skip_too_big: bool = False,
    n_buckets: Optional[int] = 1,
    rng: Optional[random.Random] = None,
) -> List[List[int]]:
    """Implements FFD with optional value-clustered randomization.

    After the usual descending sort, values can be divided into `n_buckets`
    contiguous buckets. Items are shuffled only inside each bucket; the
    bucket order is preserved. The packing uses the First-Fit heuristic.

    Parameters
    ----------
    items : list of float
        A list of the sizes of items to be packed.
    bin_capacity : float
        The capacity of each bin.
    skip_too_big : bool, optional
        If True, items larger than `bin_capacity` or <= 0 are ignored instead
        of raising an error. Defaults to False.
    n_buckets : int, optional
        - If None or >= len(items), deterministic FFD is performed.
        - If 1, a fully random First-Fit is performed.
        - If >= 2, shuffles items inside `n_buckets` value-based buckets.
    rng : random.Random, optional
        Instance of `random.Random` for reproducibility. If None, the global
        RNG is used.

    Returns
    -------
    list of list of int
        A list of bins, where each bin is a list of the original indices of the
        items it contains.

    Raises
    ------
    ValueError
        If any item has a size greater than `bin_capacity` or less than or
        equal to 0, and `skip_too_big` is False.

    """
    rng = rng or random

    if skip_too_big:
        indexed_items = [
            (val, i) for i, val in enumerate(items)
            if 0 < val <= bin_capacity
        ]
    else:
        if not all(0 < item <= bin_capacity for item in items):
            raise ValueError(
                "All items must be > 0 and <= bin_capacity."
            )
        indexed_items = [(val, i) for i, val in enumerate(items)]

    if not indexed_items:
        return []

    # Sort items by size in descending order.
    indexed_items.sort(key=lambda x: x[0], reverse=True)

    # Optional: Shuffle items within value-based buckets.
    n = len(indexed_items)
    if n_buckets is not None and 1 <= n_buckets < n:
        if n_buckets == 1:
            rng.shuffle(indexed_items)  # Full shuffle
        else:
            # Find positions of the (k-1) largest adjacent gaps.
            gaps = [
                (indexed_items[i - 1][0] - indexed_items[i][0], i)
                for i in range(1, n)
            ]
            cut_at = {
                pos for _, pos in sorted(gaps, reverse=True)[:n_buckets - 1]
            }

            # Shuffle within each bucket.
            start = 0
            for i in range(1, n + 1):
                if i in cut_at or i == n:
                    rng.shuffle(indexed_items[start:i])
                    start = i

    bins: List[List[int]] = []
    bin_capacities: List[float] = []

    for item_val, item_idx in indexed_items:
        placed_in_bin = False
        # Find the first bin that can hold the item.
        for i, capacity in enumerate(bin_capacities):
            if capacity >= item_val:
                bins[i].append(item_idx)
                bin_capacities[i] -= item_val
                placed_in_bin = True
                break
        
        # If no suitable bin was found, open a new one.
        if not placed_in_bin:
            bins.append([item_idx])
            bin_capacities.append(bin_capacity - item_val)

    return bins


class PartitionSampler(torch.utils.data.Sampler):
    """A batch sampler that packs data partitions into pre-computed batches.

    This sampler groups partitions (e.g., subgraphs) into batches using bin 
    packing algorithms. Batches are pre-computed to ensure the sampler's length 
    is always accurate.

    If `shuffle` is True, it uses bucketed first-fit-decreasing and
    regenerates the batches with a new shuffle after iterating through once
    (e.g., at the beginning of a new epoch). If `shuffle` is False, it uses an 
    offline algorithm (BFD) and computes the batches only once.
    """
    def __init__(
        self,
        weights: list[int],
        max_num: int,
        subset: list[int] | None = None,
        shuffle: bool = False,
        skip_too_big: bool = False,
    ):
        """
        Parameters
        ----------
        weights : list of int
            Per-partition sizes (e.g. edge counts) to pack.
        max_num : int
            The maximum total weight allowed per batch.
        subset : list of int, optional
            Partition indices to sample from. If None, all are used.
        shuffle : bool, optional
            If True, partitions are reshuffled and repacked each epoch.
            If False, a fixed, deterministic set of batches is used.
        skip_too_big : bool, optional
            If True, partitions larger than `max_num` are ignored. If False,
            the packing algorithm will raise a ValueError.
        """
        self.weights = list(weights)
        self.max_num = max_num
        self.subset = subset
        self.shuffle = shuffle
        self.skip_too_big = skip_too_big
        self.packing_algo = (
            first_fit_decreasing_bucketed if self.shuffle else
            best_fit_decreasing
        )

        # Start as stale in case something goes wrong in batch generation
        self.batches: List[List[int]] = []
        self.stale: bool = True

        # Pre-compute batches
        self._generate_batches()

    def _generate_batches(self) -> None:
        """Generates and stores a new set of batches for an epoch."""
        indices = self.subset if self.subset is not None else \
                  list(range(len(self.weights)))

        if self.shuffle:
            random.shuffle(indices)

        # Get new packed bins
        weights_to_pack = [self.weights[i] for i in indices]
        bins = self.packing_algo(
            weights_to_pack,
            self.max_num,
            skip_too_big=self.skip_too_big,
        )

        # Map local indices from the packer back to original dataset indices
        self.batches = [[indices[i] for i in bin] for bin in bins]
        self.stale = False

    def __iter__(self) -> Iterator[list[int]]:
        """Yields batches of size <= `self.max_num`.

        If shuffling is enabled and the current batches are stale (e.g., from a
        previous epoch), this method triggers a regeneration of batches.
        """
        if self.stale:
            self._generate_batches()
        for batch in self.batches:
            yield batch
        if self.shuffle:
            self.stale = True

    def __len__(self) -> int:
        """Returns the total number of batches for the upcoming epoch.

        If batches have not been computed yet, this method will trigger
        their generation to ensure the length is accurate.
        """
        if self.stale:
            self._generate_batches()
        return len(self.batches)
