import logging
import os
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import negative_sampling
from lightning.pytorch import LightningDataModule
from torchvision.transforms import Compose
from dataclasses import dataclass, field
from typing import Literal
import scanpy as sc
from pathlib import Path
import polars as pl
import torch
import gc
import numpy as np
import scanpy as sc

from .tile_dataset import (
    TileFitDataset,
    TilePredictDataset,
)
from ..io.preprocessor import StandardPreprocessor, describe_platforms
from ..io import (
    StandardTranscriptFields,
    StandardBoundaryFields, 
    get_preprocessor
)
from .utils import (
    setup_anndata, setup_nodes, prepare_boundaries, prediction_geometry,
    transcript_columns, boundary_tensors,
)
from .tile_store import TileStore, build_disk_store
from .tiling import QuadTreeTiling, SquareTiling
from .partition import PartitionSampler



class NegativeSampling(BaseTransform):
    #TODO: Add documentation
    def __init__(
        self,
        edge_type: tuple[str],
        sampling_ratio: float,
        pos_index: str = 'edge_index',
        neg_index: str = 'neg_edge_index',
    ):
        #TODO: Add documentation
        super().__init__()
        self.edge_type = edge_type
        self.pos_index = pos_index
        self.neg_index = neg_index
        self.sampling_ratio = sampling_ratio

    def forward(self, data: HeteroData) -> HeteroData:
        # Return early if no positive edges
        pos_idx = data[self.edge_type][self.pos_index]
        if pos_idx.size(1) == 0:
            data[self.edge_type][self.neg_index] = pos_idx.clone()
            return data
        # Construct negative index with mapped transcript indices
        val, key = torch.unique(pos_idx[0], return_inverse=True)
        pos_idx[0] = key
        neg_idx = negative_sampling(
            pos_idx,
            pos_idx.max(1).values + 1,
            num_neg_samples=int(pos_idx.shape[1] * self.sampling_ratio),
        )
        # Reset transcript indices
        pos_idx[0] = val
        neg_idx[0] = val[neg_idx[0]]
        data[self.edge_type][self.neg_index] = neg_idx

        return data
    

@dataclass
class ISTDataModule(LightningDataModule):
    """PyTorch Lightning DataModule for preparing and loading spatial 
    transcriptomics data in IST format.

    This class handles preprocessing, graph construction, tiling, and
    DataLoader creation for training, validation, and prediction phases
    of the Segger model. It standardizes transcript, boundary, and
    embedding data into graph-compatible datasets with configurable
    clustering, tiling, and sampling parameters.

    Parameters
    ----------
    input_directory : Path or None
        Path to the IST dataset directory. Optional (None) with in-memory
        inputs, or with `platform="standard"` and `transcripts` and
        `boundaries` given as paths.
    platform : str or None, default=None
        Input platform (e.g. "10x_xenium", "standard"). Inferred from the
        input directory if None. Ignored for in-memory inputs (standard format).
    num_workers : int, default=os.process_cpu_count()
        Number of workers for DataLoader processes; defaults to the CPUs
        available to this process (respects affinity, e.g. SLURM's `-c`).
    cells_representation_mode : {"pca", "morphology"}, default="pca"
        Feature representation used for cell embeddings.
    cells_embedding_size : int or None, default=128
        Dimensionality of the cell embedding space.
    cells_min_counts : int, default=10
        Minimum transcript count threshold per cell.
    cells_clusters_n_neighbors : int, default=10
        Number of neighbors for cell clustering.
    cells_clusters_resolution : float, default=3.0
        Resolution parameter for cell clustering.
    genes_clusters_n_neighbors : int, default=5
        Number of neighbors for gene clustering.
    genes_clusters_resolution : float, default=3.0
        Resolution parameter for gene clustering.
    transcripts_graph_max_k : int, default=5
        Maximum number of edges per transcript in the local graph.
    transcripts_graph_max_dist : float, default=5.0
        Maximum edge distance for transcript graph construction.
    segmentation_graph_mode : {"nucleus", "cell"}, default="nucleus"
        Type of segmentation boundaries used for graph edges.
    segmentation_graph_negative_edge_rate : float, default=1.0
        Ratio of negative to positive edges in the segmentation graph.
    prediction_graph_mode : {"nucleus", "cell", "uniform"}, default="cell"
        Graph structure used during prediction.
    prediction_graph_max_k : int, default=3
        Maximum number of edges per transcript for prediction graphs.
    prediction_graph_max_dist : float, default=1.0
        Maximum distance for edges in prediction graphs.
    tiling_mode : {"adaptive", "square"}, default="adaptive"
        Strategy for spatial graph tiling (adaptive quadtree or grid).
    tiling_margin_training : float, default=20.0
        Margin width (in µm) added to tiles during training.
    tiling_margin_prediction : float, default=20.0
        Margin width (in µm) added to tiles during prediction.
    tiling_nodes_per_tile : int, default=50000
        Maximum number of nodes per tile for adaptive tiling.
    tiling_side_length : float, default=250.0
        Side length of square tiles (benchmarking only).
    training_fraction : float, default=0.75
        Fraction of tiles used for training; the rest for validation.
    edges_per_batch : int, default=1_000_000
        Maximum number of edges per batch in the DataLoader.
    transcript_field_overrides : dict or None, default=None
        Overrides applied to the platform's TranscriptFields dataclass. Keys
        must be valid field names (e.g. ``{'cell_id': 'my_col'}``).
    boundary_field_overrides : dict or None, default=None
        Overrides applied to the platform's BoundaryFields dataclass. Keys
        must be valid field names (e.g. ``{'cell_filename': 'my_file.parquet'}``).
    gene_corr_reference : sc.AnnData or None, default=None
        Optional reference AnnData object used to compute gene-gene correlation features.
    gene_missing_strategy : {"error", "warn", "remove", "fill"}, default="error"
        Strategy for handling genes present in the data but missing from the reference.
    transcripts : pl.DataFrame or pd.DataFrame or str or Path or None, default=None
        In-memory transcripts in the standard input format (`input_directory`
        is then None), or the path to a custom transcripts file (relative
        paths resolve against `input_directory`). Requires `boundaries` of the
        same kind, and `platform` if given as paths.
    boundaries : gpd.GeoDataFrame or str or Path or None, default=None
        In-memory boundaries in the standard input format, or the path to a
        custom boundaries file. A path replaces the cell boundaries and sets
        `prediction_graph_mode="cell"`, so the file defines the prediction
        polygons, one per training cell. Without `transcripts`,
        `platform="standard"` is needed for standard-format directories.
    low_memory : bool, default=False
        Stream transcripts instead of loading them: counts and node columns
        are computed with polars' streaming engine, and the tile store is
        written to `scratch_directory` (zarr) and read tile by tile. For
        datasets too large for memory; adaptive tiling only.
    scratch_directory : Path or None, default=None
        Directory for the on-disk tile store and other intermediates of
        `low_memory` mode (required with it).
    """
    input_directory: Path | None
    platform: str | None = None
    num_workers: int = field(default_factory=os.process_cpu_count)
    cells_representation_mode: Literal["pca", "morphology"] = "pca"
    cells_embedding_size: int | None = 128
    cells_min_counts: int = 10
    cells_clusters_n_neighbors: int = 10
    cells_clusters_resolution: float = 2.
    genes_min_counts: int = 100
    genes_clusters_n_neighbors: int = 5
    genes_clusters_resolution: float = 2.
    transcripts_graph_max_k: int = 5
    transcripts_graph_max_dist: float = 5.
    segmentation_graph_mode: Literal["nucleus", "cell"] = "nucleus"
    segmentation_graph_negative_edge_rate: float = 1.
    prediction_graph_mode: Literal["nucleus", "cell", "uniform"] = "cell"
    prediction_graph_max_k: int = 3
    prediction_graph_buffer_ratio: float = 0.05
    tiling_mode: Literal["adaptive", "square"] = "adaptive"  # TODO: Remove (benchmarking only)
    tiling_margin_training: float = 20.
    tiling_margin_prediction: float = 20.
    tiling_nodes_per_tile: int = 50_000
    tiling_side_length: float = 250.  # TODO: Remove (benchmarking only)
    training_fraction: float = 0.75
    edges_per_batch: int = 1_000_000
    transcript_field_overrides: dict | None = None
    boundary_field_overrides: dict | None = None
    gene_corr_reference_path: Path | None = None
    gene_missing_strategy: Literal["error", "remove", "fill"] = "error"
    debug_dir: Path | None = None
    transcripts: "pl.DataFrame | pd.DataFrame | str | Path | None" = None
    boundaries: "gpd.GeoDataFrame | str | Path | None" = None
    low_memory: bool = False
    scratch_directory: Path | None = None
    
    def __post_init__(self):
        """TODO: Description
        """
        super().__init__()

        # `transcripts` and `boundaries` come together, both in memory or both paths
        tx, bd = self.transcripts, self.boundaries
        is_mem = lambda x: x is not None and not isinstance(x, (str, Path))
        if tx is not None and bd is None:
            raise ValueError("`boundaries` must be given together with `transcripts`.")
        if tx is None and is_mem(bd):
            raise ValueError("In-memory `boundaries` need in-memory `transcripts`.")
        if tx is not None and is_mem(tx) != is_mem(bd):
            raise ValueError(
                "`transcripts` and `boundaries` must both be in memory or both be paths."
            )
        if is_mem(tx) and self.input_directory is not None:
            raise ValueError(
                "Give either `input_directory` or in-memory `transcripts` + `boundaries`."
            )
        if tx is not None and not is_mem(tx) and self.platform is None:
            raise ValueError(
                "`platform` is required with custom `transcripts` and `boundaries` "
                "paths, since it sets how the files are read. Options "
                "[main transcript columns]:\n" + describe_platforms()
            )
        if self.input_directory is None and tx is None:
            raise ValueError("`input_directory` is required without `transcripts` and `boundaries`.")
        if self.input_directory is None and not is_mem(tx) and self.platform != "standard":
            raise ValueError(
                "`input_directory` is required unless `platform` is 'standard' (or the inputs are in memory)."
            )
        if self.low_memory:
            if self.scratch_directory is None:
                raise ValueError("`low_memory` needs a `scratch_directory` for the on-disk tile store.")
            if self.tiling_mode != "adaptive":
                raise ValueError("`low_memory` supports only `tiling_mode='adaptive'`.")
            self.scratch_directory = Path(self.scratch_directory)
            self.scratch_directory.mkdir(parents=True, exist_ok=True)

        # setup logging
        self.logger = logging.getLogger(__name__)
        if self.debug_dir is not None:
            self.debug_dir = Path(self.debug_dir)
            self.debug_dir.mkdir(exist_ok=True, parents=True)
        
        # load data
        self.save_hyperparameters(ignore=["transcripts", "boundaries"])
        self.load()

    def load(self):
        """TODO: Description
        """
        # Load and prepare shared objects
        tx_fields = StandardTranscriptFields()
        bd_fields = StandardBoundaryFields()

        # Load standardized IST data
        self.logger.info("Reading data...")
        if self.transcripts is not None and not isinstance(self.transcripts, (str, Path)):
            if self.platform is not None:
                self.logger.warning(
                    f"`platform='{self.platform}'` is ignored for in-memory inputs, which must "
                    f"already be in the standard format (x, y, feature_name, cell_id)."
                )
            pp = StandardPreprocessor.from_data(self.transcripts, self.boundaries)
            self.transcripts = self.boundaries = None  # keep a single copy (pp)
        else:
            base = Path(self.input_directory) if self.input_directory is not None else Path.cwd()

            def rel(path, what):  # preprocessors glob relative to the input directory
                rel_path = os.path.relpath(path, base) if Path(path).is_absolute() else str(path)
                if not list(base.glob(rel_path)):
                    raise FileNotFoundError(f"Custom {what} file not found: '{path}'")
                return rel_path

            tx_overrides = self.transcript_field_overrides
            if self.transcripts is not None:
                tx_overrides = {**(tx_overrides or {}), "filename": rel(self.transcripts, "transcripts")}
            bd_overrides = self.boundary_field_overrides
            if self.boundaries is not None:
                # Custom boundaries are the prediction polygons, handled as cell boundaries
                key = "filename" if self.platform == "standard" else "cell_filename"
                bd_overrides = {**(bd_overrides or {}), key: rel(self.boundaries, "boundaries")}
                if self.prediction_graph_mode != "cell":
                    self.logger.warning(
                        f"Custom boundaries given: using prediction_graph_mode='cell' "
                        f"instead of '{self.prediction_graph_mode}'."
                    )
                    self.prediction_graph_mode = "cell"
            pp = get_preprocessor(
                base,
                platform=self.platform,
                transcript_field_overrides=tx_overrides,
                boundary_field_overrides=bd_overrides,
            )
        bd = pp.boundaries
        if self.low_memory:
            # never loaded: every use of `tx` below streams from the input files
            tx = pp.scan_transcripts()
            any_ = lambda e: tx.select(e.any()).collect(engine="streaming").item()
        else:
            tx = self.tx = pp.transcripts
            any_ = lambda e: tx.select(e.any()).item()

        # Fall back to cell mode when the data has no nucleus information
        if self.segmentation_graph_mode == "nucleus":
            has_nuclear_tx = any_(pl.col(tx_fields.compartment) == tx_fields.nucleus_value)
            has_nuclei = (bd[bd_fields.boundary_type] == bd_fields.nucleus_value).any()
            if not (has_nuclear_tx and has_nuclei):
                self.logger.warning(
                    "No nucleus information found in the input data; "
                    "falling back to segmentation_graph_mode='cell'."
                )
                self.segmentation_graph_mode = "cell"

        # Mask transcripts to reference segmentation
        if self.segmentation_graph_mode == "nucleus":
            compartments = [tx_fields.nucleus_value]
            boundary_type = bd_fields.nucleus_value
        elif self.segmentation_graph_mode == "cell":
            compartments = [
                tx_fields.nucleus_value,
                tx_fields.cytoplasmic_value,
            ]
            boundary_type = bd_fields.cell_value
        else:
            raise ValueError(
                f"Unrecognized segmentation graph mode: "
                f"'{self.segmentation_graph_mode}'."
            )
        tx_mask = pl.col(tx_fields.compartment).is_in(compartments)
        bd_mask = bd[bd_fields.boundary_type] == boundary_type


        gene_corr_reference = sc.read_h5ad(self.gene_corr_reference_path) if self.gene_corr_reference_path is not None else None

        # Generate reference AnnData
        self.logger.debug("Generating reference AnnData object...")
        self.ad = setup_anndata(
            transcripts=tx.filter(tx_mask),
            boundaries=bd[bd_mask],
            cell_column=tx_fields.cell_id,
            cells_embedding_size=self.cells_embedding_size,
            cells_min_counts=self.cells_min_counts,
            cells_clusters_n_neighbors=self.cells_clusters_n_neighbors,
            cells_clusters_resolution=self.cells_clusters_resolution,
            genes_min_counts=self.genes_min_counts,
            genes_clusters_n_neighbors=self.genes_clusters_n_neighbors,
            genes_clusters_resolution=self.genes_clusters_resolution,
            compute_morphology=(self.cells_representation_mode == "morphology"),
            gene_corr_reference=gene_corr_reference,
            gene_missing_strategy=self.gene_missing_strategy,
            low_memory=self.low_memory,
        )
        cells_embedding_key = (
            'X_pca' if self.cells_representation_mode == 'pca' else 'X_morphology'
        )

        if self.low_memory:
            self._load_low_memory(tx, tx_mask, bd, cells_embedding_key)
            self._finish_load(tx_fields)
            return

        self.logger.debug("Setting up node columns...")
        self.nodes = setup_nodes(
            transcripts=tx,
            adata=self.ad,
            segmentation_mask=tx_mask, # This is the original mask, which is correct
            cells_embedding_key=(
                'X_pca'
                if self.cells_representation_mode == 'pca'
                else 'X_morphology'
            ),
        )
        # Fail early on bad prediction polygons
        bd = prepare_boundaries(bd, self.ad, self.prediction_graph_mode)
        self.geometry = prediction_geometry(
            bd, self.prediction_graph_buffer_ratio, self.prediction_graph_mode,
        )

        if self.debug_dir is not None:
            self.logger.info(f"Saving processed data to {self.debug_dir / 'data.pt'}...")
            torch.save({'nodes': self.nodes, 'geometry': self.geometry}, self.debug_dir / "data.pt")

        self._setup_store()
        self._finish_load(tx_fields)

    def _load_low_memory(self, tx: pl.LazyFrame, tx_mask: pl.Expr, bd, cells_embedding_key: str):
        """Node columns streamed to parquet, then tiled into an on-disk store."""
        columns_path = self.scratch_directory / "transcript_columns.parquet"
        self.logger.info(f"Streaming transcript node columns to {columns_path}...")
        transcript_columns(tx, self.ad, tx_mask).sink_parquet(columns_path)

        bd_nodes = boundary_tensors(self.ad, cells_embedding_key)
        bd = prepare_boundaries(bd, self.ad, self.prediction_graph_mode)
        self.geometry = prediction_geometry(
            bd, self.prediction_graph_buffer_ratio, self.prediction_graph_mode,
        )
        if self.debug_dir is not None:
            self.logger.info(f"Saving processed data to {self.debug_dir / 'data.pt'}...")
            torch.save({'nodes': {'bd': bd_nodes}, 'geometry': self.geometry}, self.debug_dir / "data.pt")

        self.logger.info(f"Writing tile store to {self.scratch_directory / 'tile_store'}...")
        self.store, self.tiling = build_disk_store(
            columns_path, bd_nodes, self.tiling_nodes_per_tile,
            self.scratch_directory / "tile_store",
        )
        columns_path.unlink()
        self.geometry = self.geometry.iloc[self.store.perm['bd'].numpy()].reset_index(drop=True)

    def _finish_load(self, tx_fields):
        """Objects needed by the lightning model (both loading paths)."""
        self.tx_embedding = (
            pl
            .from_numpy(self.ad.varm['X_corr'])
            .cast(pl.Float32)
            .with_columns(
                pl.Series(self.ad.var.index).alias(tx_fields.feature))
        )
        self.tx_similarity = torch.tensor(
            self.ad.uns['gene_cluster_similarities'])
        self.bd_similarity = torch.tensor(
            self.ad.uns['cell_cluster_similarities'])
        
        if self.debug_dir is not None:
            import pickle
            self.logger.info(f"Saving training tiles to {self.debug_dir / 'tiles.pkl'}...")
            with open(self.debug_dir / "tiles.pkl", "wb") as f:
                pickle.dump(self.tiling.tiles, f)

        self.logger.debug("Data loading is complete.")

    def _setup_store(self):
        """Tile the nodes and group them by tile; reorders `self.nodes` and
        `self.geometry` (one geometry per 'bd' node) to the store's order."""
        node_positions = torch.vstack([
            self.nodes['tx']['pos'],
            self.nodes['bd']['pos'],
        ])
        self.logger.debug(
            f"Tiling graph: {len(node_positions)} positions, "
            f"mode='{self.tiling_mode}'"
        )
        if self.tiling_mode == "adaptive":
            self.logger.debug(
                f"  → QuadTreeTiling (max_tile_size={self.tiling_nodes_per_tile})"
            )
            self.tiling = QuadTreeTiling(
                positions=node_positions,
                max_tile_size=self.tiling_nodes_per_tile,
            )
        #TODO: Remove (benchmarking only)
        elif self.tiling_mode == "square":
            self.tiling = SquareTiling(
                positions=node_positions,
                side_length=self.tiling_side_length,
            )
        else:
            raise ValueError(
                f"Unrecognized tiling strategy: '{self.tiling_mode}'."
            )

        self.store = TileStore(self.nodes, self.tiling)
        self.geometry = self.geometry.iloc[self.store.perm['bd'].numpy()].reset_index(drop=True)

    def setup(self, stage: str):
        """TODO: Description
        """
        # Tile dataset (inner margin) for training
        self.logger.debug(f"Preparing '{stage}' dataset with tiling margin "
                          f"{self.tiling_margin_training} µm...")
        if stage == "fit":
            self.fit_dataset = TileFitDataset(
                store=self.store,
                tiling=self.tiling,
                margin=self.tiling_margin_training,
                max_k=self.transcripts_graph_max_k,
                max_dist=self.transcripts_graph_max_dist,
            )
            # Setup training-validation split
            n = len(self.fit_dataset)
            indices = torch.randperm(n)
            split = int(self.training_fraction * n)
            self.train_indices = indices[:split]
            self.val_indices = indices[split:]

        # Tile dataset (outer margin) for prediction
        if stage == "predict":
            self.predict_dataset = TilePredictDataset(
                store=self.store,
                tiling=self.tiling,
                margin=self.tiling_margin_prediction,
                geometry=self.geometry,
                max_k=self.transcripts_graph_max_k,
                max_dist=self.transcripts_graph_max_dist,
                prediction_max_k=self.prediction_graph_max_k,
                mode=self.prediction_graph_mode,
            )
        
        # Setup
        setup = super().setup(stage)
        self.logger.debug(f"Tiling '{stage}' is complete.")

        return setup

    def teardown(self, stage: str) -> None:
        """TODO: Description
        """
        # Clean up data objects no longer needed
        if stage == "fit":
            del self.fit_dataset
            gc.collect()

        if stage == "predict":
            del self.predict_dataset

    def train_dataloader(self):
        """TODO: Description
        """
        sampler = PartitionSampler(
            self.fit_dataset,
            max_num=self.edges_per_batch,
            mode="edge",
            weights=self.fit_dataset.edge_bounds,
            subset=self.train_indices.clone(),
            shuffle=True,
        )
        return DataLoader(
            self.fit_dataset,
            batch_sampler=sampler,
            num_workers=self.num_workers,
        )
    
    def val_dataloader(self):
        """TODO: Description
        """
        sampler = PartitionSampler(
            self.fit_dataset,
            max_num=self.edges_per_batch,
            mode="edge",
            weights=self.fit_dataset.edge_bounds,
            subset=self.val_indices.clone(),
            shuffle=False,
        )
        return DataLoader(
            self.fit_dataset,
            batch_sampler=sampler,
            num_workers=self.num_workers,
        )

    def predict_dataloader(self):
        """TODO: Description
        """
        sampler = PartitionSampler(
            self.predict_dataset,
            max_num=self.edges_per_batch,
            mode="edge",
            # an oversized tile gets a batch of its own rather than an error
            weights=[min(w, self.edges_per_batch) for w in self.predict_dataset.edge_bounds],
            shuffle=False,
        )
        # TODO: Consider pinning memory: https://docs.pytorch.org/docs/stable/data.html#memory-pinning
        return DataLoader(
            self.predict_dataset,
            batch_sampler=sampler,
            shuffle=False,
            num_workers=self.num_workers,
        )
