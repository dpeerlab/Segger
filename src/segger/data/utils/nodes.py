from typing import Literal
import geopandas as gpd
import polars as pl
import scanpy as sc
import logging
import torch

from ...io import TrainingBoundaryFields, TrainingTranscriptFields

logger = logging.getLogger(__name__)


def transcript_columns(
    transcripts: pl.DataFrame | pl.LazyFrame,
    adata: sc.AnnData,
    segmentation_mask: pl.Expr | pl.Series,
    cells_clusters_column: str = 'phenograph_cluster',
    cells_encoding_column: str = 'cell_encoding',
    genes_clusters_column: str = 'phenograph_cluster',
    genes_encoding_column: str = 'gene_encoding',
) -> pl.DataFrame | pl.LazyFrame:
    """Per-transcript node columns: gene encoding and cluster, row index,
    position, and the encoding of the reference cell (null: none).

    Lazy in, lazy out: the low-memory pipeline streams this to disk.
    Transcripts of genes not in `adata` are dropped (inner join).
    """
    tx_fields = TrainingTranscriptFields()
    bd_fields = TrainingBoundaryFields()
    # joins need both sides lazy, or both eager
    like = (lambda df: df.lazy()) if isinstance(transcripts, pl.LazyFrame) else (lambda df: df)

    # List of columns to potentially drop
    drop_columns = [
        tx_fields.cell_encoding,
        tx_fields.gene_encoding,
        tx_fields.cell_cluster,
        tx_fields.gene_cluster,
    ]
    return (
        transcripts
        # Reset columns
        .drop(drop_columns, strict=False)
        # Add gene embedding and clusters
        .join(
            like(pl.from_pandas(
                adata.var[[genes_encoding_column, genes_clusters_column]],
                include_index=True
            )),
            left_on=tx_fields.feature,
            right_on=adata.var.index.name if adata.var.index.name else 'None',
        )
        .rename(
            {
                genes_clusters_column: tx_fields.gene_cluster,
                genes_encoding_column: tx_fields.gene_encoding,
            },
            strict=False,
        )
        # Add cell embedding and clusters
        .with_columns(
            pl
            .when(segmentation_mask)
            .then(pl.col(tx_fields.cell_id))
            .alias('join_id_cell')
        )
        .join(
            like(pl.from_pandas(
                adata.obs[[bd_fields.id, cells_encoding_column, 
                           cells_clusters_column]],
                include_index=True,
            )),
            left_on='join_id_cell',
            right_on=bd_fields.id,
            how='left',
        )
        .drop('join_id_cell')
        .rename(
            {
                cells_clusters_column: tx_fields.cell_cluster,
                cells_encoding_column: tx_fields.cell_encoding,
            },
            strict=False,
        )
        .with_columns(pl.col(tx_fields.cell_cluster).fill_null(-1))
        # Recast encodings for efficiency
        .cast({
            tx_fields.gene_encoding: pl.UInt16,
            tx_fields.cell_encoding: pl.UInt32,
        })
        .select([
            tx_fields.gene_encoding, tx_fields.gene_cluster, tx_fields.row_index,
            tx_fields.x, tx_fields.y, tx_fields.cell_encoding,
        ])
    )


def transcript_tensors(columns: pl.DataFrame) -> dict[str, torch.Tensor]:
    """'tx' node tensors from `transcript_columns` output (all of it, or a batch)."""
    tx_fields = TrainingTranscriptFields()
    return {
        'x': columns[tx_fields.gene_encoding].to_torch(),
        'cluster': columns[tx_fields.gene_cluster].to_torch(),
        'index': columns[tx_fields.row_index].to_torch(),
        'pos': columns[[tx_fields.x, tx_fields.y]].to_torch(),
        'bd_idx': columns[tx_fields.cell_encoding].cast(pl.Int32).fill_null(-1).to_torch(),
    }


def boundary_tensors(
    adata: sc.AnnData,
    cells_embedding_key: str = 'X_pca',
    cells_clusters_column: str = 'phenograph_cluster',
    cells_encoding_column: str = 'cell_encoding',
) -> dict[str, torch.Tensor]:
    """'bd' node tensors, one row per cell of `adata`."""
    return {
        'x': torch.tensor(adata.obsm[cells_embedding_key]).to(torch.float),
        'cluster': torch.tensor(adata.obs[cells_clusters_column].values).to(torch.int),
        'index': torch.tensor(adata.obs[cells_encoding_column].values).to(torch.int),
        'pos': torch.tensor(adata.obsm['X_spatial']).to(torch.float),
    }


def setup_nodes(
    transcripts: pl.DataFrame,
    adata: sc.AnnData,
    segmentation_mask: pl.Expr | pl.Series,
    cells_embedding_key: str = 'X_pca',
    cells_clusters_column: str = 'phenograph_cluster',
    cells_encoding_column: str = 'cell_encoding',
    genes_embedding_key: str = 'X_corr',
    genes_clusters_column: str = 'phenograph_cluster',
    genes_encoding_column: str = 'gene_encoding',
) -> dict[str, dict[str, torch.Tensor]]:
    """Node columns `{'tx': {...}, 'bd': {...}}`; edges are built per tile.

    `['tx']['bd_idx']` is the boundary row of each transcript's reference
    cell (-1: none), i.e. the tx->bd reference edges in one int per transcript.
    """
    logger.debug(f"Setting up nodes with {len(transcripts)} transcripts and {len(adata)} cells")
    columns = transcript_columns(
        transcripts, adata, segmentation_mask,
        cells_clusters_column, cells_encoding_column,
        genes_clusters_column, genes_encoding_column,
    )
    return {
        'tx': transcript_tensors(columns),
        'bd': boundary_tensors(
            adata, cells_embedding_key, cells_clusters_column, cells_encoding_column,
        ),
    }


def prepare_boundaries(
    boundaries: gpd.GeoDataFrame,
    adata: sc.AnnData,
    prediction_graph_mode: Literal["nucleus", "cell", "uniform"],
) -> gpd.GeoDataFrame:
    """Boundaries in AnnData order, checked to have one prediction polygon per cell."""
    bd_fields = TrainingBoundaryFields()

    boundaries = (
        boundaries
        .reset_index(names=bd_fields.index)
        .set_index(bd_fields.id)
        .loc[adata.obs[bd_fields.id]]
        .reset_index(bd_fields.id)
        .set_index(bd_fields.index)
    )

    # check that every cell id has a corresponding prediction polygon
    if prediction_graph_mode != "uniform":
        boundary_type = (bd_fields.cell_value if prediction_graph_mode == "cell"
                         else bd_fields.nucleus_value)
        pred_ids = boundaries.loc[
            boundaries[bd_fields.boundary_type] == boundary_type, bd_fields.id
        ].astype(str).tolist()
        cell_ids = adata.obs[bd_fields.id].astype(str).tolist()
        if pred_ids != cell_ids:
            missing = sorted(set(cell_ids) - set(pred_ids))
            raise ValueError(
                f"Prediction boundaries (mode='{prediction_graph_mode}') must have exactly one "
                f"'{boundary_type}' polygon for each of the {len(cell_ids)} cells; "
                f"{len(missing)} cells have none (e.g. {missing[:5]}) and "
                f"{len(set(pred_ids) - set(cell_ids))} polygons match no cell."
            )

    return boundaries
