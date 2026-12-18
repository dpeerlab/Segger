from torch.nn.functional import normalize
from scipy import sparse as sp
import geopandas as gpd
import polars as pl
import pandas as pd
import scanpy as sc
import numpy as np
import sklearn
import torch
import warnings

from ...io.fields import TrainingTranscriptFields, TrainingBoundaryFields
from segger.geometry.morphology import get_polygon_props

# cupyx/cuml/phenograph_rapids are imported inside setup_anndata so anndata_from_transcripts
# stays importable without a GPU (e.g. for segger export on a CPU-only machine).

def anndata_from_transcripts(
    tx: pl.DataFrame | pl.LazyFrame,
    feature_column: str,
    cell_id_column: str,
    score_column: str | None = None,
    coordinate_columns: list[str] | None = None,
):
    """Cell x gene counts from transcripts.

    `tx` may be lazy: every aggregate is then collected with the streaming
    engine, so the transcripts are never loaded at once.
    """
    done = ((lambda q: q.collect(engine="streaming"))
            if isinstance(tx, pl.LazyFrame) else (lambda q: q))
    # Remove non-nuclear transcript
    tx = tx.filter(pl.col(cell_id_column).is_not_null())
    # Get sparse counts from transcripts
    feature_idx = done(tx.select(
        feature_column).unique().with_row_index())
    segment_idx = done(tx.select(
        cell_id_column).unique().with_row_index())
    groupby = (
        tx
        .with_columns(
            # Map feature to numeric id
            pl.col(feature_column)
            .replace_strict(
                old=feature_idx[feature_column],
                new=feature_idx["index"],
                return_dtype=pl.UInt32,
            )
            .alias('_fid'),
            # Map segmentation to numeric id
            pl.col(cell_id_column)
            .replace_strict(
                old=segment_idx[cell_id_column],
                new=segment_idx["index"],
                return_dtype=pl.UInt32,
            )
            .alias('_sid'),
        )
        # Create sparse count matrix
        .group_by(['_sid', '_fid'])
    )
    # Get correlation matrix
    ijv = done(groupby.len()).to_numpy().T
    X = sp.coo_matrix((ijv[2], ijv[:2])).tocsr()
    
    # To AnnData
    adata = sc.AnnData(
        X=X,
        obs=pd.DataFrame(
            index=(
                segment_idx
                .get_column(cell_id_column)
                .to_numpy()
                .astype(str)
            )
        ),
        var=pd.DataFrame(
            index=(
                feature_idx
                .get_column(feature_column)
                .to_numpy()
                .astype(str)
            )
        ),
    )
    # Optionally: Add transcript scores
    if score_column is not None:
        ijv = done(groupby.agg(pl.col(score_column).mean())).to_numpy().T
        adata.layers[f'{score_column}_scores'] = sp.coo_matrix(
            (ijv[2], ijv[:2].astype(int))).tocsr()

    # Optionally: Add coordinates
    if coordinate_columns is not None:
        centroids = done(
            tx
            .group_by(cell_id_column)
            .agg([pl.col(c).mean().alias(c) for c in coordinate_columns])
        )
        coords = (
            centroids
            .to_pandas()
            .set_index(cell_id_column)
            .loc[adata.obs.index, coordinate_columns]
        )
        adata.obsm["X_spatial"] = coords.values

    return adata


def get_cluster_cosine_similarity(
    embedding: torch.Tensor,
    clusters: torch.Tensor,
) -> torch.Tensor:
    """TODO: Add description.
    """
    # Get label mapping
    unique, inverse = clusters.unique(sorted=False, return_inverse=True)
    
    # Empty output tensor
    k = unique.numel()
    sums = torch.zeros(
        k,
        embedding.size(1),
        dtype=embedding.dtype,
        device=embedding.device,
    )
    # Compute average cosine distance
    embedding = normalize(embedding, p=2, dim=1, eps=1e-8)
    sums.index_add_(0, inverse, embedding)
    counts = torch.bincount(inverse, minlength=k).unsqueeze(1)
    means = sums / counts

    return means @ means.T


def gene_correlation(counts: sp.csr_matrix, chunk: int = 20_000) -> np.ndarray:
    """`np.corrcoef(counts.todense().T)` without the dense cells x genes matrix.

    Accumulates the gene x gene Gram matrix and column sums over chunks of
    cells on the GPU (float64), so memory is one dense chunk plus genes**2.
    """
    import cupy as cp
    n, g = counts.shape
    gram = cp.zeros((g, g), dtype=cp.float64)
    sums = cp.zeros(g, dtype=cp.float64)
    for start in range(0, n, chunk):
        dense = cp.asarray(counts[start:start + chunk].toarray(), dtype=cp.float64)
        gram += dense.T @ dense
        sums += dense.sum(axis=0)
        del dense
    mean = sums / n
    cov = (gram - n * cp.outer(mean, mean)) / (n - 1)
    del gram
    std = cp.sqrt(cp.clip(cp.diag(cov), 0, None))
    std[std <= 1e-12 * std.max()] = cp.nan  # constant genes: NaN like np.corrcoef, not rounding noise
    with np.errstate(divide='ignore', invalid='ignore'):
        corr = cov / cp.outer(std, std)
    return cp.clip(corr, -1, 1).get()  # NaN (constant genes) passes through, as in np.corrcoef


def setup_anndata(
    transcripts: pl.DataFrame,
    boundaries: gpd.GeoDataFrame,
    cell_column: str, 
    cells_embedding_size: int,
    cells_min_counts: int,
    cells_clusters_n_neighbors: int,
    cells_clusters_resolution: float,
    genes_min_counts: int,
    genes_clusters_n_neighbors: int,
    genes_clusters_resolution: float,
    compute_morphology: bool = False,
    gene_corr_reference: sc.AnnData | None = None,
    gene_missing_strategy: str = "error",
    low_memory: bool = False,
):
    """TODO: Add description.

    `low_memory`: `transcripts` may be lazy (streamed), and the gene
    correlation is computed in chunks instead of on dense counts.
    """
    import cupyx
    import cuml
    from .neighbors import phenograph_rapids

    # Standard fields
    tx_fields = TrainingTranscriptFields()
    bd_fields = TrainingBoundaryFields()

    # Build AnnData from transcript counts
    ad = anndata_from_transcripts(
        transcripts,
        tx_fields.feature,
        cell_column,
        coordinate_columns=[tx_fields.x, tx_fields.y],
    )

    # Map boundary cell IDs to boundary index
    obs = ad.obs.join(
        (
            boundaries
            .reset_index(names=bd_fields.index)
            .set_index(bd_fields.id, verify_integrity=True)
            .get(bd_fields.index)
        ),
        how="left",
        validate="1:1",
    )
    unmatched = obs[bd_fields.index].isna()
    if unmatched.any():
        warnings.warn(
            f"{unmatched.sum()} of {len(obs)} cells have transcripts but no "
            "matching boundary. These cells will be removed."
        )
        ad = ad[~unmatched.values].copy()
        obs = obs[~unmatched.values]
    ad.obs = obs.reset_index(names=bd_fields.id).set_index(bd_fields.index, verify_integrity=True)

    # Explicitly sort indices for reproducibility
    ad = ad[ad.obs.index.sort_values(), ad.var.index.sort_values()].copy()

    # Normalise data
    def _normalise(adata: sc.AnnData) -> sc.AnnData:
        adata.obs.loc[:, "n_counts"] = adata.X.sum(1).A.flatten()
        adata.obs.loc[:, "filtered"] = adata.obs["n_counts"].ge(cells_min_counts)
        adata.layers["norm"] = adata.X.copy()
        target_sum = adata.obs.loc[adata.obs["filtered"], "n_counts"].median()
        sc.pp.normalize_total(adata, target_sum=target_sum, use="layers.norm")
        return adata

    # Select genes passing the count threshold
    ad.var['n_counts'] = ad.X.sum(0).A.flatten()
    gene_mask = ad.var['n_counts'].ge(genes_min_counts)

    # Reconcile genes with the reference before filtering and normalising
    if gene_corr_reference is not None:

        # assert that reference contains raw counts
        is_int_dtype = np.issubdtype(gene_corr_reference.X.dtype, np.integer)
        is_int_value = np.all(gene_corr_reference.X.data.astype(int)[:1000] == gene_corr_reference.X.data[:1000])
        assert is_int_dtype or is_int_value, "adata_reference.X should contain raw counts, but appears to be normalized. Please provide raw counts for gene_corr_reference.X."

        # assert that all genes in the data are in the reference too.
        genes_not_in_reference = list(set(ad.var.index[gene_mask]) - set(gene_corr_reference.var.index))
        if len(genes_not_in_reference) > 0:
            msg = f"WARNING: {len(genes_not_in_reference)} genes are in the data, but not in the provided gene correlation reference."
            for gene in genes_not_in_reference[:5]: # print up to 5 missing genes
                msg += f"\n - {gene}"
            if len(genes_not_in_reference) > 5:
                msg += f"\n - ... and {len(genes_not_in_reference) - 5} more."

            # Handle missing genes
            if gene_missing_strategy == "error":
                raise ValueError(msg)
            elif gene_missing_strategy == "remove":
                warnings.warn(msg + "\nThese genes will be removed from the data.")
                gene_mask &= ~ad.var.index.isin(genes_not_in_reference)
            elif gene_missing_strategy == "fill":
                # TODO: Fill missing gene correlations with data-based estimates after line 247(?)
                raise NotImplementedError("gene_missing_strategy='fill' is not implemented yet.")
            else:
                raise ValueError(f"Unknown gene_missing_strategy: {gene_missing_strategy}. Choose from 'error', 'remove', or 'fill'.")

    # Filter genes and normalise
    ad = _normalise(ad[:, gene_mask].copy())

    # Prepare reference
    if gene_corr_reference is not None:

        # subset and put reference genes in same order as sample genes
        ref = gene_corr_reference[:, ad.var.index].copy()

        # assert that genes taken from the reference pass count thresholds
        ref.var['n_counts'] = ref.X.sum(0).A.flatten()
        failing_genes = ref.var[ref.var['n_counts'] < genes_min_counts]
        assert len(failing_genes) == 0, (f"{len(failing_genes)} genes in the gene_corr_reference fail the genes_min_counts threshold, including: {', '.join(failing_genes.index[:5])}.")

        # normalise
        ref = _normalise(ref)
        counts = ref.layers['norm']
    else:
        #create counts from the sample the same way
        counts = ad[ad.obs['filtered']].layers['norm']
    
    #create gene gene correlation matrix, and run pca on that to create the gene embeddings 
    C = (gene_correlation(counts) if low_memory
         else np.corrcoef(np.asarray(counts.todense()).T))
    C = np.nan_to_num(C, 0, posinf=True, neginf=True)
    model = sklearn.decomposition.PCA(n_components=cells_embedding_size)
    ad.varm['X_corr'] = model.fit_transform(C)
    del C, model

    # Build PCs on filtered cells and project all cells
    counts_sparse_gpu = cupyx.scipy.sparse.csr_matrix(ad.layers['norm'])
    model = cuml.PCA(n_components=cells_embedding_size)
    model.fit(counts_sparse_gpu[ad.obs['filtered'].values])
    ad.obsm['X_pca'] = model.transform(counts_sparse_gpu).get()
    del counts_sparse_gpu, model
    del ad.layers['norm']  # only needed for the embeddings above

    # Compute clusters on filtered cells
    cell_clusters = phenograph_rapids(
        ad[ad.obs['filtered']].obsm['X_pca'],
        n_neighbors=cells_clusters_n_neighbors,
        resolution=cells_clusters_resolution,
        min_size=100,
    )
    ad.obs['phenograph_cluster'] = -1 # removed cells have no cluster
    ad.obs.loc[ad.obs['filtered'], 'phenograph_cluster'] = cell_clusters
    ad.obs['phenograph_cluster'] = pd.Categorical(ad.obs['phenograph_cluster'])

    # Compute pairwise cosine similarities among cell clusters
    ad.uns['cell_cluster_similarities'] = get_cluster_cosine_similarity(
        embedding=torch.tensor(ad.obsm['X_pca']),
        clusters=torch.tensor(ad.obs['phenograph_cluster'].values),
    ).numpy()

    # Compute clusters on genes from embedding
    ad.var['phenograph_cluster'] = phenograph_rapids(
        ad.varm['X_corr'],
        n_neighbors=genes_clusters_n_neighbors,
        resolution=genes_clusters_resolution,
        min_size=-1,
    )
    ad.var['phenograph_cluster'] = pd.Categorical(ad.var['phenograph_cluster'])

    # Compute pairwise cosine similarities among gene clusters
    ad.uns['gene_cluster_similarities'] = get_cluster_cosine_similarity(
        embedding=torch.tensor(ad.varm['X_corr']),
        clusters=torch.tensor(ad.var['phenograph_cluster'].values),
    ).numpy()
    # Add cell and gene numeric encodings to AnnData
    ad.obs[tx_fields.cell_encoding] = np.arange(len(ad.obs)).astype(int)
    ad.var[tx_fields.gene_encoding] = np.arange(len(ad.var)).astype(int)

    if compute_morphology:
        # # make sure index matches by cell_id
        boundaries = boundaries.set_index(bd_fields.id, verify_integrity=True)
        boundaries = boundaries.loc[ad.obs[bd_fields.id]]
        # Compute morphology properties and add to AnnData
        morpho_props = get_polygon_props(
            boundaries.geometry,
            area=True,
            convexity=True,
            elongation=True,
            circularity=True,
        )
        for col in morpho_props.columns:
            ad.obs[col] = morpho_props[col].values
        # concat all morphology properties into a single embedding
        ad.obsm['X_morphology'] = morpho_props.to_numpy(dtype=np.float32)
    return ad
