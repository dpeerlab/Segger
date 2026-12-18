import gc
import logging
import numpy as np
from lightning.pytorch.callbacks import BasePredictionWriter
from skimage.filters import threshold_yen
from .utils.threshold import threshold_li_custom
from lightning.pytorch import Trainer, LightningModule
from torch_geometric.data import HeteroData
from typing import Any, Iterable, Sequence
from pathlib import Path
import polars as pl
import torch
from ..io import TrainingTranscriptFields, TrainingBoundaryFields
from . import ISTDataModule

logger = logging.getLogger(__name__)


class ISTSegmentationWriter(BasePredictionWriter):
    """TODO: Description

    Parameters
    ----------
    output_directory : Path
        Path to write outputs.

    With `low_memory`, predictions are written to `scratch_directory` batch
    by batch and the segmentation is streamed from there, instead of keeping
    all predictions in memory (use `trainer.predict(...,
    return_predictions=False)`). Rows are then in prediction (tile) order,
    not sorted by row index.
    """
    FLUSH_ROWS = 20_000_000
    THRESHOLD_BATCH_ROWS = 250_000_000  # ~1.5 GB of (gene, similarity) per batch

    def __init__(
            self,
            output_directory: Path,
            debug: bool = False,
            low_memory: bool = False,
            scratch_directory: Path | None = None,
        ):
        # "write" callback at the end of prediction epoch (or per batch, low-memory)
        super().__init__(write_interval="batch" if low_memory else "epoch")
        self.output_directory = Path(output_directory)
        self.low_memory = low_memory
        if low_memory:
            if scratch_directory is None:
                raise ValueError("`low_memory` needs a `scratch_directory` for predictions.")
            self.parts_directory = Path(scratch_directory) / "predictions"
            self._buffer, self._buffered, self._n_parts = [], 0, 0

        # setup debugging
        self.debug = debug
        self.path_debug = None
        self.n_tx_predicted = 0
        if debug:
            self.path_debug = output_directory / "debug"
            self.path_debug.mkdir(exist_ok=True, parents=True)

    def write_on_epoch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        predictions: Sequence[list], 
        batch_indices: Sequence[Any],
    ):
        """TODO: Description
        """
        
        # Check datamodule for AnnData input
        if not isinstance(trainer.datamodule, ISTDataModule):
            raise TypeError(
                f"Expected data module to be `ISTDataModule` but got "
                f"{type(trainer.datamodule).__name__}."
            )
        if not hasattr(trainer.datamodule, "ad"):
            raise ValueError("Data module has no attribute `ad`.")
        
        # write predictions as pickle
        if self.debug:
            import pickle
            logger.debug(f"Saving predictions to {self.path_debug / 'predictions.pkl'}")
            with open(self.path_debug / "predictions.pkl", "wb") as f:
                pickle.dump(predictions, f)

        # segment transcripts
        logger.debug("Assigning transcripts to cells...")
        obs = trainer.datamodule.ad.obs
        segmentation = self.assign_transcripts_to_cells(obs, predictions, logger=logger)

        # add x/y coordinates and a `filtered` flag for assigned transcripts
        tx_fields = TrainingTranscriptFields()
        segmentation = (
            segmentation
            .join(
                trainer.datamodule.tx.select([tx_fields.row_index, tx_fields.x, tx_fields.y, tx_fields.feature]),
                on=tx_fields.row_index,
                how="left",
            )
            .with_columns(
                (
                    pl.col("segger_cell_id").is_not_null()
                    & pl.col("converged")
                    & (pl.col("segger_similarity") >= pl.col("similarity_threshold"))
                ).alias("filtered")
            )
        )

        # write transcripts
        logger.info(f"Writing results to {self.output_directory}...")
        segmentation.write_parquet(self.output_directory / 'segger_segmentation.parquet')

    @classmethod
    def assign_transcripts_to_cells(
        cls,
        obs: pl.DataFrame,
        predictions: Sequence[list],
        logger: logging.Logger | None = None,
    ) -> pl.DataFrame:
        """TODO: Description

        `logger` is a parameter here to allow this function to be called independently.
        """
        
        # Get fields
        tx_fields = TrainingTranscriptFields()
        bd_fields = TrainingBoundaryFields()
        
        # Create segmentation output
        if logger is None:
            logger = logging.getLogger(__name__)
        logger.debug("Preparing predictions...")
        
        segmentation = (
            pl
            .concat(
                [
                    pl.from_torch(
                        torch.hstack([batch[0] for batch in predictions]),
                        schema=[tx_fields.row_index]
                    ),
                    pl.from_torch(
                        torch.hstack([batch[1] for batch in predictions]),
                        schema={bd_fields.cell_encoding: pl.Int64},
                    ),
                    pl.from_torch(
                        torch.hstack([batch[2] for batch in predictions]),
                        schema=["segger_similarity"]
                    ),
                    pl.from_torch(
                        torch.hstack([batch[3] for batch in predictions]),
                        schema={tx_fields.feature: pl.Int64},
                    ),
                ],
                how='horizontal'
            )
            .with_columns(
                pl
                .col(bd_fields.cell_encoding)
                .replace(-1, None)
                .cast(pl.Int64)
            )
            .join(
                (
                    pl
                    .from_pandas(obs[[
                        bd_fields.id,
                        bd_fields.cell_encoding
                    ]])
                    .with_columns(
                        pl
                        .col(bd_fields.cell_encoding)
                        .cast(pl.Int64)
                    )
                ),
                on=bd_fields.cell_encoding,
                how="left",
            )
            .rename({bd_fields.id: "segger_cell_id"})
            .drop(bd_fields.cell_encoding)
            .sort(
                by=[tx_fields.row_index, "segger_similarity"],
                descending=[False, True],
            )
            .unique(tx_fields.row_index, keep="first")
        )
        
        # Per-gene thresholding (iterative to reduce memory usage)
        logger.info(f"Finding per-gene similarity thresholds, using {segmentation.shape[0]/1e6:.1f}M transcripts...")
        assigned = segmentation.filter(pl.col('segger_cell_id').is_not_null())
        thresholds = cls.feature_thresholds(
            ((f[0], g["segger_similarity"]) for f, g in assigned.group_by(tx_fields.feature)), logger,
        )
        del assigned

        # Join
        logger.debug("Joining thresholds with segmentation...")
        segmentation = (
            segmentation
            .join(thresholds, on=tx_fields.feature, how='left')
            .drop(tx_fields.feature)
        )

        logger.debug("Segmentation complete.")
        return segmentation

    @staticmethod
    def feature_thresholds(
        groups: Iterable[tuple[Any, pl.Series]], logger: logging.Logger,
    ) -> pl.DataFrame:
        """Per-gene similarity thresholds from `(feature, segger_similarity)`
        pairs, one per gene, over its assigned transcripts; genes that fail
        to converge get the median threshold of the others. Only one gene's
        similarities need be in memory at a time."""
        tx_fields = TrainingTranscriptFields()

        n = 10_000_000
        thresholds = []
        failed_to_converge = []

        for i, (feature, arr) in enumerate(groups):

            # log step
            if (i + 1) % 50 == 0:
                logger.debug(f"Processing feature {i+1} (feature {feature} | transcripts {arr.shape[0]/1e3:.1f}K)...")

            # sample if too many
            if arr.shape[0] > n:
                arr = arr.sample(n=n, seed=0)
            arr = arr.to_numpy()

            # threshold
            try:
                tye = threshold_yen(arr)
                tli = threshold_li_custom(arr, max_iter=250)
                threshold = min(tye, tli)
            except StopIteration:
                logger.debug(f"Failed to converge {feature}. Will use 50% quantile of segger similarities of other genes as cutoff.")
                failed_to_converge.append(feature)
                continue

            # append threshold
            thresholds.append({tx_fields.feature: feature, "similarity_threshold": threshold.item(), "converged": True})
            
            # cleanup
            del arr

        #  move from loop to after: ctx_hp 55.4s → 2.3s, pancreas 83.0s → 1.4s)
        gc.collect()

        # backfill failed features in using the 80% quantile of thresholds
        global_threshold = np.quantile([t["similarity_threshold"] for t in thresholds], .5)
        for feature in failed_to_converge:
            thresholds.append({tx_fields.feature: feature, "similarity_threshold": global_threshold, "converged": False})
        logger.debug(f"Global Threshold: {global_threshold} | Used this to backfill {len(failed_to_converge)} features.")
        return pl.DataFrame(thresholds)

    @classmethod
    def thresholds_from_parts(
        cls, assigned: pl.LazyFrame, batch_rows: int = THRESHOLD_BATCH_ROWS,
    ) -> pl.DataFrame:
        """`feature_thresholds` of the (lazy) assigned predictions, collected a
        batch of genes (~`batch_rows` transcripts) at a time; a gene with more
        transcripts than that is a batch of its own."""
        tx_fields = TrainingTranscriptFields()
        gene, sim = tx_fields.feature, "segger_similarity"
        assigned = assigned.select(pl.col(gene).cast(pl.UInt16), sim)
        counts = (
            assigned.group_by(gene).len().collect(engine="streaming")
            .sort(gene)
            .with_columns(batch=(pl.col("len").cum_sum() - pl.col("len")) // batch_rows)
        )

        def groups():
            for (_,), batch_counts in counts.group_by("batch", maintain_order=True):
                # stable sort: each gene's rows keep their order, so sampling matches the in-memory path
                batch = (
                    assigned.filter(pl.col(gene).is_in(batch_counts[gene].implode()))
                    .collect(engine="streaming")
                    .sort(gene, maintain_order=True)[sim]
                )
                offset = 0
                for g, n in batch_counts.select(gene, "len").iter_rows():
                    yield g, batch.slice(offset, n)
                    offset += n

        return cls.feature_thresholds(groups(), logger)

    # Low-memory path: predictions go to disk batch by batch
    def write_on_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        prediction: Any,
        batch_indices: Sequence[int] | None,
        batch: HeteroData,
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        tx_fields = TrainingTranscriptFields()
        bd_fields = TrainingBoundaryFields()
        src, seg, sim, gene = prediction
        pos = batch['tx']['pos'][batch['tx']['predict_mask']].cpu()
        self._buffer.append(pl.DataFrame({
            tx_fields.row_index: src.numpy(),
            bd_fields.cell_encoding: seg.numpy().astype(np.int64),
            "segger_similarity": sim.numpy(),
            tx_fields.feature: gene.numpy().astype(np.int64),
            tx_fields.x: pos[:, 0].numpy(),
            tx_fields.y: pos[:, 1].numpy(),
        }))
        self._buffered += len(src)
        if self._buffered >= self.FLUSH_ROWS:
            self._flush()

    def _flush(self):
        if not self._buffer:
            return
        self.parts_directory.mkdir(parents=True, exist_ok=True)
        pl.concat(self._buffer).write_parquet(self.parts_directory / f"part_{self._n_parts:06d}.parquet")
        self._buffer, self._buffered = [], 0
        self._n_parts += 1

    def on_predict_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.low_memory and self.parts_directory.exists():
            import shutil
            shutil.rmtree(self.parts_directory)

    def on_predict_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if not self.low_memory:
            return super().on_predict_epoch_end(trainer, pl_module)
        self._flush()
        tx_fields = TrainingTranscriptFields()
        bd_fields = TrainingBoundaryFields()
        dm = trainer.datamodule
        parts = pl.scan_parquet(self.parts_directory / "*.parquet")

        logger.info("Finding per-gene similarity thresholds...")
        thresholds = self.thresholds_from_parts(
            parts.filter(pl.col(bd_fields.cell_encoding) >= 0),
        ).with_columns(pl.col(tx_fields.feature).cast(pl.Int64))

        # same columns as the in-memory path, streamed to the output file
        cells = pl.from_pandas(dm.ad.obs[[bd_fields.id, bd_fields.cell_encoding]]).select(
            pl.col(bd_fields.cell_encoding).cast(pl.Int64),
            pl.col(bd_fields.id).alias("segger_cell_id"),
        )
        genes = pl.DataFrame({
            tx_fields.feature: np.arange(dm.ad.n_vars, dtype=np.int64),
            "_name": dm.ad.var.index.to_numpy().astype(str),
        })
        logger.info(f"Writing results to {self.output_directory}...")
        (
            parts
            .join(cells.lazy(), on=bd_fields.cell_encoding, how="left")
            .join(thresholds.lazy(), on=tx_fields.feature, how="left")
            .join(genes.lazy(), on=tx_fields.feature, how="left")
            .with_columns(
                (
                    pl.col("segger_cell_id").is_not_null()
                    & pl.col("converged")
                    & (pl.col("segger_similarity") >= pl.col("similarity_threshold"))
                ).alias("filtered")
            )
            .select(
                tx_fields.row_index, "segger_similarity", "segger_cell_id",
                "similarity_threshold", "converged", tx_fields.x, tx_fields.y,
                pl.col("_name").alias(tx_fields.feature), "filtered",
            )
            .sink_parquet(self.output_directory / 'segger_segmentation.parquet')
        )

    
    # Debugging callbacks
    def on_predict_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: HeteroData,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        # BasePredictionWriter calls write_on_batch_end from here (low-memory)
        super().on_predict_batch_end(trainer, pl_module, outputs, batch, batch_idx, dataloader_idx)
        mask = batch['tx']['predict_mask']
        self.n_tx_predicted += mask.sum().item()
        if not self.debug:
            return
        log_every = 50
        if batch_idx % log_every == 0:
            logger.info(
                f"Finished prediction batch '{batch_idx}'. # TX so far {self.n_tx_predicted / 1e6:.1f}M"
            )
    
    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if not self.debug:
            return
        logger.debug(f"Saving adata to {self.path_debug / 'adata_debug.h5ad'}")
        trainer.datamodule.ad.write_h5ad(self.path_debug / "adata_debug.h5ad")

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if not self.debug:
            return
        if self.debug:
            logger.debug(f"Saving trainer state to {self.path_debug / 'trainer_state_final.ckpt'}")
            trainer.save_checkpoint(self.path_debug / "trainer_state_final.ckpt")

