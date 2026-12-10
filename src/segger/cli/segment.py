import os
import logging
from ..utils import setup_logging

from cyclopts import App, Parameter, Group, validators
from typing import Annotated, Any, Literal, get_args
from pathlib import Path

from .registry import ParameterRegistry
from .export import _Element


# Register defaults and descriptions from files directly
# This is to avoid needing to import all requirements before calling CLI
registry = ParameterRegistry(framework='cyclopts')
base_dir = Path(__file__).parent.parent
to_register = [
    ("data/data_module.py", "ISTDataModule"),
    ("data/writer.py", "ISTSegmentationWriter"),
    ("models/lightning_model.py", "LitISTEncoder"),
]
for file_path, class_name in to_register:
    registry.register_from_file(base_dir / file_path, class_name)

# Export elements that can run after segmentation (spatialdata needs an existing store)
ExportElements = Literal[tuple(e for e in get_args(_Element) if e != "spatialdata")]

# Parameter groups
group_io = Group(
    name="I/O",
    help="Related to file inputs/outputs.",
    sort_key=0,
)
group_nodes = Group(
    name="Node Representation",
    help="Related to transcript and cell node representations.",
    sort_key=2,
)
group_transcripts_graph = Group(
    name="Transcript-Transcript Graph",
    help="Related to transcript-transcript graph parameters.",
    sort_key=3,
)
group_prediction = Group(
    name="Segmentation (Prediction) Graph",
    help="Related to segmentation prediction graph parameters.",
    sort_key=4,
)
group_tiling = Group(
    name="Tiling",
    help="Related to tiling parameters.",
    sort_key=5,
)
group_model = Group(
    name="Model",
    help="Related to model architecture and training parameters.",
    sort_key=6,
)
group_loss = Group(
    name="Loss",
    help="Related to loss function parameters.",
    sort_key=7,
)

app_segment = App(name="segment", help="Run cell segmentation on spatial transcriptomics data.")


def _validate_output_directory(type_, value: Path):
    """Allow a missing output directory as long as its parent exists."""
    value = Path(value)
    if value.exists() and not value.is_dir():
        raise ValueError(f"Output path exists but is not a directory: {value}")
    if not value.parent.is_dir():
        raise ValueError(f"Parent of output directory does not exist: {value.parent}")


@app_segment.command(name="segment")
def segment(
    # I/O
    input_directory: Annotated[Path | None, registry.get_parameter(
        "input_directory",
        alias="-i",
        group=group_io,
        validator=validators.Path(exists=True, dir_okay=True),
        required=False,
    )] = None,

    output_directory: Annotated[Path, registry.get_parameter(
        "output_directory",
        alias="-o",
        group=group_io,
        validator=_validate_output_directory,
    )] = registry.get_default("output_directory"),

    transcripts_cell_id: Annotated[str | None, Parameter(
        help="Column in the transcripts file with cell assignments (e.g. a "
             "custom segmentation column). Defaults to the platform default.",
        group=group_io,
        required=False,
    )] = None,

    transcripts: Annotated[str | None, Parameter(
        help="Path to a custom transcripts file (relative paths resolve against "
             "the input directory). Requires --boundaries and --platform.",
        group=group_io,
        required=False,
    )] = None,

    boundaries: Annotated[str | None, Parameter(
        help="Path to a custom boundaries file, used as the cell boundaries of the "
             "prediction graph (sets `--prediction-mode cell`). It needs one polygon "
             "per training cell ID.",
        group=group_io,
        required=False,
    )] = None,

    platform: Annotated[str | None, registry.get_parameter(
        "platform",
        group=group_io,
    )] = registry.get_default("platform"),

    # Cell Representation
    node_representation_dim: Annotated[int, Parameter(
        help="Number of dimensions used to represent each node type.",
        validator=validators.Number(gt=0),
        group=group_nodes,
        required=False,
    )] = registry.get_default("cells_embedding_size"),

    cells_representation: Annotated[Literal['pca', 'morphology'], registry.get_parameter(
        "cells_representation_mode",
        group=group_nodes,
    )] = registry.get_default("cells_representation_mode"),

    cells_min_counts: Annotated[int, registry.get_parameter(
        "cells_min_counts",
        validator=validators.Number(gte=0),
        group=group_nodes,
    )] = registry.get_default("cells_min_counts"),

    cells_clusters_n_neighbors: Annotated[int, registry.get_parameter(
        "cells_clusters_n_neighbors",
        validator=validators.Number(gt=0),
        group=group_nodes,
    )] = registry.get_default("cells_clusters_n_neighbors"),

    cells_clusters_resolution: Annotated[float, registry.get_parameter(
        "cells_clusters_resolution",
        validator=validators.Number(gt=0, lte=5),
        group=group_nodes,
    )] = registry.get_default("cells_clusters_resolution"),


    # Gene Representation
    genes_clusters_n_neighbors: Annotated[int, registry.get_parameter(
        "genes_clusters_n_neighbors",
        validator=validators.Number(gt=0),
        group=group_nodes,
    )] = registry.get_default("genes_clusters_n_neighbors"),

    genes_clusters_resolution: Annotated[float, registry.get_parameter(
        "genes_clusters_resolution",
        validator=validators.Number(gt=0, lte=5),
        group=group_nodes,
    )] = registry.get_default("genes_clusters_resolution"),

    gene_corr_reference_path: Annotated[Path | None, Parameter(
        help=(
            "Path to a reference AnnData .h5ad file used to compute a shared "
            "gene-gene correlation matrix."
        ),
        group=group_nodes,
    )] = None,


    gene_missing_strategy: Annotated[Literal["error", "remove", "fill"], registry.get_parameter(
        "gene_missing_strategy",
        group=group_nodes,
    )] = registry.get_default("gene_missing_strategy"),


    # Transcript-Transcript Graph
    transcripts_max_k: Annotated[int, registry.get_parameter(
        "transcripts_graph_max_k",  
        validator=validators.Number(gt=0),
        group=group_transcripts_graph,
    )] = registry.get_default("transcripts_graph_max_k"),

    transcripts_max_dist: Annotated[float, registry.get_parameter(
        "transcripts_graph_max_dist",
        validator=validators.Number(gt=0),
        group=group_transcripts_graph,
    )] = registry.get_default("transcripts_graph_max_dist"),


    # Segmentation (Reference) Graph
    segmentation_mode: Annotated[Literal["nucleus", "cell"], Parameter(
        help="Segmentation used as the reference for training edges: "
             "'nucleus' or 'cell'.",
        group=group_prediction,
    )] = "nucleus",

    # Segmentation (Prediction) Graph
    prediction_mode: Annotated[
        Literal["nucleus", "cell", "uniform"],
        registry.get_parameter(
            "prediction_graph_mode",
            group=group_prediction,
        )
    ] = registry.get_default("prediction_graph_mode"),

    prediction_max_k: Annotated[int | None, registry.get_parameter(
        "prediction_graph_max_k",
        validator=validators.Number(gt=0),
        group=group_prediction,
    )] = registry.get_default("prediction_graph_max_k"),

    prediction_graph_buffer_ratio: Annotated[float | None, registry.get_parameter(
        "prediction_graph_buffer_ratio",
        validator=validators.Number(gt=0),
        group=group_prediction,
    )] = registry.get_default("prediction_graph_buffer_ratio"),

    # Tiling
    tiling_margin_training: Annotated[float, registry.get_parameter(
        "tiling_margin_training",
        validator=validators.Number(gte=0),
        group=group_tiling,
    )] = registry.get_default("tiling_margin_training"),

    tiling_margin_prediction: Annotated[float, registry.get_parameter(
        "tiling_margin_prediction",
        validator=validators.Number(gte=0),
        group=group_tiling,
    )] = registry.get_default("tiling_margin_prediction"),

    max_nodes_per_tile: Annotated[int, registry.get_parameter(
        "tiling_nodes_per_tile",
        validator=validators.Number(gt=0),
        group=group_tiling,
    )] = registry.get_default("tiling_nodes_per_tile"),

    max_edges_per_batch: Annotated[int, registry.get_parameter(
        "edges_per_batch",
        validator=validators.Number(gt=0),
        group=group_tiling,
    )] = registry.get_default("edges_per_batch"),

    # Model
    n_epochs: Annotated[int, Parameter(
        validator=validators.Number(gt=0),
        group=group_model,
        help="Number of training epochs.",
    )] = 20,

    n_mid_layers: Annotated[int, registry.get_parameter(
        "n_mid_layers",
        validator=validators.Number(gte=0),
        group=group_model,
    )] = registry.get_default("n_mid_layers"),

    n_heads: Annotated[int, registry.get_parameter(
        "n_heads",
        validator=validators.Number(gt=0),
        group=group_model,
    )] = registry.get_default("n_heads"),

    hidden_channels: Annotated[int, registry.get_parameter(
        "hidden_channels",
        validator=validators.Number(gt=0),
        group=group_model,
    )] = registry.get_default("hidden_channels"),

    out_channels: Annotated[int, registry.get_parameter(
        "out_channels",
        validator=validators.Number(gt=0),
        group=group_model,
    )] = registry.get_default("out_channels"),

    learning_rate: Annotated[float, registry.get_parameter(
        "learning_rate",
        validator=validators.Number(gt=0),
        group=group_model,
    )] = registry.get_default("learning_rate"),

    use_positional_embeddings: Annotated[bool, registry.get_parameter(
        "use_positional_embeddings",
        group=group_model,
    )] = registry.get_default("use_positional_embeddings"),

    normalize_embeddings: Annotated[bool, registry.get_parameter(
        "normalize_embeddings",
        group=group_model,
    )] = registry.get_default("normalize_embeddings"),

    # Loss
    segmentation_loss: Annotated[
        Literal["triplet", "bce"],
        registry.get_parameter(
            "sg_loss_type",
            group=group_loss,
        )
    ] = registry.get_default("sg_loss_type"),

    transcripts_margin: Annotated[float, registry.get_parameter(
        "tx_margin",
        validator=validators.Number(gt=0),
        group=group_loss,
    )] = registry.get_default("tx_margin"),

    segmentation_margin: Annotated[float, registry.get_parameter(
        "sg_margin",
        validator=validators.Number(gt=0),
        group=group_loss,
    )] = registry.get_default("sg_margin"),

    transcripts_loss_weight_start: Annotated[float, registry.get_parameter(
        "tx_weight_start",
        validator=validators.Number(gte=0),
        group=group_loss,
    )] = registry.get_default("tx_weight_start"),

    transcripts_loss_weight_end: Annotated[float, registry.get_parameter(
        "tx_weight_end",
        validator=validators.Number(gte=0),
        group=group_loss,
    )] = registry.get_default("tx_weight_end"),

    cells_loss_weight_start: Annotated[float, registry.get_parameter(
        "bd_weight_start",
        validator=validators.Number(gte=0),
        group=group_loss,
    )] = registry.get_default("bd_weight_start"),

    cells_loss_weight_end: Annotated[float, registry.get_parameter(
        "bd_weight_end",
        validator=validators.Number(gte=0),
        group=group_loss,
    )] = registry.get_default("bd_weight_end"),

    segmentation_loss_weight_start: Annotated[float, registry.get_parameter(
        "sg_weight_start",
        validator=validators.Number(gte=0),
        group=group_loss,
    )] = registry.get_default("sg_weight_start"),

    segmentation_loss_weight_end: Annotated[float, registry.get_parameter(
        "sg_weight_end",
        validator=validators.Number(gte=0),
        group=group_loss,
    )] = registry.get_default("sg_weight_end"),

    low_memory: Annotated[bool, Parameter(
        help="Stream transcripts instead of loading them: the tile store and predictions "
             "go to the scratch directory on disk. For datasets too large for memory; "
             "output rows are then in tile order rather than sorted by row index.",
        group=group_io,
    )] = False,

    scratch_directory: Annotated[Path | None, Parameter(
        help="Directory for --low-memory intermediates (tile store, predictions); "
             "defaults to `scratch` in the output directory.",
        group=group_io,
    )] = None,

    # Reference
    debug: Annotated[bool, Parameter(
        help="Whether to save additional debug information (trainer, predictions).",
    )] = False,

    export: Annotated[list[ExportElements] | None, Parameter(
        help="Run `segger export` for these elements once segmentation is done, "
             "writing to the `export` folder of the output directory (xeniumranger needs -i). "
             "Use `--empty-export` to skip.",
        group=group_io,
        consume_multiple=True,
        required=False,
    )] = ["anndata"],
):
    """Run cell segmentation on spatial transcriptomics data."""

    # Setup logger and debug directory
    setup_logging(level=os.environ.get("LOG_LEVEL", "WARNING"), debug=debug)
    logger = logging.getLogger(__name__)

    if export and "xeniumranger" in export and input_directory is None:
        raise ValueError("`--export xeniumranger` needs `-i/--input-directory` (the Xenium bundle).")

    # Validator guarantees the parent exists; only create the last level
    Path(output_directory).mkdir(exist_ok=True)

    debug_dir = None
    if debug:
        import json
        debug_dir = Path(output_directory) / "debug"
        debug_dir.mkdir(exist_ok=True, parents=True)
        params = {k: (str(v) if not isinstance(v, (str, int, float, bool, type(None))) else v)
                  for k, v in locals().items()
                  if k not in {"logger", "debug_dir", "json"}
                  and not (k in {"transcripts", "boundaries"} and not isinstance(v, (str, Path)))}
        with open(debug_dir / "params.json", "w") as f:
            json.dump(params, f, indent=2, default=str)
        logger.info(f"Saved run params to {debug_dir / 'params.json'}")

    if low_memory and scratch_directory is None:
        scratch_directory = Path(output_directory) / "scratch"

    # Remove SLURM environment autodetect
    from lightning.pytorch.plugins.environments import SLURMEnvironment
    SLURMEnvironment.detect = lambda: False

    # Setup Lightning Data Module
    logger.debug(f"Setting up ISTDataModule | Input Directory: '{input_directory}'")
    from ..data import ISTDataModule
    datamodule = ISTDataModule(
        input_directory=input_directory,
        platform=platform,
        transcript_field_overrides={'cell_id': transcripts_cell_id} if transcripts_cell_id else None,
        cells_representation_mode=cells_representation,
        cells_embedding_size=node_representation_dim,
        cells_min_counts=cells_min_counts,
        cells_clusters_n_neighbors=cells_clusters_n_neighbors,
        cells_clusters_resolution=cells_clusters_resolution,
        genes_clusters_n_neighbors=genes_clusters_n_neighbors,
        genes_clusters_resolution=genes_clusters_resolution,
        transcripts_graph_max_k=transcripts_max_k,
        transcripts_graph_max_dist=transcripts_max_dist,
        segmentation_graph_mode=segmentation_mode,
        prediction_graph_mode=prediction_mode,
        prediction_graph_max_k=prediction_max_k,
        prediction_graph_buffer_ratio=prediction_graph_buffer_ratio,
        tiling_margin_training=tiling_margin_training,
        tiling_margin_prediction=tiling_margin_prediction,
        tiling_nodes_per_tile=max_nodes_per_tile,
        edges_per_batch=max_edges_per_batch,
        gene_corr_reference_path=gene_corr_reference_path,
        gene_missing_strategy=gene_missing_strategy,
        debug_dir=debug_dir,
        transcripts=transcripts,
        boundaries=boundaries,
        low_memory=low_memory,
        scratch_directory=scratch_directory,
    )
    
    # Setup Lightning Model
    logger.debug("Setting up LitISTEncoder model")
    from ..models import LitISTEncoder
    n_genes = datamodule.ad.shape[1]
    model = LitISTEncoder(
        n_genes=n_genes,
        n_mid_layers=n_mid_layers,
        n_heads=n_heads,
        in_channels=node_representation_dim,
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        learning_rate=learning_rate,
        sg_loss_type=segmentation_loss,
        tx_margin=transcripts_margin,
        sg_margin=segmentation_margin,
        tx_weight_start=transcripts_loss_weight_start,
        tx_weight_end=transcripts_loss_weight_end,
        bd_weight_start=cells_loss_weight_start,
        bd_weight_end=cells_loss_weight_end,
        sg_weight_start=segmentation_loss_weight_start,
        sg_weight_end=segmentation_loss_weight_end,
        normalize_embeddings=normalize_embeddings,
        use_positional_embeddings=use_positional_embeddings,
    )

    # Setup Lightning Trainer
    logger.debug("Setting up Lightning Trainer and CSVLogger")

    from lightning.pytorch.loggers import CSVLogger
    from lightning.pytorch import Trainer
    from lightning.pytorch.callbacks import ModelCheckpoint
    from ..data import ISTSegmentationWriter
    
    csvlogger = CSVLogger(output_directory)
    writer = ISTSegmentationWriter(
        output_directory,
        debug=debug,
        low_memory=low_memory,
        scratch_directory=scratch_directory,
    )
    callbacks = [writer]

    if debug:
        checkpoint_callback = ModelCheckpoint(
            dirpath=Path(output_directory) / "checkpoints",
            filename="epoch={epoch:02d}",
            save_top_k=-1,
            every_n_epochs=1,
        )
        callbacks.append(checkpoint_callback)


    trainer = Trainer(
        logger=csvlogger,
        max_epochs=n_epochs,
        reload_dataloaders_every_n_epochs=1,
        callbacks=callbacks,
        devices=1,
    )

    # Training
    logger.info("Start training")
    trainer.fit(model=model, datamodule=datamodule)

    # Prediction
    logger.info("Start prediction")
    trainer.progress_bar_callback.disable()  # predict sampler shows its own tqdm bar
    # low-memory: the writer has the predictions on disk; keep none here
    predictions = trainer.predict(
        model=model, datamodule=datamodule, return_predictions=not low_memory,
    )

    # Export, then point to the remaining formats
    out = Path(os.path.abspath(output_directory))
    seg = out / "segger_segmentation.parquet"
    exp = out / "export"
    export = export or []
    if export:
        from .export import export as _export
        _export(*export, segmentation_path=seg, output_directory=exp, source_path=input_directory)

    # print verbose outputs
    files = {
        "anndata": [("AnnData", "adata.h5ad")],
        "transcripts-filtered": [("Filtered transcripts", "transcripts.parquet")],
        "boundaries": [("Cell boundaries", "cell_boundaries.parquet")],
        "xeniumranger": [
            ("Xenium Ranger transcripts", "xenium_transcript_assignment.csv"),
            ("Xenium Ranger boundaries", "xenium_cell_boundaries.geojson"),
        ],
    }
    rows = [("Segmentation", seg)] + [(name, exp / f) for e in export for name, f in files[e]]
    width = max(len(name) for name, _ in rows) + 1
    outputs = "".join(f"   {name + ':':<{width}} {path}\n" for name, path in rows)
    todo = [e for e in ("anndata", "transcripts-filtered", "boundaries") if e not in export]
    rest = ""
    if todo:
        sopa = " (anndata + boundaries also work for Sopa)" if "anndata" in todo and "boundaries" in todo else ""
        rest += (
            f"   • {', '.join(todo)}{sopa}\n\n"
            f"       segger export {' '.join(todo)} \\\n"
            f"           -s {seg} \\\n"
            f"           -o {exp}\n\n"
        )
    rest += (
        f"   • spatialdata\n\n"
        f"       segger export spatialdata \\\n"
        f"           -s {seg} \\\n"
        f"           --sdata <path/to/sdata.zarr>\n\n"
    )
    if "xeniumranger" not in export and input_directory is not None and (Path(input_directory) / "experiment.xenium").exists():
        rest += (
            f"   • xeniumranger (Xenium data)\n\n"
            f"       segger export xeniumranger \\\n"
            f"           -s {seg} \\\n"
            f"           -i {os.path.abspath(input_directory)} \\\n"
            f"           -o {exp}\n\n"
        )
    rule = "─" * 72
    print(
        f"\n\n{rule}\n"
        f" Segmentation complete\n"
        f"{rule}\n\n"
        f"{outputs}\n"
        f"{rule}\n"
        f" Export to other formats\n"
        f"{rule}\n\n"
        f" Run `segger export` for more formats:\n\n"
        f"{rest}"
        f"{rule}\n"
    )
