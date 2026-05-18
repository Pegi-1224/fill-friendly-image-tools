"""image_processing — exposes the public pipeline entry point."""
from .pipeline import run_pipeline, PipelineResult

__all__ = ["run_pipeline", "PipelineResult"]
