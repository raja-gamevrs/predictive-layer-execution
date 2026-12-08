"""Radan engine: exact, fast local & network LLM decoding and serving on CUDA."""

__version__ = "0.1.0"

from radan_engine.config import RadanConfigStore  # noqa: E402,F401
from radan_engine.engine import Engine, Generation  # noqa: E402,F401
from radan_engine.models import ModelEntry, resolve_model_path, scan_models  # noqa: E402,F401
from radan_engine.planner import detect_hardware, plan_model_run, recommend_config  # noqa: E402,F401
from radan_engine.server import RadanHTTPServer, ServingRuntime  # noqa: E402,F401
from radan_engine.vram import VRAMBudgetError, VRAMGuard, vram_stats  # noqa: E402,F401

__all__ = [
    "Engine",
    "Generation",
    "ModelEntry",
    "RadanConfigStore",
    "RadanHTTPServer",
    "ServingRuntime",
    "VRAMBudgetError",
    "VRAMGuard",
    "detect_hardware",
    "plan_model_run",
    "recommend_config",
    "resolve_model_path",
    "scan_models",
    "vram_stats",
    "__version__",
]
