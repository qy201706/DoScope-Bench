"""DoScope-Bench: request-level detection of dual-vector DoS in LLM services."""

from __future__ import annotations

__version__ = "1.0.1"

_EXPORTS = {
    "DATA": ("doscope.data", "DATA"),
    "ROOT": ("doscope.data", "ROOT"),
    "SEEDS": ("doscope.data", "SEEDS"),
    "dataset": ("doscope.data", "dataset"),
    "split": ("doscope.data", "split"),
    "BehaviorState": ("doscope.history", "BehaviorState"),
    "replay": ("doscope.history", "replay"),
    "Preprocessor": ("doscope.preprocess", "Preprocessor"),
    "chunks": ("doscope.preprocess", "chunks"),
    "tokens": ("doscope.preprocess", "tokens"),
    "fitting_weights": ("doscope.preprocess", "fitting_weights"),
    "calibrate": ("doscope.metrics", "calibrate"),
    "apply_calibration": ("doscope.metrics", "apply_calibration"),
    "measures": ("doscope.metrics", "measures"),
    "cascade": ("doscope.metrics", "cascade"),
    "DoScope": ("doscope.model", "DoScope"),
    "frozen": ("doscope.model", "frozen"),
    "Native": ("doscope.native", "Native"),
}

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name: str):
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        module = __import__(module_name, fromlist=[attr])
        return getattr(module, attr)
    raise AttributeError(f"module 'doscope' has no attribute {name!r}")
