"""Evaluation variants of FROZEN.

Each differs from FROZEN (scripts/frozen.py, unchanged) in exactly one stated way. Episode lists
use the bare names (scripts/batch_common.resolve looks in frozen.py, then here). The reserved keys
"_variant" and "_nosub" are read by scripts/episode.run_one.
"""
from scripts.frozen import CONFIGS as _F, HSG, M  # noqa: F401  (M and HSG: the same as FROZEN)

_BASE = _F["FROZEN"]


def _v(**variant):
    return dict(_BASE, _variant=variant)


CONFIGS = {
    # ablations
    "FROZEN-beta0": _v(beta=0.0),
    "FROZEN-noshare": _v(R_share=0.0),
    "FROZEN-noown": _v(own_free=False),
    "FROZEN-nocommit": _v(use_commit=False),
    "FROZEN-nosub": dict(_BASE, _nosub=True),
    # F5: degraded sensing
    "FROZEN-F5-Tu2": _v(scan_period=2),
    "FROZEN-F5-Tu4": _v(scan_period=4),
    "FROZEN-F5-e0.005": _v(noise_e=0.005),
    "FROZEN-F5-e0.01": _v(noise_e=0.01),
    "FROZEN-F5-e0.02": _v(noise_e=0.02),
    "FROZEN-F5-Tu4-e0.01": _v(scan_period=4, noise_e=0.01),
    # beta = 0 under noise
    "FROZEN-beta0-F5-e0.02": _v(beta=0.0, noise_e=0.02),
    "FROZEN-beta0-F5-Tu4-e0.01": _v(beta=0.0, scan_period=4, noise_e=0.01),
}
ABLATIONS = ["FROZEN-beta0", "FROZEN-noshare", "FROZEN-noown", "FROZEN-nocommit", "FROZEN-nosub"]
F5 = ["FROZEN-F5-Tu2", "FROZEN-F5-Tu4", "FROZEN-F5-e0.005", "FROZEN-F5-e0.01", "FROZEN-F5-e0.02",
      "FROZEN-F5-Tu4-e0.01"]
BETA0_NOISE = ["FROZEN-beta0-F5-e0.02", "FROZEN-beta0-F5-Tu4-e0.01"]
