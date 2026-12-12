"""Search spaces for hyperparameter validation (project_plan.md §4.8).

Each ``get_search_space_*`` function returns a dict in the format expected by
``sklearn.model_selection.ParameterSampler``.  Keys use dot-notation matching
the nested structure of ``config/params.yaml``.
"""
from __future__ import annotations

from typing import Any


# Encoder channel presets for the shared-capacity grid. The decoder mirrors the
# encoder and the AAE inherits the channels chosen by the AE validation, so
# AE and AAE always share the same architecture.
ENCODER_CHANNEL_PRESETS: dict[str, list[int]] = {
    "small": [32, 16, 8],
    "medium": [64, 32, 16],   # previous fixed architecture
    "large": [128, 64, 32],
}


def format_channels(channels: Any) -> str:
    """Compact, CSV-friendly encoding of an encoder channel list: ``64-32-16``."""
    if isinstance(channels, str):
        return channels
    return "-".join(str(int(c)) for c in channels)


def parse_channels(value: Any) -> tuple[int, ...]:
    """Inverse of :func:`format_channels` (also accepts ``[64, 32, 16]``)."""
    if isinstance(value, (list, tuple)):
        return tuple(int(c) for c in value)
    text = str(value).strip().strip("[]()")
    sep = "-" if "-" in text else ","
    return tuple(int(c) for c in text.split(sep) if c.strip())


def get_search_space_ae(grid: str = "base") -> dict[str, Any]:
    """AE hyperparameter search space (§4.8.2).

    Grids
    -----
    - ``"base"``: W {32, 64, 128} x latent {8, 16, 32} = 9 configs, encoder
      channels fixed to (64, 32, 16).
    - ``"capacity"``: shared-capacity grid. W {32, 64} x latent {8, 16, 32} x
      encoder channels {small, medium, large} = 18 configs. W=128 is dropped
      (always the worst in validation). The AAE inherits the chosen
      architecture, so the network/bottleneck size is tuned for both models.

    Returns
    -------
    dict
        Dict with dot-notation keys compatible with ``ParameterSampler``
        and the config structure in ``params.yaml``::

    {
                "data.window_size": [32, 64, 128],
                "model.latent_dim": [8, 16, 32],
            }

    Notes
    -----
    - Encoder is always 3 layers. With the ``base`` grid the channels are fixed
      to (64, 32, 16); the ``capacity`` grid searches them.
    - Decoder is auto-derived from encoder channels (reversed), not configured separately.
    - Window size must be a multiple of 4 (due to 2 pooling stages = factor 4 reduction).
      All values in the search space (32, 64, 128) satisfy this constraint.
    - Total grid: 3 × 3 = 9 combinations. All can be sampled exhaustively.
    - W range: powers of 2 from 32 to 128, default 128. Covers short windows (local patterns)
      to long windows (slow trends). Default 128 aligned with params.yaml.
    """
    if grid == "base":
        return {
            "data.window_size": [32, 64, 128],  # all multiples of 4
            "model.latent_dim": [8, 16, 32],
            # encoder channels fixed to the config value (64, 32, 16)
        }
    if grid == "capacity":
        return {
            "data.window_size": [32, 64],
            "model.latent_dim": [8, 16, 32],
            "model.encoder.conv_channels": [
                list(c) for c in ENCODER_CHANNEL_PRESETS.values()
            ],
        }
    raise ValueError(f"Unknown AE grid '{grid}' (expected 'base' or 'capacity')")


def merge_search_sample(
    base_config: dict[str, Any],
    sample: dict[str, Any],
) -> dict[str, Any]:
    """Deep-merge a ParameterSampler sample into a base config dict.

    Handles dot-notation keys (e.g. ``model.window_size``) by traversing
    and creating nested dicts as needed.

    Parameters
    ----------
    base_config : dict
        The original config (from ``load_config``).  Deep-copied, not mutated.
    sample : dict
        A single sample from ``ParameterSampler`` (dot-notation keys).

    Returns
    -------
    dict
        A new config dict with the sampled HP overlaid onto the base.
    """
    import copy

    config = copy.deepcopy(base_config)

    for dot_key, value in sample.items():
        parts = dot_key.split(".")
        target: dict[str, Any] = config
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                target[part] = {}
            target = target[part]
        target[parts[-1]] = value

    return config


def get_search_space_aae(grid: str = "base") -> dict[str, Any]:
    """Search space for adversarial autoencoder validation (§4.8.3 + §4.1).

    AE-derived HPs (``W``, ``latent_dim``, encoder architecture) are **fixed**
    to ``HP_AE_best`` and not re-validated: the AAE differs from the AE only by
    the adversarial term (discriminator mode set in ``aae.discriminator.mode``).

    Only the adversarial weight is searched. ``reconstruction_weight`` is fixed
    to 1.0: with Adam, rescaling the whole loss is (almost) invariant, so only
    the ratio ``adversarial_weight / reconstruction_weight`` matters and
    searching both would be redundant.

    Grids
    -----
    - ``"base"``:     1 x 4 = 4 configs (x 3 validation seeds = 12 runs).
    - ``"extended"``: also searches the discriminator speed
      (``aae.training.discriminator_lr_factor`` in {0.1, 0.5}, i.e.
      lr_D = factor * lr_G): 4 x 2 = 8 configs (24 runs). Still fewer configs
      than the AE grid (9), so the AAE does not get more tuning than the AE.
    - ``"tuned"``: AAE-only hyperparameters around the values that worked.
      adv_w {0.0003, 0.001, 0.003} (0.01 and above always degraded) x
      discriminator lr factor {0.1, 0.5} x reconstruction-only warm-up
      {0, 20} epochs = 12 configs (36 runs), fewer than the 18 of the AE
      ``capacity`` grid. The score stays the pure reconstruction error.
    """
    if grid == "tuned":
        return {
            "training.reconstruction_weight": [1.0],
            "training.adversarial_weight": [0.0003, 0.001, 0.003],
            "aae.training.discriminator_lr_factor": [0.1, 0.5],
            "aae.training.warmup_epochs": [0, 20],
        }
    space: dict[str, Any] = {
        "training.reconstruction_weight": [1.0],
        "training.adversarial_weight": [0.001, 0.003, 0.01, 0.03],
    }
    if grid == "extended":
        space["aae.training.discriminator_lr_factor"] = [0.1, 0.5]
    elif grid != "base":
        raise ValueError(f"Unknown AAE grid '{grid}' (expected 'base', 'extended' or 'tuned')")
    return space
