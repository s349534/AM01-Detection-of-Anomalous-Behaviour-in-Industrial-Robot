"""Search spaces for hyperparameter validation (project_plan.md §4.8).

Each ``get_search_space_*`` function returns a dict in the format expected by
``sklearn.model_selection.ParameterSampler``.  Keys use dot-notation matching
the nested structure of ``config/params.yaml``.
"""
from __future__ import annotations

from typing import Any


def get_search_space_ae() -> dict[str, Any]:
    """AE hyperparameter search space (§4.8.2).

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
    - Encoder architecture is now FIXED to 3 layers with channels (64, 32, 16).
      The ``encoder_channels`` hyperparameter has been removed from the search space.
    - Decoder is auto-derived from encoder channels (reversed), not configured separately.
    - Window size must be a multiple of 4 (due to 2 pooling stages = factor 4 reduction).
      All values in the search space (32, 64, 128) satisfy this constraint.
    - Total grid: 3 × 3 = 9 combinations. All can be sampled exhaustively.
    - W range: powers of 2 from 32 to 128, default 128. Covers short windows (local patterns)
      to long windows (slow trends). Default 128 aligned with params.yaml.
    """
    return {
        "data.window_size": [32, 64, 128],  # all multiples of 4
        "model.latent_dim": [8, 16, 32],
        # encoder_channels REMOVED - fixed architecture (64, 32, 16)
    }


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
    - ``"window"``:   also searches the AAE's own window size
      (``aae.data.window_size`` in {32, 64}): 4 x 2 = 8 configs (24 runs).
      The adversarial term changes what the model learns, so the window that is
      best for the AE is not necessarily best for the AAE. The AE keeps its own
      validated ``data.window_size``; latent_dim stays inherited from the AE.
    """
    space: dict[str, Any] = {
        "training.reconstruction_weight": [1.0],
        "training.adversarial_weight": [0.001, 0.003, 0.01, 0.03],
    }
    if grid == "extended":
        space["aae.training.discriminator_lr_factor"] = [0.1, 0.5]
    elif grid == "window":
        space["aae.data.window_size"] = [32, 64]
    elif grid != "base":
        raise ValueError(f"Unknown AAE grid '{grid}' (expected 'base', 'extended' or 'window')")
    return space
