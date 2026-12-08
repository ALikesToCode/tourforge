"""Draw a tour. Needs the optional ``plot`` extra (matplotlib)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from tourforge.instance import Instance, InstanceError, validate_tour


def plot_tour(
    instance: Instance, tour: ArrayLike, path: str | Path, *, title: str | None = None
) -> None:
    """Save a PNG or SVG of ``tour`` drawn over the instance's display coordinates."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError("plotting needs matplotlib: pip install 'tourforge[plot]'") from exc
    if instance.display is None:
        raise InstanceError(f"{instance.name} has no coordinates to draw")
    t = validate_tour(tour, instance.n)
    pts = instance.display[np.append(t, t[0])]
    fig, ax = plt.subplots(figsize=(7, 7), dpi=150)
    ax.plot(pts[:, 0], pts[:, 1], "-", color="#1f4e79", linewidth=0.9)
    ax.scatter(instance.display[:, 0], instance.display[:, 1], s=6, color="#c0392b", zorder=3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title or f"{instance.name}: length {instance.tour_length(t):,.0f}")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
