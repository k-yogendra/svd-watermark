"""Figures for benchmark results. Requires the ``plots`` extra (matplotlib)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .attacks import Attack
from .benchmark import Result, decode_rate
from .core import embed, extract
from .qr import decode_qr, make_qr


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover
        raise SystemExit("plotting needs matplotlib: pip install 'svd-watermark[plots]'") from error
    return plt


def decode_heatmap(results: list[Result], path: str | Path) -> None:
    """Attack x alpha grid coloured by the fraction of images that still decode."""
    plt = _pyplot()
    rates = decode_rate(results)
    attacks = list(dict.fromkeys(r.attack for r in results))
    alphas = sorted({r.alpha for r in results})
    grid = np.array([[rates[(attack, alpha)] for alpha in alphas] for attack in attacks])
    n_images = len({r.image for r in results})

    fig, ax = plt.subplots(figsize=(1.6 + 0.75 * len(alphas), 0.6 + 0.36 * len(attacks)))
    mesh = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas])
    ax.set_yticks(range(len(attacks)), attacks)
    ax.set_xlabel("embedding strength (alpha)")
    ax.set_title(f"Images whose QR payload still decodes (out of {n_images})")
    for row in range(len(attacks)):
        for col in range(len(alphas)):
            count = round(grid[row, col] * n_images)
            ax.text(col, row, str(count), ha="center", va="center", fontsize=9)
    fig.colorbar(mesh, ax=ax, fraction=0.035, pad=0.02, label="decode rate")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tradeoff(results: list[Result], path: str | Path) -> None:
    """Imperceptibility against robustness as alpha grows."""
    plt = _pyplot()
    alphas = sorted({r.alpha for r in results})
    images = list(dict.fromkeys(r.image for r in results))
    n_attacks = len({r.attack for r in results})

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for image in images:
        rows = [r for r in results if r.image == image]
        quality = [next(r.psnr_marked for r in rows if r.alpha == a) for a in alphas]
        survived = [sum(r.decoded for r in rows if r.alpha == a) for a in alphas]
        left.plot(alphas, quality, marker="o", label=image)
        right.plot(alphas, survived, marker="o", label=image)
    left.set(xlabel="alpha", ylabel="PSNR of watermarked image (dB)", xscale="log")
    left.set_title("Imperceptibility")
    right.set(xlabel="alpha", ylabel=f"attacks survived (of {n_attacks})", xscale="log")
    right.set_title("Robustness")
    for ax in (left, right):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gallery(
    cover: np.ndarray,
    payload: str,
    alpha: float,
    attacks: Mapping[str, Attack],
    path: str | Path,
    seed: int = 0,
) -> None:
    """Attacked images on top, the watermark recovered from each below."""
    plt = _pyplot()
    marked, key = embed(cover, make_qr(payload), alpha=alpha)
    rng = np.random.default_rng(seed)

    fig, axes = plt.subplots(2, len(attacks), figsize=(2.6 * len(attacks), 6.0))
    for column, (name, attack) in enumerate(attacks.items()):
        attacked = attack(marked, rng)
        recovered = extract(attacked, key)
        ok = decode_qr(recovered) == payload
        axes[0, column].imshow(attacked)
        axes[0, column].set_title(name, fontsize=10)
        axes[1, column].imshow(recovered, cmap="gray", vmin=0, vmax=1)
        axes[1, column].set_title(
            "decodes" if ok else "unreadable", fontsize=10, color="tab:green" if ok else "tab:red"
        )
        for ax in axes[:, column]:
            ax.axis("off")
    fig.suptitle(f"Attacked image (top) and recovered watermark (bottom), alpha = {alpha:g}")
    fig.tight_layout(h_pad=2.0)
    fig.savefig(path, dpi=90)
    plt.close(fig)
