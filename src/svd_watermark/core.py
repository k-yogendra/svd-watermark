"""Embedding and extraction of a watermark in the singular values of an image.

The watermark never touches the singular *vectors* of the cover image, which
carry its visible structure. Only the leading singular values are nudged:

    sigma_marked[i] = sigma_cover[i] + alpha * sigma_watermark[i]

Extraction reverses that using a secret key holding the cover's original
singular values and the watermark's singular vectors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Singular values below this fraction of the largest are treated as zero when
# deciding how many components of the watermark are worth embedding.
_RANK_TOL = 1e-6


@dataclass(frozen=True)
class WatermarkKey:
    """Secret needed to extract a watermark. Keep it private.

    Attributes
    ----------
    alpha:
        Embedding strength used.
    cover_sigma:
        Leading singular values of each cover channel, shape ``(C, r)``.
    wm_u, wm_vt:
        Leading singular vectors of the watermark, shapes ``(k, r)`` and ``(r, k)``.
    cover_shape:
        ``(H, W)`` of the cover image. Suspect images are resized back to this.
    """

    alpha: float
    cover_sigma: np.ndarray
    wm_u: np.ndarray
    wm_vt: np.ndarray
    cover_shape: tuple[int, int]

    @property
    def rank(self) -> int:
        return self.cover_sigma.shape[1]

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            alpha=self.alpha,
            cover_sigma=self.cover_sigma,
            wm_u=self.wm_u,
            wm_vt=self.wm_vt,
            cover_shape=np.asarray(self.cover_shape),
        )

    @classmethod
    def load(cls, path: str | Path) -> WatermarkKey:
        with np.load(path) as data:
            return cls(
                alpha=float(data["alpha"]),
                cover_sigma=data["cover_sigma"],
                wm_u=data["wm_u"],
                wm_vt=data["wm_vt"],
                cover_shape=tuple(int(v) for v in data["cover_shape"]),
            )


def _as_channels(image: np.ndarray) -> np.ndarray:
    """Return a float64 ``(H, W, C)`` view of a greyscale or colour image."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim == 2:
        return image[..., None]
    if image.ndim == 3:
        return image
    raise ValueError(f"expected a 2-D or 3-D image, got shape {image.shape}")


def fit_watermark(watermark: np.ndarray, k: int) -> np.ndarray:
    """Resize a single-channel watermark to ``(k, k)``."""
    watermark = np.asarray(watermark, dtype=np.float64)
    if watermark.ndim == 3:
        watermark = watermark.mean(axis=2)
    if watermark.shape == (k, k):
        return watermark
    shrinking = max(watermark.shape) > k
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_NEAREST
    return cv2.resize(watermark, (k, k), interpolation=interpolation)


def embed(
    cover: np.ndarray,
    watermark: np.ndarray,
    alpha: float = 0.02,
    rank: int | None = None,
) -> tuple[np.ndarray, WatermarkKey]:
    """Embed ``watermark`` into ``cover``.

    Parameters
    ----------
    cover:
        Greyscale ``(H, W)`` or colour ``(H, W, C)`` image with values in [0, 1].
    watermark:
        Single-channel image in [0, 1]. Resized to ``(k, k)``, ``k = min(H, W)``.
    alpha:
        Embedding strength. Larger survives more damage but is more visible.
    rank:
        Number of watermark singular components to embed. Defaults to the
        numerical rank of the watermark.

    Returns
    -------
    marked:
        Watermarked image, same shape as ``cover``, float64 in [0, 1].
    key:
        The :class:`WatermarkKey` required by :func:`extract`.
    """
    if alpha <= 0:
        raise ValueError("alpha must be positive")

    channels = _as_channels(cover)
    height, width, n_channels = channels.shape
    k = min(height, width)

    wm = fit_watermark(watermark, k)
    wm_u, wm_sigma, wm_vt = np.linalg.svd(wm, full_matrices=False)
    numerical_rank = int(np.sum(wm_sigma > _RANK_TOL * wm_sigma[0]))
    r = numerical_rank if rank is None else max(1, min(rank, k))

    marked = np.empty_like(channels)
    cover_sigma = np.empty((n_channels, r))
    for c in range(n_channels):
        u, sigma, vt = np.linalg.svd(channels[..., c], full_matrices=False)
        cover_sigma[c] = sigma[:r]
        # Both spectra are sorted in descending order, so their sum is too and
        # the marked image's own SVD returns the values in the same slots.
        sigma[:r] += alpha * wm_sigma[:r]
        marked[..., c] = (u * sigma) @ vt

    marked = np.clip(marked, 0.0, 1.0).reshape(np.shape(cover))
    key = WatermarkKey(
        alpha=float(alpha),
        cover_sigma=cover_sigma,
        wm_u=wm_u[:, :r].astype(np.float32),
        wm_vt=wm_vt[:r].astype(np.float32),
        cover_shape=(height, width),
    )
    return marked, key


def extract(image: np.ndarray, key: WatermarkKey) -> np.ndarray:
    """Recover the watermark estimate from a (possibly damaged) image.

    The image may have been re-encoded, noised or rescaled; it is resized back
    to the cover's dimensions if needed. Returns a ``(k, k)`` float64 image in
    [0, 1].
    """
    channels = _as_channels(image)
    height, width = key.cover_shape
    if channels.shape[:2] != (height, width):
        resized = cv2.resize(channels, (width, height), interpolation=cv2.INTER_LINEAR)
        channels = _as_channels(resized)
    if channels.shape[2] != key.cover_sigma.shape[0]:
        raise ValueError(
            f"image has {channels.shape[2]} channel(s), key expects {key.cover_sigma.shape[0]}"
        )

    r = key.rank
    estimates = [
        (np.linalg.svd(channels[..., c], compute_uv=False)[:r] - key.cover_sigma[c]) / key.alpha
        for c in range(channels.shape[2])
    ]
    # Each channel carries an independent copy of the watermark spectrum.
    wm_sigma = np.mean(estimates, axis=0)

    watermark = (key.wm_u.astype(np.float64) * wm_sigma) @ key.wm_vt.astype(np.float64)
    return np.clip(watermark, 0.0, 1.0)
