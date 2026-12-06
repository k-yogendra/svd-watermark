"""Sweep embedding strength against a suite of attacks."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .attacks import DEFAULT_ATTACKS, Attack
from .core import embed, extract, fit_watermark
from .metrics import psnr
from .qr import decode_qr, make_qr

DEFAULT_ALPHAS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


@dataclass(frozen=True)
class Result:
    image: str
    attack: str
    alpha: float
    psnr_marked: float  # watermarked vs original cover, before the attack
    psnr_attacked: float  # attacked watermarked image vs original cover
    psnr_watermark: float  # recovered watermark vs embedded watermark
    decoded: bool  # recovered QR scans back to the payload


def run(
    covers: Mapping[str, np.ndarray],
    payload: str,
    alphas: Iterable[float] = DEFAULT_ALPHAS,
    attacks: Mapping[str, Attack] | None = None,
    seed: int = 0,
) -> list[Result]:
    """Embed a QR code of ``payload`` in every cover and attack it every way."""
    attacks = DEFAULT_ATTACKS if attacks is None else attacks
    qr = make_qr(payload)
    rng = np.random.default_rng(seed)

    results = []
    for name, cover in covers.items():
        for alpha in alphas:
            marked, key = embed(cover, qr, alpha=alpha)
            truth = fit_watermark(qr, min(key.cover_shape))
            psnr_marked = psnr(cover, marked)
            for attack_name, attack in attacks.items():
                attacked = attack(marked, rng)
                recovered = extract(attacked, key)
                results.append(
                    Result(
                        image=name,
                        attack=attack_name,
                        alpha=float(alpha),
                        psnr_marked=psnr_marked,
                        psnr_attacked=psnr(cover, attacked),
                        psnr_watermark=psnr(truth, recovered),
                        decoded=decode_qr(recovered) == payload,
                    )
                )
    return results


def false_positive_check(
    covers: Mapping[str, np.ndarray], payload: str, alpha: float = 0.1
) -> list[tuple[str, str, bool]]:
    """Try each cover's key on images that were never watermarked.

    Returns ``(key_image, probed_image, decoded)`` triples. Any ``True`` is a
    false positive: the scheme "found" a watermark that was never embedded.
    """
    qr = make_qr(payload)
    keys = {name: embed(cover, qr, alpha=alpha)[1] for name, cover in covers.items()}
    outcomes = []
    for key_name, key in keys.items():
        for probe_name, probe in covers.items():
            height, width = key.cover_shape
            probe = cv2.resize(probe, (width, height), interpolation=cv2.INTER_AREA)
            decoded = decode_qr(extract(probe, key)) == payload
            outcomes.append((key_name, probe_name, decoded))
    return outcomes


def write_csv(results: list[Result], path: str | Path) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        for result in results:
            writer.writerow(asdict(result))


def decode_rate(results: list[Result]) -> dict[tuple[str, float], float]:
    """Fraction of images whose QR decoded, keyed by ``(attack, alpha)``."""
    totals: dict[tuple[str, float], list[bool]] = {}
    for result in results:
        totals.setdefault((result.attack, result.alpha), []).append(result.decoded)
    return {key: sum(values) / len(values) for key, values in totals.items()}
