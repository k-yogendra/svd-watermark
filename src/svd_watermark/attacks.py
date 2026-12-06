"""Image distortions used to stress-test a watermark.

Every attack takes and returns a float image in [0, 1] of the same shape, and
finishes with an 8-bit round trip, because that is what a real file on disk
looks like.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

Attack = Callable[[np.ndarray, np.random.Generator], np.ndarray]


def _quantize(image: np.ndarray) -> np.ndarray:
    return (np.clip(image, 0.0, 1.0) * 255.0).round() / 255.0


def identity(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Save as a lossless 8-bit file and nothing else."""
    return _quantize(image)


def gaussian_noise(std: float) -> Attack:
    def attack(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return _quantize(image + rng.normal(0.0, std, size=image.shape))

    return attack


def salt_and_pepper(amount: float) -> Attack:
    """Set a fraction ``amount`` of pixels to pure black or white."""

    def attack(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = image.copy()
        draw = rng.random(image.shape[:2])
        out[draw < amount / 2] = 0.0
        out[draw > 1 - amount / 2] = 1.0
        return _quantize(out)

    return attack


def jpeg(quality: int) -> Attack:
    def attack(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        data = (_quantize(image) * 255).astype(np.uint8)
        ok, encoded = cv2.imencode(".jpg", data, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
        return decoded.astype(np.float64) / 255.0

    return attack


def gaussian_blur(sigma: float) -> Attack:
    def attack(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return _quantize(cv2.GaussianBlur(image, (0, 0), sigma))

    return attack


def rescale(factor: float) -> Attack:
    """Downscale by ``factor`` and scale back up to the original size."""

    def attack(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        height, width = image.shape[:2]
        small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        return _quantize(cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC))

    return attack


def brightness(gain: float) -> Attack:
    def attack(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return _quantize(image * gain)

    return attack


def crop(fraction: float) -> Attack:
    """Black out a border so that only the central ``fraction`` of the area survives."""

    def attack(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        height, width = image.shape[:2]
        keep = np.sqrt(fraction)
        dy, dx = int(height * (1 - keep) / 2), int(width * (1 - keep) / 2)
        out = np.zeros_like(image)
        out[dy : height - dy, dx : width - dx] = image[dy : height - dy, dx : width - dx]
        return _quantize(out)

    return attack


def rotate(degrees: float) -> Attack:
    def attack(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        height, width = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
        rotated = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)
        return _quantize(rotated)

    return attack


#: The default suite, ordered roughly from mild to severe within each family.
DEFAULT_ATTACKS: dict[str, Attack] = {
    "none (8-bit PNG)": identity,
    "JPEG q=90": jpeg(90),
    "JPEG q=70": jpeg(70),
    "JPEG q=50": jpeg(50),
    "JPEG q=30": jpeg(30),
    "JPEG q=10": jpeg(10),
    "noise std=0.01": gaussian_noise(0.01),
    "noise std=0.05": gaussian_noise(0.05),
    "noise std=0.10": gaussian_noise(0.10),
    "noise std=0.15": gaussian_noise(0.15),
    "salt & pepper 5%": salt_and_pepper(0.05),
    "blur sigma=1": gaussian_blur(1.0),
    "blur sigma=2": gaussian_blur(2.0),
    "rescale 50%": rescale(0.5),
    "rescale 25%": rescale(0.25),
    "brightness +10%": brightness(1.1),
    "brightness -20%": brightness(0.8),
    "crop to 90% area": crop(0.9),
    "rotate 1 deg": rotate(1.0),
}
