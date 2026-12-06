"""QR codes as watermark payloads.

A QR code makes a good watermark because success is unambiguous: after an
attack the recovered image either still scans to the original text or it
does not.
"""

from __future__ import annotations

import cv2
import numpy as np
import segno

_QUIET_ZONE = 4  # modules of white border required by the QR standard
_MIN_DECODE_SIDE = 400


def make_qr(text: str, error: str = "h") -> np.ndarray:
    """Render ``text`` as a QR code, one pixel per module, white = 1.0.

    ``error`` is the error-correction level: ``l``, ``m``, ``q`` or ``h``
    (highest, tolerates roughly 30 % damaged modules).
    """
    code = segno.make(text, error=error, micro=False)
    dark = np.array(list(code.matrix_iter(scale=1, border=_QUIET_ZONE)), dtype=np.float64)
    return 1.0 - np.clip(dark, 0.0, 1.0)


def decode_qr(image: np.ndarray) -> str | None:
    """Try to read a QR code from an image in [0, 1]. Returns ``None`` on failure."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim == 3:
        image = image.mean(axis=2)
    gray = (np.clip(image, 0.0, 1.0) * 255).round().astype(np.uint8)

    if max(gray.shape) < _MIN_DECODE_SIDE:
        scale = int(np.ceil(_MIN_DECODE_SIDE / max(gray.shape)))
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    detector = cv2.QRCodeDetector()
    for candidate in (binary, gray):
        padded = cv2.copyMakeBorder(candidate, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=255)
        try:
            text, _, _ = detector.detectAndDecode(padded)
        except cv2.error:
            # OpenCV raises on degenerate detections instead of returning "".
            text = ""
        if text:
            return text
    return None
