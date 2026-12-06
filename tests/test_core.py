from pathlib import Path

import numpy as np
import pytest

from svd_watermark import WatermarkKey, decode_qr, embed, extract, make_qr, psnr
from svd_watermark.attacks import DEFAULT_ATTACKS, jpeg
from svd_watermark.io import read_image

PAYLOAD = "https://example.com/owner/42"


@pytest.fixture(scope="module")
def cover():
    # Smooth synthetic photo-like image: gradients plus low-frequency texture.
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:240, 0:320] / 240.0
    base = 0.35 + 0.25 * np.sin(3 * x) * np.cos(2 * y)
    channels = [base + 0.1 * np.sin(5 * x + phase) for phase in (0.0, 1.0, 2.0)]
    image = np.stack(channels, axis=-1) + rng.normal(0, 0.01, (240, 320, 3))
    return np.clip(image, 0, 1)


def test_roundtrip_recovers_payload(cover):
    marked, key = embed(cover, make_qr(PAYLOAD), alpha=0.05)
    assert marked.shape == cover.shape
    assert marked.min() >= 0 and marked.max() <= 1
    assert decode_qr(extract(marked, key)) == PAYLOAD


def test_small_alpha_is_imperceptible(cover):
    marked, _ = embed(cover, make_qr(PAYLOAD), alpha=0.01)
    assert psnr(cover, marked) > 38


def test_distortion_grows_with_alpha(cover):
    qr = make_qr(PAYLOAD)
    quality = [psnr(cover, embed(cover, qr, alpha=a)[0]) for a in (0.01, 0.05, 0.2)]
    assert quality == sorted(quality, reverse=True)


def test_survives_jpeg():
    # Needs a real photograph: JPEG strips the faint noise floor of a synthetic one.
    cover = read_image(Path(__file__).parent.parent / "assets" / "covers" / "chelsea.png")
    marked, key = embed(cover, make_qr(PAYLOAD), alpha=0.05)
    attacked = jpeg(50)(marked, np.random.default_rng(0))
    assert decode_qr(extract(attacked, key)) == PAYLOAD


def test_unmarked_cover_yields_nothing(cover):
    _, key = embed(cover, make_qr(PAYLOAD), alpha=0.05)
    assert decode_qr(extract(cover, key)) is None


def test_grayscale_cover(cover):
    gray = cover.mean(axis=2)
    marked, key = embed(gray, make_qr(PAYLOAD), alpha=0.05)
    assert marked.shape == gray.shape
    assert decode_qr(extract(marked, key)) == PAYLOAD


def test_resized_suspect_is_handled(cover):
    marked, key = embed(cover, make_qr(PAYLOAD), alpha=0.1)
    half = marked[::2, ::2]
    assert extract(half, key).shape == (240, 240)


def test_key_roundtrip(tmp_path, cover):
    marked, key = embed(cover, make_qr(PAYLOAD), alpha=0.05)
    key.save(tmp_path / "key.npz")
    loaded = WatermarkKey.load(tmp_path / "key.npz")
    assert loaded.alpha == key.alpha
    assert loaded.cover_shape == key.cover_shape
    np.testing.assert_array_equal(extract(marked, loaded), extract(marked, key))


def test_rejects_bad_input(cover):
    with pytest.raises(ValueError):
        embed(cover, make_qr(PAYLOAD), alpha=0)
    _, key = embed(cover, make_qr(PAYLOAD))
    with pytest.raises(ValueError):
        extract(cover.mean(axis=2), key)


@pytest.mark.parametrize("name", DEFAULT_ATTACKS)
def test_attacks_preserve_shape_and_range(cover, name):
    out = DEFAULT_ATTACKS[name](cover, np.random.default_rng(0))
    assert out.shape == cover.shape
    assert out.min() >= 0 and out.max() <= 1


def test_psnr():
    a = np.zeros((4, 4))
    assert psnr(a, a) == float("inf")
    assert psnr(a, a + 0.1) == pytest.approx(20.0)
    with pytest.raises(ValueError):
        psnr(a, np.zeros((2, 2)))
