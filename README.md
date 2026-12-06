# svd-watermark

[![CI](https://github.com/k-yogendra/svd-watermark/actions/workflows/ci.yml/badge.svg)](https://github.com/k-yogendra/svd-watermark/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Hide a QR code inside a photograph by nudging its singular values, then get it back after the
image has been JPEG-compressed, resized, blurred or noised. Includes a benchmark that measures
exactly which attacks the watermark survives, and at what cost in image quality.

![Attacked images and the watermark recovered from each](docs/figures/gallery.png)

## Quick start

```bash
pip install git+https://github.com/k-yogendra/svd-watermark
```

```bash
# Hide a message. Writes the watermarked image and a private key file.
svd-watermark embed photo.png --text "(c) 2026 Jane Doe" -o marked.png

# Later: prove a re-hosted, recompressed copy is yours.
svd-watermark extract reposted.jpg --key marked.key.npz
# decoded payload: (c) 2026 Jane Doe
```

Or from Python:

```python
from svd_watermark import embed, extract, make_qr, decode_qr
from svd_watermark.io import read_image

cover = read_image("photo.png")  # float RGB in [0, 1]
marked, key = embed(cover, make_qr("(c) 2026 Jane Doe"), alpha=0.02)

decode_qr(extract(marked, key))  # "(c) 2026 Jane Doe"
```

## How it works

Any image channel $A$ factors as $A = U \Sigma V^\top$. The singular vectors $U$, $V$ hold the
picture's structure; the singular values $\sigma_i$ say how much each component contributes.
Small changes to the $\sigma_i$ change the image very little, and the $\sigma_i$ themselves move
very little when the image is perturbed (Weyl's inequality bounds the shift by the spectral norm
of the perturbation). That makes them a stable place to store information.

**Embed.** Take the SVD of the watermark, $W = U_w \Sigma_w V_w^\top$, and add its spectrum to
the cover's leading singular values with strength $\alpha$:

$$\tilde\sigma_i = \sigma_i + \alpha\,\sigma_{w,i}, \qquad \tilde A = U \tilde\Sigma V^\top$$

Both spectra are sorted in descending order, so the sum is too, and the marked image's own SVD
returns each value in the slot it was written to.

**Extract.** Take the singular values $\sigma'_i$ of the suspect image, undo the sum, and rebuild
the watermark with its own singular vectors:

$$\hat\sigma_{w,i} = \frac{\sigma'_i - \sigma_i}{\alpha}, \qquad \hat W = U_w \hat\Sigma_w V_w^\top$$

The key is therefore $(\sigma, U_w, V_w, \alpha)$. Each colour channel carries its own copy and
the estimates are averaged. Only the first `rank(W)` components are touched and stored, which
keeps the key to roughly 10 kB for a QR code.

The payload is a QR code because it turns "does the recovered watermark look right?" into a
yes/no question: it either scans back to the original text or it does not.

## Results

Three sample photographs, nine embedding strengths, nineteen attacks. Every attack ends with an
8-bit round trip, as a real file on disk would. Reproduce with `uv run python scripts/make_figures.py`;
raw numbers are in [docs/results.csv](docs/results.csv).

![Decode rate for every attack and embedding strength](docs/figures/decode_heatmap.png)

| alpha | PSNR of watermarked image | Attacks survived (of 57 image-attack pairs) |
| ---: | ---: | ---: |
| 0.01 | 42 – 44 dB | 19 |
| 0.02 | 36 – 38 dB | 26 |
| 0.05 | 28 – 30 dB | 32 |
| 0.10 | 22 – 24 dB | 41 |
| 0.20 | 17 – 19 dB | 48 |

![Imperceptibility and robustness against alpha](docs/figures/tradeoff.png)

What the numbers say:

- **JPEG is nearly free.** At `alpha = 0.02` (about 37 dB) the payload
  survives every JPEG setting down to quality 10 on all three images. JPEG discards
  high-frequency detail, which lives in the trailing singular values; the watermark sits in the
  leading ones.
- **Noise and blur cost strength.** White noise spreads energy over every singular direction,
  including the leading ones. Surviving `std = 0.05` needs `alpha = 0.05`; `std = 0.15` needs
  `alpha = 0.3` or more, by which point the watermark is plainly visible.
- **Brightness changes are the weak spot.** Scaling the image by a gain $g$ scales every
  singular value by $g$, so the estimate picks up an error of $(g-1)\,\sigma_i/\alpha$, which
  dwarfs the signal. A 20 % darkening defeats the scheme at almost every strength.
- **Quality falls about 6 dB per doubling of alpha**, as expected for a distortion linear in
  alpha. Most of that distortion is a global brightness lift from the first singular value.

## Limitations

This is a classical baseline, and the benchmark is here to show where it breaks as much as
where it holds.

- **Non-blind.** Extraction needs a key derived from the original image, so one key per image.
- **False positives.** Much of the watermark's structure lives in $U_w$ and $V_w$, which sit in
  the key rather than in the image. Running a key against an image that was never watermarked
  can therefore still produce something scannable. In the cross-test included here
  (`benchmark.false_positive_check`) one of the six mismatched key/image pairs decoded. This
  weakness of singular-value schemes was pointed out by Zhang and Li (2005), and it means a
  successful extraction alone is not proof of ownership.
- **No geometric resynchronisation.** A 1° rotation and a mild centre crop survive at moderate
  strength, but larger geometric changes are not corrected for.
- **PSNR is a blunt instrument.** It is reported for comparability, not as a perceptual metric.

## Benchmark your own images

```bash
svd-watermark benchmark photos/*.jpg --text "my payload" -o results/
```

Writes `results.csv` plus the heatmap and trade-off figures (figures need the `plots` extra:
`pip install 'svd-watermark[plots]'`). Attacks are plain functions in
[`attacks.py`](src/svd_watermark/attacks.py); pass your own mapping to `benchmark.run` to extend
the suite.

## Development

```bash
git clone https://github.com/k-yogendra/svd-watermark && cd svd-watermark
uv sync
uv run pytest
uv run ruff check .
```

## References

- R. Liu and T. Tan, "An SVD-based watermarking scheme for protecting rightful ownership,"
  *IEEE Transactions on Multimedia*, 4(1), 2002.
- X.-P. Zhang and K. Li, "Comments on 'An SVD-based watermarking scheme for protecting rightful
  ownership'," *IEEE Transactions on Multimedia*, 7(3), 2005.

Sample images are public-domain or CC0; see [assets/README.md](assets/README.md).

## License

[MIT](LICENSE)
