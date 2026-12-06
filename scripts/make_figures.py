"""Regenerate the figures and result tables shown in the README.

uv run python scripts/make_figures.py
"""

from pathlib import Path

from svd_watermark import benchmark, plots
from svd_watermark.attacks import DEFAULT_ATTACKS
from svd_watermark.io import read_image

ROOT = Path(__file__).resolve().parent.parent
PAYLOAD = "https://github.com/k-yogendra/svd-watermark"
GALLERY = ["none (8-bit PNG)", "JPEG q=10", "noise std=0.05", "blur sigma=1", "rescale 50%",
           "rotate 1 deg", "brightness -20%"]  # fmt: skip


def main() -> None:
    covers = {p.stem: read_image(p) for p in sorted((ROOT / "assets" / "covers").glob("*.png"))}
    figures = ROOT / "docs" / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    results = benchmark.run(covers, PAYLOAD)
    benchmark.write_csv(results, ROOT / "docs" / "results.csv")
    plots.decode_heatmap(results, figures / "decode_heatmap.png")
    plots.tradeoff(results, figures / "tradeoff.png")
    plots.gallery(
        covers["astronaut"],
        PAYLOAD,
        alpha=0.05,
        attacks={name: DEFAULT_ATTACKS[name] for name in GALLERY},
        path=figures / "gallery.png",
    )

    print("false-positive check (key from row image, probed on unmarked column image):")
    for key_image, probe, decoded in benchmark.false_positive_check(covers, PAYLOAD):
        print(f"  {key_image:>10} -> {probe:<10} {'DECODED' if decoded else '-'}")


if __name__ == "__main__":
    main()
