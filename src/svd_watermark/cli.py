"""Command-line interface: ``svd-watermark embed | extract | benchmark``."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__, benchmark
from .core import WatermarkKey, embed, extract
from .io import read_image, write_image
from .metrics import psnr
from .qr import decode_qr, make_qr


def _cmd_embed(args: argparse.Namespace) -> int:
    cover = read_image(args.cover)
    watermark = make_qr(args.text) if args.text else read_image(args.watermark, grayscale=True)
    marked, key = embed(cover, watermark, alpha=args.alpha)

    output = Path(args.output)
    key_path = Path(args.key) if args.key else output.with_suffix(".key.npz")
    write_image(output, marked)
    key.save(key_path)
    print(f"watermarked image: {output}  (PSNR {psnr(cover, marked):.1f} dB vs original)")
    print(f"key:               {key_path}  (keep this private)")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    key = WatermarkKey.load(args.key)
    recovered = extract(read_image(args.image), key)
    if args.output:
        write_image(args.output, recovered)
        print(f"recovered watermark: {args.output}")
    text = decode_qr(recovered)
    if text is None:
        print("no QR payload could be decoded")
        return 0 if args.output else 1
    print(f"decoded payload: {text}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    covers = {Path(path).stem: read_image(path) for path in args.covers}
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    results = benchmark.run(covers, args.text, alphas=args.alphas, seed=args.seed)
    benchmark.write_csv(results, out / "results.csv")
    print(f"wrote {out / 'results.csv'}  ({len(results)} rows)")

    rates = benchmark.decode_rate(results)
    alphas = sorted({r.alpha for r in results})
    attacks = list(dict.fromkeys(r.attack for r in results))
    width = max(map(len, attacks))
    print(f"\ndecode rate over {len(covers)} image(s)")
    print(" " * width, *(f"{a:>5g}" for a in alphas))
    for attack in attacks:
        print(f"{attack:<{width}}", *(f"{rates[(attack, a)]:>5.2f}" for a in alphas))

    if not args.no_plots:
        from . import plots

        plots.decode_heatmap(results, out / "decode_heatmap.png")
        plots.tradeoff(results, out / "tradeoff.png")
        print(f"\nwrote figures to {out}/")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="svd-watermark", description="Invisible image watermarking in the SVD domain."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("embed", help="hide a watermark in an image")
    p.add_argument("cover", help="image to protect")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="text to hide, embedded as a QR code")
    source.add_argument("--watermark", help="path to a watermark image")
    p.add_argument("--alpha", type=float, default=0.02, help="strength (default: %(default)s)")
    p.add_argument("-o", "--output", required=True, help="where to save the watermarked image")
    p.add_argument("--key", help="where to save the key (default: <output>.key.npz)")
    p.set_defaults(func=_cmd_embed)

    p = commands.add_parser("extract", help="recover a watermark using its key")
    p.add_argument("image", help="suspect image")
    p.add_argument("--key", required=True, help="key file produced by 'embed'")
    p.add_argument("-o", "--output", help="save the recovered watermark image here")
    p.set_defaults(func=_cmd_extract)

    p = commands.add_parser("benchmark", help="measure robustness against an attack suite")
    p.add_argument("covers", nargs="+", help="cover images to test on")
    p.add_argument("--text", default="svd-watermark", help="QR payload (default: %(default)s)")
    p.add_argument(
        "--alphas", type=float, nargs="+", default=list(benchmark.DEFAULT_ALPHAS), metavar="A"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-o", "--output", default="results", help="output directory")
    p.add_argument("--no-plots", action="store_true", help="skip figures (no matplotlib needed)")
    p.set_defaults(func=_cmd_benchmark)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
