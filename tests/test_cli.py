import numpy as np

from svd_watermark.cli import main
from svd_watermark.io import read_image, write_image


def _cover(path):
    y, x = np.mgrid[0:200, 0:260] / 200.0
    image = np.stack([0.4 + 0.2 * np.sin(4 * x + p) * np.cos(3 * y) for p in (0, 1, 2)], axis=-1)
    write_image(path, image)


def test_embed_then_extract_from_files(tmp_path, capsys):
    cover, marked = tmp_path / "cover.png", tmp_path / "marked.png"
    _cover(cover)
    assert main(["embed", str(cover), "--text", "hello world", "--alpha", "0.05",
                 "-o", str(marked)]) == 0  # fmt: skip
    assert (tmp_path / "marked.key.npz").exists()

    # Re-save as JPEG, as a site re-hosting the image would.
    reposted = tmp_path / "reposted.jpg"
    write_image(reposted, read_image(marked))
    capsys.readouterr()
    assert main(["extract", str(reposted), "--key", str(tmp_path / "marked.key.npz")]) == 0
    assert "decoded payload: hello world" in capsys.readouterr().out


def test_extract_fails_on_unmarked_image(tmp_path):
    cover, marked = tmp_path / "cover.png", tmp_path / "marked.png"
    _cover(cover)
    main(["embed", str(cover), "--text", "hello", "-o", str(marked)])
    assert main(["extract", str(cover), "--key", str(tmp_path / "marked.key.npz")]) == 1


def test_benchmark_writes_csv(tmp_path):
    cover = tmp_path / "cover.png"
    _cover(cover)
    out = tmp_path / "results"
    assert main(["benchmark", str(cover), "--alphas", "0.05", "--no-plots", "-o", str(out)]) == 0
    lines = (out / "results.csv").read_text().splitlines()
    assert lines[0].startswith("image,attack,alpha")
    assert len(lines) > 10
