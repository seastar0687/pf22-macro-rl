"""Build a single-file copy of the experiment report, with every figure embedded.

    python experiments/build_report.py      # -> docs/PF22_RL_experiment_report.html

experiments/results/report.html links its figures as figures/*.png; this copy inlines them as
base64 data URIs so the one file can be sent around (Discord, e-mail) and opened offline in a
browser. Run experiments/make_figures.py first if the figures changed.
"""

from __future__ import annotations

import argparse
import base64
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "experiments" / "results" / "report.html"
OUT = ROOT / "docs" / "PF22_RL_experiment_report.html"
IMG = re.compile(r'src="(figures/[^"]+\.png)"')


def build(src: Path, out: Path) -> int:
    html = src.read_text(encoding="utf-8")
    missing = [m for m in IMG.findall(html) if not (src.parent / m).is_file()]
    if missing:
        raise FileNotFoundError(f"figures not found next to {src}: {missing}")

    def inline(m: re.Match) -> str:
        data = base64.b64encode((src.parent / m.group(1)).read_bytes()).decode("ascii")
        return f'src="data:image/png;base64,{data}"'

    page, n = IMG.subn(inline, html)
    if not page.lstrip().lower().startswith('<meta charset="utf-8">'):
        raise ValueError(f"{src} must start with <meta charset=\"utf-8\"> so the copy opens correctly")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {n} figures embedded)")
    return n


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, default=SRC)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    build(args.src, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
