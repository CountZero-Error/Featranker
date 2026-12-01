"""Generate the README art: dossier banner and chapter tags (stdlib only, deterministic).

Usage: python docs/assets/make_readme_art.py [OUT_DIR]   (default OUT_DIR: this folder)
"""
import re
import sys
from xml.sax.saxutils import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYPROJECT = HERE.parents[1] / "pyproject.toml"


def read_version():
    try:
        found = re.search(r'^version = "([^"]+)"', PYPROJECT.read_text(encoding="utf-8"), flags=re.M)
    except (OSError, UnicodeDecodeError) as e:
        sys.exit(f"[x] cannot read version from {PYPROJECT}: {e}")
    if not found:
        sys.exit(f"[x] cannot read version from {PYPROJECT}: no version line")
    return found.group(1)

# ---- 5x7 pixel font ----
_G = {
    "A": ".###.|#...#|#...#|#####|#...#|#...#|#...#",
    "B": "####.|#...#|#...#|####.|#...#|#...#|####.",
    "C": ".####|#....|#....|#....|#....|#....|.####",
    "D": "####.|#...#|#...#|#...#|#...#|#...#|####.",
    "E": "#####|#....|#....|####.|#....|#....|#####",
    "F": "#####|#....|#....|####.|#....|#....|#....",
    "G": ".####|#....|#....|#..##|#...#|#...#|.###.",
    "H": "#...#|#...#|#...#|#####|#...#|#...#|#...#",
    "I": "#####|..#..|..#..|..#..|..#..|..#..|#####",
    "J": "..###|...#.|...#.|...#.|...#.|#..#.|.##..",
    "K": "#...#|#..#.|#.#..|##...|#.#..|#..#.|#...#",
    "L": "#....|#....|#....|#....|#....|#....|#####",
    "M": "#...#|##.##|#.#.#|#.#.#|#...#|#...#|#...#",
    "N": "#...#|##..#|#.#.#|#..##|#...#|#...#|#...#",
    "O": ".###.|#...#|#...#|#...#|#...#|#...#|.###.",
    "P": "####.|#...#|#...#|####.|#....|#....|#....",
    "Q": ".###.|#...#|#...#|#...#|#.#.#|#..#.|.##.#",
    "R": "####.|#...#|#...#|####.|#.#..|#..#.|#...#",
    "S": ".####|#....|#....|.###.|....#|....#|####.",
    "T": "#####|..#..|..#..|..#..|..#..|..#..|..#..",
    "U": "#...#|#...#|#...#|#...#|#...#|#...#|.###.",
    "V": "#...#|#...#|#...#|#...#|#...#|.#.#.|..#..",
    "W": "#...#|#...#|#...#|#.#.#|#.#.#|##.##|#...#",
    "X": "#...#|#...#|.#.#.|..#..|.#.#.|#...#|#...#",
    "Y": "#...#|#...#|.#.#.|..#..|..#..|..#..|..#..",
    "Z": "#####|....#|...#.|..#..|.#...|#....|#####",
    "0": ".###.|#...#|#..##|#.#.#|##..#|#...#|.###.",
    "1": "..#..|.##..|..#..|..#..|..#..|..#..|.###.",
    "2": ".###.|#...#|....#|...#.|..#..|.#...|#####",
    "3": "####.|....#|....#|.###.|....#|....#|####.",
    "4": "...#.|..##.|.#.#.|#..#.|#####|...#.|...#.",
    "5": "#####|#....|####.|....#|....#|#...#|.###.",
    "6": "..##.|.#...|#....|####.|#...#|#...#|.###.",
    "7": "#####|....#|...#.|..#..|..#..|..#..|..#..",
    "8": ".###.|#...#|#...#|.###.|#...#|#...#|.###.",
    "9": ".###.|#...#|#...#|.####|....#|...#.|.##..",
    " ": ".....|.....|.....|.....|.....|.....|.....",
    ".": ".....|.....|.....|.....|.....|.....|..#..",
    ",": ".....|.....|.....|.....|.....|..#..|.#...",
    "-": ".....|.....|.....|.###.|.....|.....|.....",
    "/": "....#|....#|...#.|..#..|.#...|#....|#....",
    ":": ".....|..#..|..#..|.....|..#..|..#..|.....",
    "·": ".....|.....|.....|..#..|.....|.....|.....",
    "§": ".###.|#....|.###.|#...#|.###.|....#|.###.",
    "◆": ".....|..#..|.###.|#####|.###.|..#..|.....",
    "⟡": ".....|..#..|.#.#.|#.#.#|.#.#.|..#..|.....",
    "▸": ".....|#....|###..|#####|###..|#....|.....",
    ">": ".....|#....|.#...|..#..|.#...|#....|.....",
    "_": ".....|.....|.....|.....|.....|.....|#####",
    "+": ".....|..#..|..#..|#####|..#..|..#..|.....",
}
GLYPHS = {k: v.split("|") for k, v in _G.items()}
ADVANCE = 6  # cells per character: 5 wide + 1 gap


def width(text, px):
    return (len(text) * ADVANCE - 1) * px


def _n(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def path_d(text, x, y, px):
    """Path data: one square per lit cell; dots are whole pixels.
    Moves are relative to the previous square's corner to keep the file small."""
    size = px - (round(px * 0.15) if px >= 4 else 0)  # whole-pixel dots keep the path short
    out, px0, py0 = [], 0.0, 0.0
    for i, ch in enumerate(text.upper()):
        for r, row in enumerate(GLYPHS.get(ch, GLYPHS[" "])):
            for c, cell in enumerate(row):
                if cell != "#":
                    continue
                cx = x + (i * ADVANCE + c) * px + (px - size) / 2
                cy = y + r * px + (px - size) / 2
                cmd = "M" if not out else "m"
                dx, dy = round(cx - px0, 2), round(cy - py0, 2)
                out.append(f"{cmd}{_n(dx)} {_n(dy)}h{_n(size)}v{_n(size)}h-{_n(size)}z")
                px0, py0 = px0 + dx, py0 + dy  # track what was emitted, so rounding cannot drift
    return "".join(out)


def text(text_, x, y, px, color, opacity=None):
    extra = f' fill-opacity="{opacity}"' if opacity is not None else ""
    return f'<path fill="{color}"{extra} d="{path_d(text_, x, y, px)}"/>'


def centered(text_, cx, y, px, color):
    return text(text_, cx - width(text_, px) / 2, y, px, color)



# ---- drawing ----
PAPER, INK, RULE, MUTED = "#e8e3d3", "#1c1b17", "#8b846f", "#5f5a4c"
AMBER, AMBER_TEXT = "#c7701a", "#8f4f0c"
GRAPHITE, PHOS, PHOS_INK, PHOS_DIM = "#191814", "#f0a535", "#e6dfcb", "#a39c86"
RED, BAND_INK, BEZEL = "#a8281e", "#f2eee2", "#cdc6ae"
TAGLINE = "FEATURE RANKING YOU CAN CHECK"
ALT = "FEATRANKER: Feature ranking you can check"
PROMPT = "> HELD-OUT DATA // DUMMY BASELINE // ONE CONSENSUS"
CHAPTERS = [("01-install", "INSTALL", True), ("02-quick-start", "QUICK START", True),
            ("03-10-minute-recipe", "10-MINUTE RECIPE", True), ("04-how-it-works", "HOW IT WORKS", True),
            ("05-when-to-use-featranker", "WHEN TO USE FEATRANKER", True), ("06-feature-map", "FEATURE MAP", True),
            ("07-docs", "DOCS", True), ("why-featranker", "WHY FEATRANKER", False),
            ("development", "DEVELOPMENT", False), ("license", "LICENSE", False)]


def svg(w, h, body, title=ALT, root=""):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"{root}>'
            f'<title>{title}</title>{body}</svg>\n')


def rect(x, y, w, h, fill, extra=""):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" {extra}/>'


SCAN = ('<defs><pattern id="scan" width="4" height="4" patternUnits="userSpaceOnUse">'
        '<rect width="4" height="1" fill="#ffffff" fill-opacity="0.05"/></pattern></defs>')


def bezel(x, y, w, h):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{BEZEL}"/>'
            f'<path d="M{x + 2} {y + h - 6}V{y + 6}Q{x + 2} {y + 2} {x + 6} {y + 2}H{x + w - 6}" fill="none" stroke="#ece7d4" stroke-width="2"/>'
            f'<path d="M{x + w - 2} {y + 6}V{y + h - 6}Q{x + w - 2} {y + h - 2} {x + w - 6} {y + h - 2}H{x + 6}" fill="none" stroke="#9b947b" stroke-width="2"/>')


def screen(x, y, w, h):
    return (f'<rect x="{x - 3}" y="{y - 3}" width="{w + 6}" height="{h + 6}" rx="8" fill="#a39c86"/>'
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{GRAPHITE}"/>'
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="url(#scan)"/>')


def lamps(x, y, colors):
    return "".join(rect(x + i * 16, y, 8, 8, c) for i, c in enumerate(colors))


def banner(version):
    w = 1200
    band_text = f"FEATRANKER // FEATURE RANKING // FIELD MANUAL // REV {version}"
    band = rect(0, 0, w, 44, RED) + text(band_text, 24, 15, 2, BAND_INK)
    cells = [("DESIGNATION", f"FR-{version}"), ("TITLE", "README"), ("STATUS", "CURRENT"),
             ("REVISION", version), ("LICENSE", "MIT")]
    grid = rect(0, 44, w, 130, PAPER) + text("DOCUMENT CONTROL", 24, 58, 2, AMBER_TEXT)
    grid += rect(24, 88, 1152, 2, INK)
    cw = 1152 / 5
    for i, (k, v) in enumerate(cells):
        x = 24 + i * cw
        grid += text(k, x + 14, 102, 2, MUTED) + text(v, x + 14, 124, 3, INK)
        if i:
            grid += rect(round(x, 1), 90, 1, 62, RULE)
    grid += rect(24, 152, 1152, 1, RULE) + rect(24, 162, 1152, 2, INK) + rect(24, 167, 1152, 1, INK)
    y0 = 184
    crt = bezel(24, y0, 1152, 310) + screen(56, y0 + 24, 1088, 254)
    tx = (w - width("FEATRANKER", 12)) / 2
    crt += text("FEATRANKER", tx + 4, y0 + 60 + 4, 12, AMBER_TEXT)
    crt += text("FEATRANKER", tx, y0 + 60, 12, PHOS)
    crt += centered(TAGLINE, w / 2, y0 + 176, 4, PHOS_INK)
    crt += text(PROMPT, 96, y0 + 232, 2, PHOS_DIM)
    crt += rect(96 + width(PROMPT, 2) + 8, y0 + 232, 10, 14, PHOS)
    crt += lamps(60, y0 + 288, [PHOS, PHOS_DIM, RED])
    plate = f"FR-{version}"
    crt += text(plate, 1176 - 40 - width(plate, 2), y0 + 286, 2, MUTED)
    root = f' role="img" aria-label="FEATRANKER, revision {version}: Feature ranking you can check"'
    return svg(w, 508, rect(0, 0, w, 508, PAPER) + SCAN + band + grid + crt, root=root)


def chapter_tag(label):
    w, h = 1200, 38
    bw = width(label, 2) + 36
    body = (rect(0, 3, bw, 30, INK) + text(label, 18, 11, 2, PAPER) + rect(bw + 4, 3, 8, 8, AMBER)
            + rect(bw + 20, 13, w - bw - 20, 2, RULE) + rect(bw + 20, 19, w - bw - 20, 1, RULE))
    root = f' role="img" aria-label="{escape(label, {chr(34): "&quot;"})}"'
    return svg(w, h, body, title=label, root=root)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    (out / "chapters").mkdir(parents=True, exist_ok=True)
    files = {"featranker-banner.svg": banner(read_version())}
    for slug, name, numbered in CHAPTERS:
        num = slug[:2] if numbered else ""
        files[f"chapters/{slug}.svg"] = chapter_tag(f"§ {num} · {name}" if numbered else f"◆ {name}")
        files[f"chapters/zh-{slug}.svg"] = chapter_tag(f"§ {num}" if numbered else "◆")
    for rel, content in files.items():
        (out / rel).write_text(content, encoding="utf-8", newline="\n")
        print(f"[+] wrote {out / rel}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, AttributeError) as e:
        sys.exit(f"[x] {e}")
