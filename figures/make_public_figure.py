"""Cifaraki, Idea Descent (v8). Run: python3 -B make_public_figure_v8.py

The chart carries the curves; a four-column grid of captions below it carries
the ideas. Two font sizes, three hues, no leader lines.

The 731 compression records start on June 6. Dates for parallel June teams are
interleaved from local/relative clocks. A record is not a new test query. All
trajectory constants are the verified ones published with v6.
Needs matplotlib (with its numpy, Pillow and fontTools). No datasets are read.
"""
from pathlib import Path
import math
import os
import sys

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(OUT / ".mplconfig")
os.environ["XDG_CACHE_HOME"] = str(OUT / ".cache")
import matplotlib as mpl
import numpy as np
mpl.use("Agg")
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch
from matplotlib.path import Path as Outline
from PIL import Image, ImageFont
from PIL.PngImagePlugin import PngInfo

# (Compression ordinal, reported or preserved tar.gz bytes, official test %).
# At 429, use the gzip size of the same 8-bit auxiliary export, not ZIP.
# The last Codex marker is joint work, not a claim of sole credit.
CODEX = [
    (26, 99972, 94.06), (41, 81266, 94.06), (58, 80456, 94.25),
    (60, 77003, 94.25), (67, 73009, 94.10), (102, 72885, 94.05), (108, 70074, 94.05),
    (144, 49949, 94.09), (429, 46930, 94.06), (441, 45228, 94.02),
    (561, 44684, 94.17),
]
# No new test best from 562 through 704. This is a carry-forward, not another
# evaluation. It spans late August refinements and the September-October work.
HOLD_TO = 704
# The first two sizes are rounded estimates: the June scorer printed KiB.
# Only the last one is an exact archive length. July was a fresh start.
CLAUDE_JUNE = [
    (22, 134 * 1024, 94.51), (28, round(90.9 * 1024), 94.12), (101, 63513, 94.05),
]
CLAUDE_JULY = [
    (460, 12169730, 94.10), (468, 212580, 94.06), (470, 96869, 94.08),
    (509, 44238, 94.01),
]
COPILOT = [
    (705, 43201, 94.17), (719, 37146, 94.06), (729, 36770, 94.18), (731, 34537, 94.35),
]
IMAGES_12 = 12 * 32 * 32 * 3

W, H, DPI = 2400, 1350, 300
PT = 72 / DPI
BIG, BODY = 128, 39                                          # the only two font sizes
PAPER, INK, SLATE, MIST, HAIR = "#FAF9F6", "#14222A", "#4D5E66", "#707F86", "#8D9AA0"
GREEN, RED, BLUE = "#0F7B6C", "#C8361B", "#2E669E"
BAND = "#EDF2EE"                                             # emerald, whispered onto the paper


def blend(a, b, t):
    return tuple(((1 - t) * int(a[i:i + 2], 16) + t * int(b[i:i + 2], 16)) / 255 for i in (1, 3, 5))


# ---------------------------------------------------------------- type
class Face:
    """Glyph outlines with pair kerning and tracking: exact ink, no hinting."""
    HELVETICA = Path("/System/Library/Fonts/HelveticaNeue.ttc")

    def __init__(self, bold):
        path, index = self.HELVETICA, int(bold)
        if not path.exists():
            index, names = 0, {f.name for f in font_manager.fontManager.ttflist}
            family = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in names)
            path = font_manager.findfont(font_manager.FontProperties(family=family, weight=700 if bold else 400))
        self.font = TTFont(path, fontNumber=index, lazy=True)
        self.upem = self.font["head"].unitsPerEm
        self.cmap, self.glyphs = self.font.getBestCmap(), self.font.getGlyphSet()
        self.metric = ImageFont.truetype(str(path), 1000, index=index, layout_engine=ImageFont.Layout.BASIC)
        self.stem, self.bold = 118 if bold else 74, bold

    def arrow(self):
        """Helvetica Neue has no arrow, so draw one at the weight of its hyphen."""
        s, y, x0, x1, h = self.stem * .86, 262, 70, 930, 205
        k = s / math.sqrt(2)
        shaft = [(x0, y - s / 2), (x1 - s, y - s / 2), (x1 - s, y + s / 2), (x0, y + s / 2)]
        head = [(x1, y), (x1 - h - k, y + h + k), (x1 - h - 2 * k, y + h), (x1 - 2 * k, y),
                (x1 - h - 2 * k, y - h), (x1 - h - k, y - h - k)]
        verts, codes = [], []
        for ring in (shaft, head):
            verts += ring + [ring[0]]
            codes += [Outline.MOVETO] + [Outline.LINETO] * (len(ring) - 1) + [Outline.CLOSEPOLY]
        return verts, codes, 1000

    def glyph(self, ch):
        if ch == "→" and ord(ch) not in self.cmap:
            return self.arrow()
        pen, k = _Pen(self.glyphs), 1000 / self.upem
        g = self.glyphs[self.cmap[ord(ch)]]
        g.draw(pen)
        return [(x * k, y * k) for x, y in pen.verts], pen.codes, g.width * k

    def kern(self, a, b):
        if "→" in (a, b):
            return 0
        m = self.metric.getlength
        return m(a + b) - m(a) - m(b)


class _Pen(BasePen):
    def __init__(self, glyphs):
        super().__init__(glyphs)
        self.verts, self.codes = [], []

    def _add(self, code, *pts):
        self.verts += pts
        self.codes += [code] * len(pts)

    def _moveTo(self, p):
        self._add(Outline.MOVETO, p)

    def _lineTo(self, p):
        self._add(Outline.LINETO, p)

    def _qCurveToOne(self, a, b):
        self._add(Outline.CURVE3, a, b)

    def _curveToOne(self, a, b, c):
        self._add(Outline.CURVE4, a, b, c)

    def _closePath(self):
        self._add(Outline.CLOSEPOLY, self.verts[-1])


FACES = {False: Face(False), True: Face(True)}


def shape(value, size, bold):
    """Outline of one string at the origin, and its advance width."""
    face, x, verts, codes, prev = FACES[bold], 0.0, [], [], None
    track = -28 if size == BIG else -14 if bold else -6
    for ch in value:
        if prev:
            x += face.kern(prev, ch) + (0 if prev.isdigit() and ch.isdigit() else track)
        v, c, advance = face.glyph(ch)
        verts += [((x + a) * size / 1000, -b * size / 1000) for a, b in v]
        codes += c
        x, prev = x + advance, ch
    return verts, codes, x * size / 1000


# ---------------------------------------------------------------- page
class Sheet:
    def __init__(self):
        mpl.rcParams.update({"svg.fonttype": "path", "svg.hashsalt": "cifaraki-idea-descent-v8", "path.simplify": False})
        self.fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=PAPER)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
        self.ax.set_axis_off()
        self.sizes, self.labels, self.solids, self.rules, self.ink = set(), [], [], [], []

    def text(self, x, y, runs, color=INK, size=BODY, bold=False, align="left"):
        """Set runs of (string, color, bold) on one baseline, flush to their ink."""
        self.sizes.add(size)
        runs = [(runs, color, bold)] if isinstance(runs, str) else runs
        placed, pen = [], 0.0
        for value, c, b in runs:
            verts, codes, advance = shape(value, size, b)
            placed.append(([(px + pen, py) for px, py in verts], codes, c))
            pen += advance
        xs = [px for v, _, _ in placed for px, _ in v]
        shift = x - {"left": min(xs), "center": (min(xs) + max(xs)) / 2, "right": max(xs)}[align]
        for verts, codes, c in placed:
            if verts:
                self.ink.append(self.ax.add_patch(PathPatch(
                    Outline([(px + shift, py + y) for px, py in verts], codes),
                    facecolor=c, edgecolor="none", lw=0, snap=False, zorder=10)))
        ys = [py for v, _, _ in placed for _, py in v]
        box = (min(xs) + shift, min(ys) + y, max(xs) + shift, max(ys) + y)
        self.labels.append(("".join(r[0] for r in runs), box))
        return box

    @staticmethod
    def width(runs, size=BODY):
        pen, xs = 0.0, []
        for value, _, b in runs:
            verts, _, advance = shape(value, size, b)
            xs += [px + pen for px, _ in verts]
            pen += advance
        return max(xs) - min(xs)

    def audit(self, air=8):
        """Ink boxes: nothing touches, crosses, straddles the band, or leaves the margins."""
        apart = lambda a, b, d: a[2] + d <= b[0] or b[2] + d <= a[0] or a[3] + d <= b[1] or b[3] + d <= a[1]
        faults = []
        for j, (name, box) in enumerate(self.labels):
            if box[0] < LEFT - 1 or box[2] > RIGHT + 1 or box[1] < 64 or box[3] > H - 64:
                faults.append(("margin", name))
            faults += [("text", name, other) for other, b in self.labels[:j] if not apart(box, b, air)]
            faults += [("curve", name) for b in self.solids if not apart(box, b, air)]
            faults += [("hairline", name) for b in self.rules if not apart(box, b, air)]
            c = self.card
            inside = c[0] + air <= box[0] and box[2] <= c[2] - air and c[1] + air <= box[1] and box[3] <= c[3] - air
            if not inside and not apart(box, c, air):
                faults.append(("band edge", name))
        return faults

    def pixels(self):
        self.fig.canvas.draw()
        return Image.frombuffer("RGBA", (W, H), self.fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1).convert("RGB")

    def crossings(self):
        """Pixels where type sits on anything but bare paper or bare band."""
        full = np.asarray(self.pixels())
        for patch in self.ink:
            patch.set_visible(False)
        bare = np.asarray(self.pixels())
        for patch in self.ink:
            patch.set_visible(True)
        ground = [np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in (PAPER, BAND)]
        clear = np.any([np.abs(bare.astype(int) - g).max(-1) <= 1 for g in ground], axis=0)
        return int(((full != bare).any(-1) & ~clear).sum())

    def trail(self, points, color, width, layer, radius=15):
        """A staircase with softly rounded corners."""
        pts = [p for k, p in enumerate(points) if k == 0 or math.dist(p, points[k - 1]) > .4]
        verts, codes = [pts[0]], [Outline.MOVETO]
        for a, b, c in zip(pts, pts[1:], pts[2:]):
            la, lc = math.dist(a, b), math.dist(b, c)
            r = min(radius, la / 2, lc / 2)
            verts += [tuple(b[d] + (a[d] - b[d]) * r / la for d in (0, 1)), b,
                      tuple(b[d] + (c[d] - b[d]) * r / lc for d in (0, 1))]
            codes += [Outline.LINETO, Outline.CURVE3, Outline.CURVE3]
        self.ax.add_patch(PathPatch(Outline(verts + [pts[-1]], codes + [Outline.LINETO]), facecolor="none",
                                    edgecolor=color, lw=width * PT, capstyle="round", joinstyle="round", zorder=layer))
        self.solids += [(min(a[0], b[0]) - width / 2, min(a[1], b[1]) - width / 2,
                         max(a[0], b[0]) + width / 2, max(a[1], b[1]) + width / 2) for a, b in zip(pts, pts[1:])]

    def dot(self, xy, r, color, ring=PAPER, halo=5.5):
        if halo:
            self.ax.add_patch(Circle(xy, r + halo, facecolor=ring, edgecolor="none", zorder=7))
        self.ax.add_patch(Circle(xy, r, facecolor=color, edgecolor="none", zorder=8))
        self.solids.append((xy[0] - r, xy[1] - r, xy[0] + r, xy[1] + r))

    def rule(self, x0, x1, y, color=HAIR, width=2.6, dash=(11, 11)):
        self.ax.plot([x0, x1], [y, y], color=color, lw=width * PT, zorder=1, solid_capstyle="butt",
                     dash_capstyle="butt", dashes=[d * PT for d in dash] if dash else (None, None))
        self.rules.append((x0, y - width / 2, x1, y + width / 2))


# ---------------------------------------------------------------- figure
LEFT, RIGHT = 108, 2292
TOP, FLOOR = 278, 976                                        # the chart: band top, band bottom
Y139, SCALE = 338, 424                                       # y of the first reference, px per natural-log unit
X0, X1 = LEFT, RIGHT - 44


def ordinal(i):
    return i + 9 * max(0, i - 700)                           # ideas 701-731 are drawn 10x wider


def X(i):
    return X0 + (X1 - X0) * (ordinal(i) - 1) / (ordinal(731) - 1)


def Y(size):
    return Y139 + SCALE * math.log(139000 / size)


def stairs(rows, hold_to=None):
    assert min(r[2] for r in rows) >= 94 and all(a[1] > b[1] for a, b in zip(rows, rows[1:]))
    pts = [(X(rows[0][0]), Y(rows[0][1]))]
    for a, b in zip(rows, rows[1:]):
        pts += [(X(b[0]), Y(a[1])), (X(b[0]), Y(b[1]))]
    return pts + ([(X(hold_to), pts[-1][1])] if hold_to else [])


def render():
    s = Sheet()
    kb = lambda rows, idea, digits=1: f"{next(n for i, n, _ in rows if i == idea) / 1000:.{digits}f} kB"
    hero = kb(COPILOT, 731)

    # Header
    s.text(LEFT, 166, [("Cifaraki", GREEN, True), (" · Idea Descent", INK, True)], size=BIG)
    s.text(RIGHT, 166, "github.com/anadim/cifaraki", MIST, align="right")
    s.text(LEFT, 232, "731 ideas to shrink a 94% CIFAR-10 classifier  ·  code + weights (.tar.gz), log scale  ·  Jun–Dec 2026", SLATE)

    # Ideas 701-731
    edge = X(700.5)
    s.ax.add_patch(FancyBboxPatch((edge, TOP), RIGHT - edge, FLOOR - TOP, boxstyle="round,pad=0,rounding_size=14",
                                  facecolor=BAND, edgecolor="none", zorder=0))
    s.card = (edge, TOP, RIGHT, FLOOR)

    # Things of known size
    for size, label in ((139000, "139 kB · LilNetX paper (weights only)"), (60000, "60 kB · 60k raw CIFAR-10 labels"),
                        (IMAGES_12, "36.9 kB · 12 raw CIFAR-10 images")):
        y = Y(size)
        s.rule(LEFT, RIGHT if size == IMAGES_12 else edge, y)
        s.text(X(470) - 36, y - 19, label, MIST, align="right")

    # Trajectories
    july = stairs(CLAUDE_JULY[2:])
    x, top, solid = july[0][0], TOP, TOP + 118
    n = 40
    for k in range(n):                                       # arrives from 12 MB, far above the page
        a, b = top + (solid - top) * k / n, top + (solid - top) * (k + 1) / n
        s.ax.plot([x, x], [a, b + 1.5], color=blend(PAPER, BLUE, ((k + .5) / n) ** 1.3), lw=11 * PT,
                  solid_capstyle="butt", snap=False, zorder=2)
    s.trail([(x, solid)] + july, BLUE, 11, 2)
    s.solids.append((x - 5.5, top, x + 5.5, solid))
    s.trail(stairs(CLAUDE_JUNE), BLUE, 11, 2)
    red = stairs(CODEX, HOLD_TO)
    s.trail(red, RED, 13, 4)
    s.trail([red[-1], (X(705), red[-1][1])] + stairs(COPILOT), GREEN, 15, 5)
    at = lambda rows, idea: (X(idea), Y(next(n for i, n, _ in rows if i == idea)))
    s.dot(at(CLAUDE_JUNE, 101), 14, BLUE)
    s.dot(at(CLAUDE_JULY, 509), 14, BLUE)
    for i in (26, 41, 144, 561):
        s.dot(at(CODEX, i), 12, RED)
    s.dot(at(COPILOT, 705), 14, GREEN, halo=0)               # one unbroken line from red into green
    s.dot(at(COPILOT, 719), 13, GREEN, BAND)
    s.dot(at(COPILOT, 731), 21, GREEN, halo=0)

    # Sizes on the curves
    s.text(X(28) + 24, Y(CLAUDE_JUNE[0][1]) + 44, "≈137 kB", BLUE)
    s.text(X(470) + 24, Y(139000) + 50, "12 MB", BLUE)
    s.text(X(144) + 20, Y(49949) - 20, kb(CODEX, 144, 0), RED)
    s.text(X(561) + 6, Y(44684) - 24, kb(CODEX, 561), RED)

    # The result: the scores are set exactly as wide as the number they belong to
    box = s.text(X1, Y(43201) - 46, hero, GREEN, BIG, True, "right")
    for k, (value, label) in enumerate((("94.35%", "official test"), ("93.87%", "1-crop"), ("87.60%", "CIFAR-10.1"),
                                        ("35.3 kB", "standalone C99"))):
        s.text(box[0], 418 + 54 * k, [(value, INK, True), ("  " + label, SLATE, False)])

    # Axis
    for i in (1, 200, 400, 600):
        s.text(LEFT if i == 1 else X(i), 1023, f"Idea {i}" if i == 1 else str(i), MIST, align="left" if i == 1 else "center")
    s.text(edge + 14, 1023, "701", MIST)
    s.text((edge + 14 + X1) / 2, 1023, "drawn 10× wider", MIST, align="center")
    s.text(X1, 1023, "731", MIST, align="right")

    # Captions, one column per chapter, evenly spaced
    head = lambda value, color: [(value, color, True)]
    row = lambda value, how: [(value, INK, True), ("  " + how, SLATE, False)]
    note = lambda value: [(value, SLATE, False)]
    columns = (
        [head("Codex · Jun", RED), row(kb(CODEX, 26, 0), "4-bit QAT + bias fold"),
         row(kb(CODEX, 41, 0), "wider sparse net"), row(kb(CODEX, 144, 0), "98% sparse ResNet")],
        [head("Claude Code · Jun, Jul", BLUE), row("≈137 → " + kb(CLAUDE_JUNE, 101), "3-bit CNN"),
         row("12 MB → " + kb(CLAUDE_JULY, 509), "ResNet-9"), note("with an ImageNet teacher")],
        [head(kb(CODEX, 561) + " · Aug", RED), note("channel reorder + scales"),
         head(f"{HOLD_TO - CODEX[-1][0]}-idea plateau · Sep–Oct", INK), note("sparse index wall ~6.1 b/nz")],
        [head("GitHub Copilot · Dec", GREEN), row(kb(COPILOT, 705), "causal range coder"),
         row("37.1 → " + kb(COPILOT, 729), "dense tiniest"), note("97.5k weights, 0 index bits")],
    )
    widths = [max(s.width(runs) for runs in lines) for lines in columns]
    gutter, x = (RIGHT - LEFT - sum(widths)) / (len(columns) - 1), LEFT
    for width, lines in zip(widths, columns):
        for k, runs in enumerate(lines):
            s.text(x, 1108 + 52 * k, runs)
        x += width + gutter

    assert len(s.sizes) <= 2, s.sizes
    faults = s.audit()
    crossed = s.crossings()
    assert not faults and not crossed, (faults, crossed)
    print(f"font sizes {sorted(s.sizes)} · {len(s.labels)} labels · 0 collisions · 0 crossed pixels · gutter {gutter:.0f} px")

    stem = OUT / "cifaraki_idea_descent_v8"
    meta = {"Title": "Cifaraki: Idea Descent to 34.5 kB", "Description":
            "Size of the smallest CIFAR-10 classifier with at least 94% official test accuracy, code and weights, after each "
            "of 731 ideas from June to December 2026. Codex reached 44.7 kB with Claude Code in August; that best held for "
            "143 ideas, through idea 704. GitHub Copilot reached 34.5 kB: 94.35% with 10 views, 93.87% with one, 87.60% on "
            "CIFAR-10.1. The June 137 kB size is a rounded estimate. The July 44.2 kB model used an ImageNet teacher. "
            "Ideas after 700 use 10 times the horizontal scale. Python and PyTorch are not counted."}
    info = PngInfo()
    for key, value in meta.items():
        info.add_text(key, value)
    image = s.pixels()
    image.save(stem.with_suffix(".png"), dpi=(DPI, DPI), pnginfo=info, optimize=True)
    image.resize((600, 338), Image.Resampling.LANCZOS).save(OUT / "cifaraki_idea_descent_v8_phone.png", optimize=True)
    s.fig.savefig(stem.with_suffix(".svg"), facecolor=PAPER, metadata={**meta, "Date": None})
    plt.close(s.fig)
    print(f"{stem.with_suffix('.png').stat().st_size:,} bytes")


if __name__ == "__main__":
    render()
