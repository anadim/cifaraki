"""Render detailed Cifaraki Idea Descent figure (v7). Run: python3 -B make_public_figure_v7.py.

731 compression ideas (Jun 6 – Dec 28, 2026) across Codex, Claude Code, and GitHub Copilot.
Every point on the trajectory meets or exceeds 94% on official CIFAR-10 test.
"""
from pathlib import Path
import os
import sys

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(OUT / ".mplconfig")
os.environ["XDG_CACHE_HOME"] = str(OUT / ".cache")
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Circle, Polygon
from matplotlib.transforms import ScaledTranslation
from PIL import Image
from PIL.PngImagePlugin import PngInfo


CODEX = [
    (26, 99972, 94.06), (41, 81266, 94.06), (58, 80456, 94.25),
    (60, 77003, 94.25), (67, 73009, 94.10), (102, 72885, 94.05), (108, 70074, 94.05),
    (144, 49949, 94.09), (429, 46930, 94.06), (441, 45228, 94.02),
    (561, 44684, 94.17),
]
HOLD_TO = 704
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
FOOTER = ("Official CIFAR-10 test ≥94% (~94% human baseline) · 34.5 kB: 94.35% (10-crop), "
          "93.87% (1-crop), 87.60% CIFAR-10.1 · 35.3 kB C99 · github.com/anadim/cifaraki")

W, H, DPI = 2400, 1350, 300
PT = 72 / DPI
PAPER, INK, SLATE = "#FAF9F6", "#14222A", "#4D5E66"
RED, BLUE, GREEN = "#C8361B", "#2E669E", "#0F7B6C"
GRID, LEADER, REF = "#E2E6E4", "#8D9AA0", "#7B8C94"
FONTS = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in FONTS)
mpl.rcParams.update({"font.family": FONT, "text.hinting": "none", "path.simplify": False,
                     "svg.fonttype": "path", "svg.hashsalt": "cifaraki-idea-descent-v7"})


def render():
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=PAPER)
    left, right, top, bottom = 235, 2305, 286, 1166

    def ordinal(i):
        return i + 9 * max(0, i - 700)

    chart = fig.add_axes([left / W, 1 - bottom / H, (right - left) / W, (bottom - top) / H])
    chart.set(xlim=(1, ordinal(731)), ylim=(27, 255), yscale="log")
    chart.set_axis_off()
    page = fig.add_axes([0, 0, 1, 1], frameon=False, xlim=(0, W), ylim=(H, 0))
    page.set_axis_off()
    texts = []

    def text(x, y, value, size=44, color=INK, bold=False, align="left", halo=False):
        item = page.text(x, y, value, ha=align, va="center", fontsize=size * PT, color=color,
                         fontweight=700 if bold else 400, zorder=10,
                         bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 1.2} if halo else None)
        texts.append(item)
        return item

    def stroke(points, color=LEADER, width=2.6):
        page.plot(*zip(*points), lw=width * PT, color=color, solid_capstyle="round",
                  solid_joinstyle="round", zorder=3)

    def dot(xy, radius, color, outline=2.5):
        page.add_patch(Circle(xy, radius, edgecolor=PAPER, facecolor=color,
                              lw=outline * PT, zorder=7))

    def y_of(kb):
        return H - chart.transData.transform((1, kb))[1]

    def x_of(i):
        return chart.transData.transform((ordinal(i), 40))[0]

    def trajectory(rows, color, thickness, side, layer, hold_to=None):
        offset = ScaledTranslation(0, side * thickness / (2 * DPI), fig.dpi_scale_trans)
        transform = chart.transData + offset
        x, sizes, scores = zip(*rows)
        assert min(scores) >= 94 and all(a > b for a, b in zip(sizes, sizes[1:]))
        if hold_to is not None:
            assert hold_to > x[-1]
            x, sizes = (*x, hold_to), (*sizes, sizes[-1])
        chart.step([ordinal(i) for i in x], [n / 1000 for n in sizes], where="post", color=color, lw=thickness * PT,
                   solid_capstyle="round", solid_joinstyle="round", transform=transform,
                   zorder=layer)
        points = {i: transform.transform((ordinal(i), n / 1000)) for i, n in zip(x, sizes)}
        return {i: (u, H - v) for i, (u, v) in points.items()}

    # Header
    t1 = text(80, 96, "Cifaraki", 104, GREEN, True)
    x1 = t1.get_window_extent(fig.canvas.get_renderer()).x1
    t2 = text(x1, 96, " · Idea Descent to ", 104, INK, True)
    x2 = t2.get_window_extent(fig.canvas.get_renderer()).x1
    text(x2, 96, "34.5 kB", 104, GREEN, True)
    text(84, 192, "731 logged ideas (Jun–Dec 2026) · Codex, Claude Code & GitHub Copilot · code + weights (.tar.gz)", 43, SLATE)
    text(84, 286, "kB (log)", 38, SLATE)

    # Grid ticks
    for tick in [30, 40, 50, 70, 100, 200]:
        y = y_of(tick)
        text(left - 30, y, f"{tick} kB", 40, SLATE, align="right")
        chart.axhline(tick, color=GRID, lw=1.6 * PT, zorder=0)

    # Meaningful scale reference hairlines placed in guaranteed open whitespace
    for kb, label, lx, align, col, dy in [
        (139.0, "139 kB · LilNetX (weights only)", 1220, "left", REF, -22),
        (60.0,  "60 kB · all 60k raw CIFAR-10 labels", 1165, "right", REF, -22),
        (36.864, "36.9 kB · 12 raw CIFAR-10 images", left + 16, "left", GREEN, 24),
    ]:
        chart.axhline(kb, color=col, lw=2.0 * PT, dashes=[6 * PT, 7 * PT], alpha=0.55 if col == GREEN else 0.45, zorder=1)
        text(lx, y_of(kb) + dy, label, 33, col, bold=(col == GREEN), align=align, halo=True)

    # Axis spine + 10x zoom divider
    stroke([(left, bottom), (right, bottom)], "#B0BCBB", 2)
    chart.axvline(700, color="#A7B6B6", lw=2.4 * PT, dashes=[7 * PT, 8 * PT], zorder=1)
    text(right - 4, 290, "Last 31 ideas · 10× wider", 38, SLATE, align="right", halo=True)
    for tick in [1, 100, 200, 300, 400, 500, 600, 700, 710, 720, 731]:
        text(x_of(tick), 1216, "Idea 1" if tick == 1 else str(tick), 40, SLATE, align="center")

    # Trajectories
    june = trajectory(CLAUDE_JUNE, BLUE, 10, -1, 2)
    blue = trajectory(CLAUDE_JULY, BLUE, 11, -1, 2)
    red = trajectory(CODEX, RED, 13, 1, 4, hold_to=HOLD_TO)
    green = trajectory(COPILOT, GREEN, 15, 0, 5)
    stroke([red[HOLD_TO], (green[705][0], red[HOLD_TO][1]), green[705]], GREEN, 8)

    for i in (22, 28):
        page.add_patch(Circle(june[i], 8.5, edgecolor=BLUE, facecolor=PAPER, lw=4 * PT, zorder=8))
    dot(june[101], 11.5, BLUE)
    dot(red[26], 9, RED)
    for i in (41, 144):
        dot(red[i], 11, RED)
    dot(red[561], 11, RED, 0)
    dot(blue[509], 12.5, BLUE)
    dot(green[705], 13, GREEN, 0)
    dot(green[719], 11, GREEN)
    dot(green[729], 10, GREEN)
    dot(green[731], 17, GREEN)

    # July Claude Code arrow from 12 MB
    x = blue[468][0]
    page.add_patch(Polygon([(x, top - 15), (x - 16, top + 13), (x + 16, top + 13)],
                           facecolor=BLUE, edgecolor="none", zorder=5))
    text(x - 40, 288, "Claude Code · Jul", 48, BLUE, True, "right", halo=True)
    text(x - 40, 342, "12 MB → 213 → 97 kB (ResNet-9)", 38, BLUE, align="right", halo=True)

    def milestone(mx, my, value, technique, col=RED, align="left"):
        text(mx, my, value, 42, col, True, align=align, halo=True)
        text(mx, my + 48, technique, 37, INK, align=align, halo=True)

    # Codex June milestones
    text(390, 444, "Codex · Jun", 48, RED, True, halo=True)
    text(390, 498, "100 kB · 4-bit QAT + bias fold", 38, INK, halo=True)
    x, y = red[26]
    stroke([(402, 536), (x + 16, y - 16)])

    milestone(250, 932, "81 kB", "wider sparse net")
    x, y = red[41]
    stroke([(x, y + 18), (x, 882), (295, 906)])

    # Claude Code June
    x, y = june[101]
    stroke([(x, y + 18), (x, 936), (620, 968)])
    text(642, 956, "Claude Code · Jun", 40, BLUE, True, halo=True)
    text(642, 1002, "≈137 → 63.5 kB · 3-bit CNN", 35, INK, halo=True)

    # 50 kB sparse ResNet
    milestone(620, 668, "50 kB", "98% sparse ResNet")
    x, y = red[144]
    stroke([(650, 756), (x + 12, y - 16)])

    # Aug 44.7 kB + Sep-Oct plateau explanation (cleanly clear of July blue drop & x=700 divider)
    x, y = red[561]
    milestone(1300, 650, "44.7 kB · Aug", "channel reorder + scales")
    stroke([(x, 738), (x, y - 18)])
    text(1538, 896, "143-idea plateau (Sep–Oct)", 31, SLATE, True, align="center", halo=True)
    text(1538, 934, "sparse index wall (~6.1 b/nz)", 29, SLATE, align="center", halo=True)

    # July 44.2 kB ImageNet-teacher finish
    x, y = blue[509]
    text(1615, 1106, "44.2 kB · Jul (ImageNet teacher)", 35, BLUE, True, "right", True)
    stroke([(x, y + 18), (x, 1068)])

    # Dec GitHub Copilot zoom (all 3 big steps — zero overlap!)
    x, y = green[705]
    text(1772, 704, "GitHub Copilot · Dec", 46, GREEN, True, halo=True)
    text(1772, 756, "43.2 kB · causal range coder", 35, INK, halo=True)
    stroke([(x, 800), (x, y - 30)])

    x, y = green[719]
    milestone(2025, 1094, "37.1 → 36.8 kB", "dense 97.5k tiniest (0 index bits)", col=GREEN, align="center")
    stroke([(x, y + 16), (x, 1054)])

    # Final 34.5 kB flagship
    text(right - 4, 424, "34.5 kB", 78, GREEN, True, "right", halo=True)
    text(right - 4, 496, "scale polish + rANS · 94.35% test", 37, INK, align="right", halo=True)
    text(right - 4, 544, "(35.3 kB standalone C99 · 0/10k diffs)", 33, SLATE, align="right", halo=True)
    x, y = green[731]
    stroke([(x, 592), (2342, 632), (2342, y - 42), (x + 17, y - 14)])

    text(W / 2, 1300, FOOTER, 31, SLATE, align="center")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in texts]
    collisions = []
    for j, box in enumerate(boxes):
        if box.x0 < 10 or box.x1 > W - 10:
            print("MARGIN:", texts[j].get_text())
        for k, other in enumerate(boxes[:j]):
            if (min(box.x1, other.x1) - max(box.x0, other.x0) > 2 and
                    min(box.y1, other.y1) - max(box.y0, other.y0) > 2):
                collisions.append((texts[k].get_text(), texts[j].get_text()))
                print("COLLISION:", texts[k].get_text(), "vs", texts[j].get_text())
    if not collisions:
        print("ZERO LABEL COLLISIONS!")

    stem = OUT / "cifaraki_idea_descent_v7"
    meta = {"Title": "Cifaraki — Idea Descent to 34.5 kB", "Description": FOOTER}
    png_info = PngInfo()
    for k, value in meta.items():
        png_info.add_text(k, value)
    image = Image.frombuffer("RGBA", (W, H), fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1).convert("RGB")
    image.save(stem.with_suffix(".png"), dpi=(DPI, DPI), pnginfo=png_info, optimize=True)
    fig.savefig(stem.with_suffix(".svg"), facecolor=PAPER, metadata={**meta, "Date": None})
    plt.close(fig)
    print(f"Wrote {stem.with_suffix('.png')} ({stem.with_suffix('.png').stat().st_size:,} B)")


if __name__ == "__main__":
    render()
