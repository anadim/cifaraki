"""Render three tool-specific paths. Run: python3 -B make_public_figure_v6.py.

The 731 compression records start on June 6. Dates for parallel June teams
are interleaved from local/relative clocks. A record is not a new test query.
The last 25 ordinals and their official test scores follow the supplied
Dec 27–28 campaign results; sizes match the preserved inference archives.
Only matplotlib and its Pillow dependency are required. No datasets are read.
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
# evaluation. It spans late August refinements and the September–October work.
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
# The separate 41,719 B recoding of the ImageNet-teacher model is not
# included on this CIFAR-10-only path. Its ordinal (706) is still counted.
COPILOT = [
    (705, 43201, 94.17), (719, 37146, 94.06), (729, 36770, 94.18), (731, 34537, 94.35),
]
FOOTER = ("Official CIFAR-10 test ≥94% · 34.5 kB: 94.35% (10 views), 93.87% (1 view), "
          "87.60% on CIFAR-10.1 · Python/PyTorch excluded")

W, H, DPI = 2400, 1350, 300
PT = 72 / DPI
PAPER, INK, SLATE = "#FAF9F6", "#14222A", "#4D5E66"
RED, BLUE, GREEN = "#C8361B", "#2E669E", "#0F7B6C"
GRID, LEADER = "#DCE1DF", "#8D9AA0"
FONTS = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in FONTS)
mpl.rcParams.update({"font.family": FONT, "text.hinting": "none", "path.simplify": False,
                     "svg.fonttype": "path", "svg.hashsalt": "cifar10-three-paths-v6"})


def render():
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=PAPER)
    left, right, top, bottom = 245, 2290, 282, 1163

    def ordinal(i):
        return i + 9 * max(0, i - 700)

    chart = fig.add_axes([left / W, 1 - bottom / H, (right - left) / W, (bottom - top) / H])
    chart.set(xlim=(1, ordinal(731)), ylim=(28, 250), yscale="log")
    chart.set_axis_off()
    page = fig.add_axes([0, 0, 1, 1], frameon=False, xlim=(0, W), ylim=(H, 0))
    page.set_axis_off()
    texts = []

    def text(x, y, value, size=44, color=INK, bold=False, align="left", halo=False):
        item = page.text(x, y, value, ha=align, va="center", fontsize=size * PT, color=color,
                         fontweight=700 if bold else 400, zorder=10,
                         bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 1} if halo else None)
        texts.append(item)
        return item

    def stroke(points, color=LEADER, width=2.6):
        page.plot(*zip(*points), lw=width * PT, color=color, solid_capstyle="round",
                  solid_joinstyle="round", zorder=3)

    def dot(xy, radius, color, outline=2.5):
        page.add_patch(Circle(xy, radius, edgecolor=PAPER, facecolor=color,
                              lw=outline * PT, zorder=7))

    def trajectory(rows, color, thickness, side, layer, hold_to=None):
        # Keep the facing edges at their exact sizes where two paths meet.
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

    title = text(80, 98, "94% on CIFAR-10 in ", 108, INK, True)
    text(title.get_window_extent(fig.canvas.get_renderer()).x1, 98, "34.5 kB", 108, GREEN, True)
    text(84, 197, "731 ideas with Codex, Claude Code & GitHub Copilot · complete code + weights (.tar.gz)", 46, SLATE)
    text(84, 286, "kB (log scale)", 42, SLATE)
    for tick in [30, 40, 50, 70, 100, 200]:
        y = H - chart.transData.transform((1, tick))[1]
        text(left - 34, y, f"{tick} kB", 43, SLATE, align="right")
        chart.axhline(tick, color=GRID, lw=1.7 * PT, zorder=0)
    stroke([(left, bottom), (right, bottom)], "#B0BCBB", 2)
    chart.axvline(700, color="#A7B6B6", lw=2.5 * PT, dashes=[7 * PT, 8 * PT], zorder=1)
    text(2288, 290, "Last 31 ideas · 10× wider", 40, SLATE, align="right")
    for tick in [1, 100, 200, 300, 400, 500, 600, 700, 710, 720, 731]:
        x = chart.transData.transform((ordinal(tick), 40))[0]
        text(x, 1215, "Idea 1" if tick == 1 else str(tick), 44, SLATE, align="center")

    june = trajectory(CLAUDE_JUNE, BLUE, 10, -1, 2)
    blue = trajectory(CLAUDE_JULY, BLUE, 11, -1, 2)
    red = trajectory(CODEX, RED, 13, 1, 4, hold_to=HOLD_TO)
    green = trajectory(COPILOT, GREEN, 15, 0, 5)
    stroke([red[HOLD_TO], (green[705][0], red[HOLD_TO][1]), green[705]], GREEN, 8)
    for i in (22, 28):
        page.add_patch(Circle(june[i], 8.5, edgecolor=BLUE, facecolor=PAPER, lw=4 * PT, zorder=8))
    dot(june[101], 12, BLUE)
    dot(red[26], 9, RED)
    for i in (41, 144):
        dot(red[i], 11.5, RED)
    dot(red[561], 11.5, RED, 0)
    dot(blue[509], 13, BLUE)
    dot(green[705], 14, GREEN, 0)
    dot(green[719], 11, GREEN)
    dot(green[731], 17, GREEN)

    x = blue[468][0]
    page.add_patch(Polygon([(x, top - 15), (x - 17, top + 14), (x + 17, top + 14)],
                           facecolor=BLUE, edgecolor="none", zorder=5))
    text(x - 45, 286, "Claude Code · July", 54, BLUE, True, "right")
    text(x - 45, 345, "from 12 MB → 213 → 97 kB", 43, BLUE, align="right")

    def milestone(x, y, value, technique):
        text(x, y, value, 46, RED, True, halo=True)
        text(x, y + 54, technique, 43, INK, halo=True)

    text(387, 436, "Codex", 54, RED, True)
    text(387, 496, "100 kB · 4-bit QAT + bias fold", 43, INK)
    x, y = red[26]
    stroke([(402, 539), (x + 18, y - 17)])
    milestone(249, 1009, "81 kB", "wider sparse net")
    x, y = red[41]
    stroke([(x, y + 19), (x, 923), (303, 966)])
    x, y = june[101]
    stroke([(x, y + 19), (x, 927), (569, 1013)])
    text(595, 1020, "Claude Code · June", 43, BLUE, True, halo=True)
    text(595, 1074, "≈137 → 63.5 kB · 3-bit CNN", 40, INK, halo=True)
    milestone(628, 713, "50 kB", "98% sparse ResNet")
    x, y = red[144]
    stroke([(661, 818), (x + 13, y - 17)])
    x, y = red[561]
    milestone(x - 59, 741, "44.7 kB", "Codex + Claude")
    stroke([(1344, 837), (1344, 924), (x - 13, y - 19)])
    text(1514, 900, f"{HOLD_TO - CODEX[-1][0]}-idea plateau", 36, "#64747B", align="center")
    x, y = blue[509]
    text(1632, 1071, "44.2 kB · ImageNet teacher", 40, BLUE, True, "right", True)
    stroke([(x, y + 20), (x, 1029)])

    text(2290, 470, "34.5 kB", 82, GREEN, True, "right")
    text(2290, 550, "entropy QAT · 94.35% test", 43, INK, align="right")
    x, y = green[731]
    stroke([(x, 612), (2335, 657), (2335, y - 46), (x + 17, y - 15)])
    text(1750, 724, "GitHub Copilot", 54, GREEN, True, halo=True)
    text(1750, 786, "43.2 kB · range coding", 43, INK, halo=True)
    x, y = green[705]
    stroke([(x, 836), (x, y - 38)])
    text(W / 2, 1301, FOOTER, 38, SLATE, align="center")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in texts]
    for j, box in enumerate(boxes):
        if box.x0 < 12 or box.x1 > W - 12:
            print("Check margin:", texts[j].get_text())
        for k, other in enumerate(boxes[:j]):
            if (min(box.x1, other.x1) - max(box.x0, other.x0) > 2 and
                    min(box.y1, other.y1) - max(box.y0, other.y0) > 2):
                print("Close labels:", texts[k].get_text(), texts[j].get_text())
    stem = OUT / "cifar10_idea_descent_v6"
    meta = {"Title": "94% on CIFAR-10 in 34.5 kB", "Description": FOOTER +
            ". The two open blue markers are rounded June sizes. The separate July 44.2 kB model used an ImageNet teacher. Codex and Claude Code jointly produced the 44,684-byte package. That best on the red path held for 143 more ideas, through idea 704. The CIFAR-10-only Copilot path starts at 705. Ideas after 700 use 10 times the horizontal scale."}
    png_info = PngInfo()
    for k, value in meta.items():
        png_info.add_text(k, value)
    image = Image.frombuffer("RGBA", (W, H), fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1).convert("RGB")
    image.save(stem.with_suffix(".png"), dpi=(DPI, DPI), pnginfo=png_info, optimize=True)
    image.resize((600, 338), Image.Resampling.LANCZOS).save(OUT / "cifar10_idea_descent_v6_phone.png")
    fig.savefig(stem.with_suffix(".svg"), facecolor=PAPER, metadata={**meta, "Date": None})
    plt.close(fig)
    print(f"{stem.with_suffix('.png').stat().st_size:,} bytes")


if __name__ == "__main__":
    render()
