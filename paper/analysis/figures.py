import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import AXIS, COLORS, GRID, INK, INK2, MUTED, NAMES, SCHOLAR_SERIES, SERIES, SURFACE, ULT

HERE = Path(__file__).resolve().parent
data = json.load(open(HERE / "numbers.json"))
MARKERS = {"keenable-realtime": "o", "exa": "s", "perplexity": "^", "parallel": "D", "google": "v", "chatgpt-search": "P",
           "claude-search": "X", "epochal": "h", "ultimate": "o"}
FIELD = "#bab9b1"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "TeX Gyre Termes", "Liberation Serif"],
    "font.size": 8.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.5, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.titlesize": 9,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "lines.linewidth": 1.0, "lines.markersize": 3.2,
    "pdf.fonttype": 42,
})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, pad=2)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def label_ends(ax, ends, x, gap, dx, floor):
    ends.sort(key=lambda t: -t[0])
    pos = []
    for y, _label, _color in ends:
        pos.append(min(y, pos[-1] - gap) if pos else y)
    pos[-1] = max(pos[-1], floor)
    for i in range(len(pos) - 2, -1, -1):
        pos[i] = max(pos[i], pos[i + 1] + gap)
    for (y, label, color), p in zip(ends, pos, strict=True):
        ax.annotate(label, xy=(x, y), xytext=(x + dx, p), fontsize=8.5, color=color, va="center", ha="left",
                    annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.4, "shrinkA": 0, "shrinkB": 1}
                    if abs(p - y) > gap * 0.15 else None)


W, H = 3.3, 2.3
buckets = ["title", "body", "clue", "tot"]
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0.38 / W, 0.45 / H, 1.95 / W, 1.6 / H])
sch = data["scholar"]
for i, e in enumerate(sorted(set(sch) - set(SCHOLAR_SERIES) - {ULT})):
    ax.plot([x + (i % 7 - 3) * 0.035 for x in range(4)], [sch[e][b]["recall"] for b in buckets], "o", ms=2.2, color=FIELD, mew=0, zorder=1)
ends = []
for j, e in enumerate([ULT, *SCHOLAR_SERIES]):
    xs = [x + (j - len(SCHOLAR_SERIES) / 2) * 0.035 for x in range(4)]
    ys = [sch[e][b]["recall"] for b in buckets]
    for x, b in zip(xs, buckets, strict=True):
        ax.plot([x, x], sch[e][b]["ci"], color=COLORS[e], lw=0.8, alpha=0.6, solid_capstyle="butt", zorder=2)
    ax.plot(xs, ys, "--" if e == ULT else "-", color=COLORS[e], marker=MARKERS[e], ms=3.2, mec=SURFACE, mew=0.4,
            lw=0.9 if e == ULT else 1.0, zorder=3)
    ends.append((ys[-1], "pooled ceiling" if e == ULT else NAMES[e], MUTED if e == ULT else INK))
label_ends(ax, ends, 3.1, 0.083, 0.1, 0.05)
ax.set_xticks(range(4), ["title", "body\nkeyword", "body\nquestion", "tip of\ntongue"])
ax.set_xlim(-0.2, 3.15)
ax.set_ylim(0, 1.0)
ax.set_yticks([0, .25, .5, .75, 1], ["0", ".25", ".50", ".75", "1"])
ax.set_ylabel("recall@10", labelpad=2)
ax.set_title("Scholar query types", loc="left", x=-0.12)
clean(ax)
fig.savefig(HERE.parent / "fig_scholar.pdf", metadata={"CreationDate": None})

wk = data["weekly"]
weeks = wk["weeks"]
HW = 2.18
fig = plt.figure(figsize=(W, HW))
ax = fig.add_axes([0.38 / W, 0.33 / HW, 1.9 / W, 1.6 / HW])
ends, lows = [], []
for e in SERIES:
    pts = [(j, 100 * wk["shares"][k][e], [100 * v for v in wk["ci"][k][e]]) for j, k in enumerate(weeks) if e in wk["shares"][k]]
    xs, ys, cis = zip(*pts, strict=True)
    lows += [lo for lo, _ in cis]
    ax.fill_between(xs, [lo for lo, _ in cis], [hi for _, hi in cis], color=COLORS[e], alpha=0.16, lw=0, zorder=2)
    ax.plot(xs, ys, "-", color=COLORS[e], lw=1.3, zorder=3)
    ax.plot(xs[-1], ys[-1], MARKERS[e], color=COLORS[e], ms=4, mec=SURFACE, mew=0.5, zorder=4)
    ends.append((ys[-1], NAMES[e], INK))
floor = 5 * int(min(lows) // 5)
label_ends(ax, ends, len(weeks) - 1 + 0.12, 3.6, 0.4, floor + 3)
ticks = list(range(0, len(weeks), 4))
ax.set_xticks(ticks, [datetime.strptime(weeks[j] + "-1", "%G-W%V-%u").strftime("%-d %b") for j in ticks])
ax.set_xticks(range(len(weeks)), minor=True)
ax.set_xlim(-0.15, len(weeks) - 1 + 0.15)
ax.set_ylim(floor, 90)
ax.set_yticks(range(floor + (10 - floor % 10) % 10, 91, 10))
ax.set_xlabel("week starting", labelpad=2)
ax.set_title("Overall share, %", loc="left", x=-0.14)
clean(ax)
ax.tick_params(axis="x", which="minor", length=2, color=AXIS)
fig.savefig(HERE.parent / "fig_weekly.pdf", metadata={"CreationDate": None})
print("wrote fig_scholar.pdf and fig_weekly.pdf; weeks", weeks[0], weeks[-1])
