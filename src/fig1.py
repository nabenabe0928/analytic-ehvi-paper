r"""ICML Figure 1 — EHVI box decomposition, ReLU small multiples, qEHVI map.

Run: python fig1_combined_v10.py
Output: assets/conceptual.pdf
Figure-level positions are in inches; axes contents use data units.
"""

import math
from pathlib import Path
import shutil
import subprocess

import matplotlib as mpl


mpl.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import FancyBboxPatch
from matplotlib.patches import PathPatch
from matplotlib.patches import Polygon
from matplotlib.patches import Rectangle
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt


TOP_COMPRESSION = 0.12
W, H = 6.75, 3.38 - TOP_COMPRESSION


# Preserve the original TeX/Times workflow when available. Use STIX
# mathtext as a portable fallback on machines without a complete TeX install.
def tex_available():
    if not all(shutil.which(tool) for tool in ("latex", "kpsewhich")):
        return False
    return all(
        subprocess.run(["kpsewhich", name], capture_output=True).returncode == 0
        for name in ("amsmath.sty", "type1cm.sty", "type1ec.sty")
    )


USE_TEX = tex_available()
FONT = (
    "Times New Roman"
    if any(f.name == "Times New Roman" for f in font_manager.fontManager.ttflist)
    else "STIXGeneral"
)
mpl.rcParams.update(
    {
        "font.family": FONT,
        "mathtext.fontset": "stix",
        "text.usetex": USE_TEX,
        "text.latex.preamble": r"\usepackage{amsmath}",
        "font.size": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "hatch.linewidth": 0.50,
    }
)
fig, axes = plt.subplots(2, 3, figsize=(W, H), dpi=180)
axes[1, 0].remove()

INK, MUTED, SUBTLE = "#0F172A", "#475569", "#94A3B8"
SPINE_DARK, SPINE_LIGHT = MUTED, "#CBD5E1"
HATCH_BG, HATCH_LINE, WHITE = "#F8FAFC", "#DCE3EC", "#FFFFFF"
TEAL, TEAL_FILL = "#0F766E", "#CCFBF1"
NON_DOMINATED_FILL = "#E4F3EF"
BLUE, BLUE_FILL = "#1D4ED8", "#DBEAFE"
ORANGE, ORANGE_FILL = "#C2410C", "#FFEDD5"
# Objective colors stay distinct from BLUE/ORANGE, which encode the +/- signs on the left.
VIOLET, VIOLET_FILL, VIOLET_SOFT, VIOLET_BAR = "#7E22CE", "#F3E8FF", "#FAF5FF", "#C084FC"
OLIVE, OLIVE_FILL, OLIVE_SOFT, OLIVE_BAR = "#4D7C0F", "#ECFCCB", "#F7FEE7", "#A3E635"
DASH = (0, (3, 2.5))

SELECTED_PATTERN = (1, 2)
# Recover horizontal room from the gap between the objective panels.
# The rightmost edge, panel widths, and overall figure size stay unchanged.
OBJECTIVE_GAP = 0.30
LEFT_GAIN = 0.56 - OBJECTIVE_GAP
# Actual drawing edges shared by the upper data box, equation frame, and
# lower decomposition rectangle. Do not align the padded Axes bbox instead.
LEFT_X = 0.22
LEFT_W = 2.09 + LEFT_GAIN
LEFT_R = LEFT_X + LEFT_W
S = 1.84
OBJECTIVE_2_X = 5.17
OBJECTIVE_1_X = OBJECTIVE_2_X - S - OBJECTIVE_GAP
OBJECTIVES = [
    (OBJECTIVE_1_X, VIOLET, VIOLET_FILL, VIOLET_SOFT),
    (OBJECTIVE_2_X, OLIVE, OLIVE_FILL, OLIVE_SOFT),
]
top_y, top_h = 1.56, 1.04
bot_y, bot_h = 0.27, 0.82
top_xlim, top_ylim = (-1.11, 0.16), (-1.11, 0.24)
bot_xlim, bot_ylim = (-0.27, 1.40), (-0.22, 0.97)


def xy(x, y):
    return x / W, y / H


def ft(x, y, text, *, ha="center", va="center", **kwargs):
    return fig.text(*xy(x, y), text, ha=ha, va=va, **kwargs)


def fig_rect(
    x, y, w, h, *, fc="none", ec="none", lw=0, alpha=1.0, ls="-", hatch=None, rounding=0.0, z=2
):
    style = dict(
        transform=fig.transFigure,
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        alpha=alpha,
        linestyle=ls,
        hatch=hatch,
        zorder=z,
    )
    if rounding:
        patch = FancyBboxPatch(
            xy(x, y),
            w / W,
            h / H,
            **style,
            boxstyle=f"round,pad=0,rounding_size={rounding / W}",
            mutation_aspect=W / H,
        )
    else:
        patch = Rectangle(xy(x, y), w / W, h / H, **style)
    fig.add_artist(patch)
    return patch


def fig_circle(x, y, r, *, fc=WHITE, ec="none", lw=0, z=7):
    return fig.add_artist(
        Ellipse(
            xy(x, y),
            2 * r / W,
            2 * r / H,
            transform=fig.transFigure,
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=z,
        )
    )


def fig_line(x0, y0, x1, y1, *, c=SUBTLE, lw=0.55, ls="-", z=1):
    return fig.add_artist(
        Line2D(
            [x0 / W, x1 / W],
            [y0 / H, y1 / H],
            transform=fig.transFigure,
            color=c,
            lw=lw,
            ls=ls,
            zorder=z,
        )
    )


def fig_arrow(start, end, *, c, lw, scale, z=2, style="-|>"):
    return fig.add_artist(
        FancyArrowPatch(
            xy(*start),
            xy(*end),
            transform=fig.transFigure,
            arrowstyle=style,
            color=c,
            lw=lw,
            mutation_scale=scale,
            shrinkA=0,
            shrinkB=0,
            zorder=z,
        )
    )


def text_bg(pad, alpha=None, shape="round"):
    style = dict(boxstyle=f"{shape},pad={pad}", fc=WHITE, ec="none")
    if alpha is not None:
        style["alpha"] = alpha
    return style


def panel_title(
    x, y, title, accent, *, right_edge=None, badge_text=None, badge_bg=None, badge_w=0.44
):
    ft(x, y, title, ha="left", fontsize=8.2, fontweight="bold", color=INK)
    if badge_text and right_edge is not None:
        bx, bh = right_edge - badge_w, 0.165
        fig_rect(bx, y - bh / 2, badge_w, bh, fc=badge_bg, ec=accent, lw=0.70, rounding=0.04)
        ft(bx + badge_w / 2, y, badge_text, fontsize=7.3, color=accent, zorder=3)


def configure_axes(a, x, y, w, h, xlim, ylim, *, frame=True, hatched=False):
    a.set_position([x / W, y / H, w / W, h / H])
    a.set(xlim=xlim, ylim=ylim, aspect="auto", xticks=[], yticks=[])
    a.set_facecolor(WHITE)
    if hatched:
        a.add_patch(
            Rectangle(
                (-3, -3),
                6,
                6,
                facecolor=HATCH_BG,
                edgecolor=HATCH_LINE,
                hatch="////",
                lw=0,
                zorder=0,
            )
        )
    for side, sp in a.spines.items():
        if not frame:
            sp.set_visible(False)
        else:
            dark = side in ("bottom", "left")
            sp.set_color(SPINE_DARK if dark else SPINE_LIGHT)
            sp.set_linewidth(0.85 if dark else 0.65)
    return a


def dashed_axes(a):
    for draw in (a.axhline, a.axvline):
        draw(0, color=SUBTLE, lw=0.75, ls=DASH, zorder=3)


def origin_marker(a, color):
    a.plot(0, 0, "o", ms=4.2, color=color, markeredgecolor=WHITE, markeredgewidth=0.95, zorder=6)


def dimension(lo, hi, edge, offset, text, *, vertical=False):
    """CAD-style dimension: lo/hi along dimension, edge perpendicular to it."""

    def point(u, v):
        return (v, u) if vertical else (u, v)

    sgn = 1.0 if offset > 0 else -1.0
    d = edge + offset
    for u in (lo, hi):
        fig_line(*point(u, edge + 0.016 * sgn), *point(u, d + 0.020 * sgn), c=SUBTLE, lw=0.48)
    fig_arrow(point(lo, d), point(hi, d), c=MUTED, lw=0.63, scale=5.3, style="<->")
    ft(
        *point((lo + hi) / 2, d),
        text,
        fontsize=6.2,
        color=MUTED,
        rotation=90 if vertical else 0,
        zorder=4,
        bbox=text_bg(0.05, shape="square"),
    )


def bezier_branch(x0, y0, x1, y1, color, lw=1.10):
    """Original cubic branch, trimmed to a filled head aligned to its approach."""
    ymid = (y0 + y1) / 2
    p0, p1, p2, p3 = (x0, y0), (x0, ymid), (x1, ymid), (x1, y1)
    tip = (x1, y1 - 0.015)
    head_len, head_half_w = 0.058, 0.033

    def lerp(a, b, t):
        return tuple(u + (v - u) * t for u, v in zip(a, b))

    def partial_curve(t):
        a, b, c = lerp(p0, p1, t), lerp(p1, p2, t), lerp(p2, p3, t)
        d, e = lerp(a, b, t), lerp(b, c, t)
        return p0, a, d, lerp(d, e, t)

    # Find the base of the triangle on the original curve at the prescribed
    # physical distance from the tip. De Casteljau preserves the shaft exactly.
    lo, hi = 0.0, 1.0
    for _ in range(40):
        t = (lo + hi) / 2
        q = partial_curve(t)[-1]
        if math.hypot(tip[0] - q[0], tip[1] - q[1]) > head_len:
            lo = t
        else:
            hi = t
    shaft = partial_curve((lo + hi) / 2)
    bx, by = shaft[-1]
    dx, dy = tip[0] - bx, tip[1] - by
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux
    fig.add_artist(
        PathPatch(
            MplPath([xy(*p) for p in shaft], [MplPath.MOVETO] + [MplPath.CURVE4] * 3),
            transform=fig.transFigure,
            facecolor="none",
            edgecolor=color,
            lw=lw,
            capstyle="round",
            zorder=2,
        )
    )
    # With the base centered on the shaft endpoint, the triangle and shaft
    # form a clean continuous arrow, neither kinked nor double-drawn.
    fig.add_artist(
        Polygon(
            [
                xy(bx + head_half_w * nx, by + head_half_w * ny),
                xy(bx - head_half_w * nx, by - head_half_w * ny),
                xy(*tip),
            ],
            closed=True,
            transform=fig.transFigure,
            facecolor=color,
            edgecolor="none",
            linewidth=0,
            zorder=3,
        )
    )


# (a) Box decomposition: keep the top edge fixed while gaining 0.22 inches.
def draw_box_decomposition(a):
    panel_title(0.05, H - 0.14, "Box Decomposition", TEAL)
    box_xlim = (-0.15, 8.20)
    box_scale = LEFT_W / 8.0
    box_ax_x = LEFT_X + box_xlim[0] * box_scale
    box_ax_w = (box_xlim[1] - box_xlim[0]) * box_scale
    configure_axes(
        a, box_ax_x, H - 1.34 + 0.22, box_ax_w, 0.82, box_xlim, (-0.15, 6.20), frame=False
    )
    a.add_patch(
        Rectangle(
            (0, 0), 8, 6, facecolor=HATCH_BG, edgecolor=HATCH_LINE, hatch="////", lw=0, zorder=0
        )
    )
    a.plot([0, 8, 8], [6, 6, 0], color=SUBTLE, lw=0.75, ls=DASH, zorder=2)
    boxes = [
        (0, 0, 4, 3),
        (0, 3, 1, 6),
        (1, 3, 4, 3.75),
        (1, 3.75, 2, 5.25),
        (4, 0, 5, 3),
        (5, 0, 8, 0.75),
        (5, 0.75, 7, 2.25),
    ]
    selected = 6
    for i, (l, b, r, t) in enumerate(boxes):
        sel = i == selected
        a.add_patch(
            Rectangle(
                (l, b),
                r - l,
                t - b,
                facecolor=TEAL_FILL if sel else NON_DOMINATED_FILL,
                edgecolor=TEAL if sel else SPINE_LIGHT,
                linewidth=1.35 if sel else 0.70,
                zorder=4 if sel else 1,
            )
        )
        if sel:
            a.text(
                (l + r) / 2,
                (b + t) / 2,
                r"$B_h$",
                fontsize=8.2,
                color=TEAL,
                ha="center",
                va="center",
                zorder=5,
            )
    P = [(1, 5.25), (2, 3.75), (4, 3), (5, 2.25), (7, 0.75)]
    stair = [(0, 6)]
    for px, py in P:
        stair.extend([(px, stair[-1][1]), (px, py)])
    stair.append((8, P[-1][1]))
    a.plot(*zip(*stair), color=SPINE_DARK, lw=0.95, solid_joinstyle="miter", zorder=3)
    marker = dict(s=15, c=INK, edgecolors=WHITE, linewidths=0.7, zorder=6)
    annotation = dict(textcoords="offset points", color=INK, zorder=7)
    a.scatter(*zip(*P), **marker)
    for i, p in enumerate(P, start=1):
        a.annotate(
            rf"$\boldsymbol{{y}}_{i}$",
            p,
            xytext=(3.8, 2.5),
            ha="left",
            va="bottom",
            fontsize=7.3,
            bbox=text_bg(0.05, 0.92),
            **annotation,
        )
    a.scatter([8], [6], marker="D", **marker)
    a.annotate(
        r"$\boldsymbol{r}$",
        (8, 6),
        xytext=(-3.5, -3.5),
        ha="right",
        va="top",
        fontsize=7.6,
        bbox=text_bg(0.05, 0.85),
        **annotation,
    )
    a.text(
        5.80,
        4.45,
        "Dominated\nspace",
        ha="center",
        va="center",
        fontsize=6.8,
        color=MUTED,
        zorder=5,
        bbox=text_bg(0.14, 0.88),
    )
    a.text(
        2.0,
        1.4,
        "Non-dominated\nspace",
        ha="center",
        va="center",
        fontsize=6.8,
        color=TEAL,
        zorder=5,
    )
    for end, pos, label, align in [
        ((8.32, 0), (8.32, -0.50), r"$f_1$", "right"),
        ((0, 6.55), (-0.24, 6.25), r"$f_2$", "right"),
    ]:
        a.annotate(
            "",
            end,
            (0, 0),
            arrowprops=dict(
                arrowstyle="-|>",
                color=SPINE_DARK,
                lw=0.85,
                mutation_scale=6.5,
                shrinkA=0,
                shrinkB=0,
            ),
            annotation_clip=False,
            zorder=5,
        )
        a.text(*pos, label, ha=align, va="center", fontsize=8.2, color=INK, clip_on=False)


# (b) ReLU expansion: aligned term + thumbnail pairs, plus one clean main box.
def draw_relu_expansion():
    panel_title(0.05, 2.02, r"ReLU expansion of $B_h$", TEAL)
    # One common horizontal envelope for the equation frame and the main box.
    # Keep the widened 2.35-inch formula span from v4.
    FX, FY = LEFT_X, 0.25
    R, B, T = LEFT_R, 0.79, 1.16
    L = FX + (1.10 - 0.27) * (R - FX) / (2.10 - 0.27)  # preserve the partition ratios
    corners = [
        (L, B, 1, "+", BLUE, BLUE_FILL),
        (L, T, 2, "-", ORANGE, ORANGE_FILL),
        (R, B, 3, "-", ORANGE, ORANGE_FILL),
        (R, T, 4, "+", BLUE, BLUE_FILL),
    ]

    # Shared horizontal slots make each signed term align with its own thumbnail.
    pill_x, pill_w, pill_y, pill_h = FX, R - FX, 1.80, 0.195
    fig_rect(
        pill_x,
        pill_y - pill_h / 2,
        pill_w,
        pill_h,
        fc=WHITE,
        ec=SUBTLE,
        lw=1.05,
        rounding=0.035,
        z=3,
    )
    # Measure the prefix using the active renderer (TeX or mathtext)
    # so the equation terms keep their spacing in either environment.
    prefix_x = pill_x + 0.06
    prefix_artist = ft(
        prefix_x, pill_y, r"$\mathrm{EHVI}_{B_h} =$", ha="left", fontsize=7.8, color=INK, zorder=5
    )
    renderer = fig.canvas.get_renderer()
    prefix_width = prefix_artist.get_window_extent(renderer=renderer).width / fig.dpi
    slots_left = max(pill_x + 0.62, prefix_x + prefix_width + 0.045)
    slots_right = pill_x + pill_w - 0.04
    slot_w = (slots_right - slots_left) / 4
    term_centers = [slots_left + (i + 0.5) * slot_w for i in range(4)]
    thumb_w, thumb_y = slot_w - 0.045, 1.455
    thumb_h = thumb_w * (T - FY) / (R - FX)  # same aspect ratio as the main diagram
    for cx, (vx, vy, i, sign, c, fill) in zip(term_centers, corners):
        prefix = "" if i == 1 else (r"+\," if sign == "+" else r"-\,")
        ft(
            cx,
            pill_y,
            rf"$ {prefix}\Psi_{{\boldsymbol{{b}}_{i}}}$",
            fontsize=7.8,
            color=c,
            zorder=5,
        )
        tx, ty = cx - thumb_w / 2, thumb_y
        # All four thumbnails use the same outer extent and anchor.
        rw = thumb_w * (vx - FX) / (R - FX)
        rh = thumb_h * (vy - FY) / (T - FY)
        fig_rect(tx, ty, thumb_w, thumb_h, fc=WHITE, ec=SUBTLE, lw=0.85, ls=(0, (2, 2)), z=2)
        fig_rect(tx, ty, rw, rh, fc=fill, ec=c, lw=1.40, z=3)
        fig_circle(tx, ty, 0.015, fc=INK, z=6)
        fig_circle(tx + rw, ty + rh, 0.013, fc=c, z=6)

    # Main diagram shows the net contribution after inclusion-exclusion.
    # No overlaid hatching, no ambiguous labels on the disjoint strips.
    fig_rect(FX, FY, R - FX, T - FY, fc=HATCH_BG, ec=SUBTLE, lw=1.15, z=2)
    fig_line(L, FY, L, B, c=SUBTLE, lw=0.70, ls=DASH, z=3)
    fig_line(FX, B, L, B, c=SUBTLE, lw=0.70, ls=DASH, z=3)
    fig_rect(L, B, R - L, T - B, fc=TEAL_FILL, ec=TEAL, lw=1.50, z=4)
    ft((L + R) / 2, (B + T) / 2, r"$B_h$", fontsize=9.0, color=TEAL, zorder=7)

    fig_circle(FX, FY, 0.036)
    fig_circle(FX, FY, 0.025, fc=INK, z=8)
    ft(
        FX - 0.045,
        FY - 0.035,
        r"$\boldsymbol{f}$",
        ha="right",
        va="top",
        fontsize=8.2,
        color=INK,
        zorder=8,
    )
    v_rad = 0.050
    for vx, vy, i, sign, c, _ in corners:
        fig_circle(vx, vy, v_rad + 0.010)
        fig_circle(vx, vy, v_rad, ec=c, lw=0.78, z=8)
        ft(vx, vy + 0.002, sign, fontsize=7.3, fontweight="bold", color=c, zorder=9)
        dx = 0.092 if vx == L else -0.092
        dy = 0.064 if vy == B else -0.064
        ft(
            vx + dx,
            vy + dy,
            rf"$\boldsymbol{{b}}_{i}$",
            ha="left" if vx == L else "right",
            fontsize=7.1,
            color=c,
            zorder=9,
        )

    dimension(FX, L, T, +0.105, r"$b_{h,1}^{\mathrm{low}}-f_1$")
    dimension(FX, R, FY, -0.105, r"$b_{h,1}^{\mathrm{up}}-f_1$")
    dimension(FY, T, FX, -0.105, r"$b_{h,2}^{\mathrm{up}}-f_2$", vertical=True)
    dimension(FY, B, R, +0.105, r"$b_{h,2}^{\mathrm{low}}-f_2$", vertical=True)


# (c)-(d) Shared objective panels. Layout and content preserved.
def z_sym(m):
    return rf"(\boldsymbol{{z}}_{{\boldsymbol{{b}}}}^{{(\boldsymbol{{q}}^\star)}})_{{{m}}}"


def draw_objective(ax_top, ax_bot, m, qstar, x, c, fill, soft):
    a = configure_axes(ax_top, x, top_y, S, top_h, top_xlim, top_ylim, hatched=True)
    a.add_patch(Rectangle((-2, -2), 2, 2, facecolor=WHITE, edgecolor="none", zorder=1))
    a.plot([-2, 0], [-2, 0], color=SPINE_LIGHT, lw=0.75, ls=":", zorder=2)
    if qstar == 1:
        tri = [(-2, -2), (0, -2), (0, 0)]
        edge = [(-2, -2), (0, 0), (0, -2)]
        sel = (-0.42, -0.95)
    else:
        tri = [(-2, -2), (-2, 0), (0, 0)]
        edge = [(-2, 0), (0, 0), (-2, -2)]
        sel = (-0.69, -0.15)
    a.add_patch(Polygon(tri, closed=True, facecolor=fill, edgecolor="none", zorder=2))
    dashed_axes(a)
    a.plot(
        *zip(*edge), color=c, lw=1.65, zorder=4, solid_capstyle="round", solid_joinstyle="miter"
    )
    a.text(
        *sel,
        rf"$\mathrm{{argmax}}_{{q\in[2]}} f_{m}^{{(q)}} = {qstar}$",
        ha="center",
        va="center",
        fontsize=7.5,
        color=c,
        zorder=5,
    )
    origin_marker(a, c)
    a.annotate(
        rf"$(b_{m}, b_{m})$",
        (0, 0),
        xytext=(-10, 3.5),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=7.3,
        color=INK,
        zorder=6,
        bbox=text_bg(0.06, 0.80),
    )
    a.annotate(
        rf"$f_{m}^{{(1)}}$",
        (top_xlim[1], top_ylim[0]),
        xytext=(2.5, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=8.4,
        color=INK,
        annotation_clip=False,
        zorder=7,
    )
    a.set_ylabel(rf"$f_{m}^{{(2)}}$", fontsize=8.4, color=INK, labelpad=2.2)
    panel_title(
        x,
        top_y + top_h + 0.125,
        f"Objective {m}",
        c,
        right_edge=x + S,
        badge_text=rf"$q_{m}^\star = {qstar}$",
        badge_bg=soft,
        badge_w=0.48,
    )
    fmax, fother = rf"f_{{{m}}}^{{({qstar})}}", rf"f_{{{m}}}^{{({3 - qstar})}}"
    threshold, maximizer = rf"b_{m} - {fmax}", rf"{fmax} - {fother}"
    a = configure_axes(ax_bot, x, bot_y, S, bot_h, bot_xlim, bot_ylim)
    a.set_facecolor(HATCH_BG)
    a.add_patch(Rectangle((0, 0), 2, 2, facecolor=fill, edgecolor="none", zorder=2))
    dashed_axes(a)
    for X, Y in [([0, 0], [0, 2]), ([0, 2], [0, 0])]:
        a.plot(X, Y, color=c, lw=1.65, zorder=4, solid_capstyle="butt")
    origin_marker(a, c)
    a.annotate(
        r"$\boldsymbol{0}$",
        (0, 0),
        xytext=(-3.5, -2.8),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=7.6,
        color=INK,
        zorder=6,
    )
    for label, formula, y_label in [
        ("Threshold", threshold, 0.67),
        ("Maximizer", maximizer, 0.31),
    ]:
        a.text(
            0.06,
            y_label,
            label,
            ha="left",
            va="center",
            fontsize=6.2,
            fontweight="bold",
            color=MUTED,
            zorder=5,
        )
        a.text(
            0.58,
            y_label,
            rf"${formula} \geq 0$",
            ha="left",
            va="center",
            fontsize=8.2,
            color=c,
            zorder=5,
        )
    a.set_xlabel(rf"${threshold}$", fontsize=8.4, color=INK, labelpad=2.0)
    a.set_ylabel(rf"${maximizer}$", fontsize=8.4, color=INK, labelpad=2.2)
    cx, py, ph = x + S / 2, 1.355, 0.215
    fig_arrow((cx, top_y - 0.020), (cx, bot_y + bot_h + 0.045), c=c, lw=1.15, scale=8.5)
    fig_rect(x, py - ph / 2, S, ph, fc=WHITE, ec=c, lw=0.75, rounding=0.05, z=3)
    form = rf"${z_sym(m)} = \left({threshold},\,{maximizer}\right)$"
    ft(cx, py, form, fontsize=6.9, color=INK, zorder=4)


def draw_patterns():
    left, right = OBJECTIVES[0][0], OBJECTIVES[-1][0] + S
    header = ft(
        left,
        H - 0.2,
        r"Maximizing indices  $\boldsymbol{q}^\star\in\mathcal{Q}^M$",
        ha="left",
        fontsize=8.1,
        fontweight="bold",
        color=INK,
    )
    tile_w, tile_h, tile_gap, tile_y = 0.52, 0.22, 0.075, H - 0.31
    patterns = [(1, 1), (1, 2), (2, 1), (2, 2)]
    tile_left = right - (len(patterns) * tile_w + (len(patterns) - 1) * tile_gap)
    # Keep the heading clear of the tiles even with wider LaTeX metrics.
    header_w = header.get_window_extent(renderer=fig.canvas.get_renderer()).width / fig.dpi
    header.set_position(xy(min(left, tile_left - header_w - 0.085), H - 0.2))
    for i, pat in enumerate(patterns):
        tx = tile_left + i * (tile_w + tile_gap)
        chosen = pat == SELECTED_PATTERN
        fig_rect(
            tx,
            tile_y,
            tile_w,
            tile_h,
            fc=INK if chosen else WHITE,
            ec=INK if chosen else SPINE_LIGHT,
            lw=1.05 if chosen else 0.75,
            rounding=0.045,
            z=3,
        )
        if chosen:
            chosen_cx = tx + tile_w / 2
            bar_w = tile_w / 2 - 0.045
            for bx, c in [(tx + 0.038, VIOLET_BAR), (tx + tile_w / 2 + 0.007, OLIVE_BAR)]:
                fig_rect(bx, tile_y + 0.020, bar_w, 0.022, fc=c, z=4)
        ft(
            tx + tile_w / 2,
            tile_y + tile_h / 2 + (0.012 if chosen else 0),
            rf"$({pat[0]},\,{pat[1]})$",
            fontsize=8.6 if chosen else 8.0,
            color=WHITE if chosen else MUTED,
            zorder=5,
        )
    for (x, c, _, _), offset in zip(OBJECTIVES, (-0.09, 0.09)):
        bezier_branch(chosen_cx + offset, tile_y, x + S / 2, top_y + top_h + 0.225, c)


def main():
    draw_box_decomposition(axes[0, 0])
    draw_relu_expansion()
    for m, objective in enumerate(OBJECTIVES, start=1):
        draw_objective(axes[0, m], axes[1, m], m, SELECTED_PATTERN[m - 1], *objective)
    draw_patterns()
    fig_line(
        2.52 + LEFT_GAIN,
        0.14,
        2.52 + LEFT_GAIN,
        H - 0.08,
        c=SPINE_LIGHT,
        lw=0.80,
        ls=(0, (3, 3)),
        z=0,
    )
    output = Path("assets/conceptual.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
