r"""ICML Figure 1 — EHVI box decomposition / ReLU expansion and qEHVI map.

Run: python fig1_combined_v2_shaded.py
Outputs: fig1_combined_v2_shaded.pdf and .png (600 dpi).
All figure-level positions below are in inches; axes contents use data units.
"""

import matplotlib as mpl


mpl.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox
from matplotlib.offsetbox import HPacker
from matplotlib.offsetbox import TextArea
from matplotlib.patches import Ellipse
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import FancyBboxPatch
from matplotlib.patches import PathPatch
from matplotlib.patches import Polygon
from matplotlib.patches import Rectangle
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt


# ── Figure settings / palette ──────────────────────────────────────────────
# Reduce both the left panel gap and the right header-to-objective gap.
TOP_COMPRESSION = 0.12  # inches; 0 restores the original vertical spacing
W, H = 6.75, 3.38 - TOP_COMPRESSION
mpl.rcParams.update(
    {
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "text.usetex": False,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{newtxtext,newtxmath}",
        "font.size": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "hatch.linewidth": 0.50,
    }
)
fig = plt.figure(figsize=(W, H), dpi=180)

INK, MUTED, SUBTLE = "#0F172A", "#475569", "#94A3B8"
SPINE_DARK, SPINE_LIGHT = MUTED, "#CBD5E1"
HATCH_BG, HATCH_LINE, WHITE = "#F8FAFC", "#DCE3EC", "#FFFFFF"
TEAL, TEAL_FILL = "#0F766E", "#CCFBF1"
NON_DOMINATED_FILL = "#E4F3EF"  # pale fill for the unselected boxes
BLUE, BLUE_FILL, BLUE_SOFT = "#1D4ED8", "#DBEAFE", "#EFF6FF"
ORANGE, ORANGE_FILL, ORANGE_SOFT = "#C2410C", "#FFEDD5", "#FFF7ED"
DASH = (0, (3, 2.5))

# Right-hand layout: one entry per objective (x, accent, fill, badge background).
# SELECTED_PATTERN controls the highlighted tile, triangles, badges, and formulas.
SELECTED_PATTERN = (1, 2)
OBJECTIVES = [
    (2.52, BLUE, BLUE_FILL, BLUE_SOFT),
    (4.70, ORANGE, ORANGE_FILL, ORANGE_SOFT),
]
S = 1.84
top_y, top_h = 1.56, 1.04
bot_y, bot_h = 0.27, 0.82
top_xlim, top_ylim = (-1.11, 0.56), (-1.11, 0.24)
bot_xlim, bot_ylim = (-0.27, 1.40), (-0.22, 0.97)


# ── Shared drawing primitives ──────────────────────────────────────────────
def xy(x, y):
    """Inches -> normalized figure coordinates."""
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


def make_axes(x, y, w, h, xlim, ylim, *, frame=True, hatched=False):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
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
    """CAD-style dimension: lo/hi along the dimension, edge perpendicular to it."""

    def point(u, v):
        return (v, u) if vertical else (u, v)

    sgn = 1.0 if offset > 0 else -1.0
    d = edge + offset
    for u in (lo, hi):
        fig_line(*point(u, edge + 0.020 * sgn), *point(u, d + 0.025 * sgn), c=SUBTLE, lw=0.50)
    fig_arrow(point(lo, d), point(hi, d), c=MUTED, lw=0.68, scale=5.8, style="<->")
    ft(
        *point((lo + hi) / 2, d),
        text,
        fontsize=6.8,
        color=MUTED,
        rotation=90 if vertical else 0,
        zorder=4,
        bbox=text_bg(0.05, shape="square"),
    )


def bezier_branch(x0, y0, x1, y1, color, lw=1.10):
    ymid = (y0 + y1) / 2
    verts = [xy(x0, y0), xy(x0, ymid), xy(x1, ymid), xy(x1, y1)]
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * 3
    fig.add_artist(
        PathPatch(
            MplPath(verts, codes),
            transform=fig.transFigure,
            facecolor="none",
            edgecolor=color,
            lw=lw,
            capstyle="round",
            zorder=2,
        )
    )
    fig_arrow((x1, y1 + 0.035), (x1, y1 - 0.015), c=color, lw=lw, scale=7.5, z=3)


# ── (a) Box decomposition ───────────────────────────────────────────────────
def draw_box_decomposition():
    panel_title(0.05, H - 0.14, "Box Decomposition", TEAL)
    a = make_axes(0.22, H - 1.34, 1.72, 1.04, (-0.15, 8.20), (-0.15, 6.20), frame=False)
    a.add_patch(
        Rectangle(
            (0, 0), 8, 6, facecolor=HATCH_BG, edgecolor=HATCH_LINE, hatch="////", lw=0, zorder=0
        )
    )
    a.plot([0, 8, 8], [6, 6, 0], color=SUBTLE, lw=0.75, ls=DASH, zorder=2)

    # Boxes (left, bottom, right, top); selected is a zero-based box index.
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

    # Pareto points and staircase. If editing points, update the boxes above as well.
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
            xytext=(3.8, 0.8),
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
        ((8.60, 0), (8.68, -0.05), r"$f_1$", "left"),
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


# ── (b) ReLU expansion ─────────────────────────────────────────────────────
def draw_relu_expansion():
    panel_title(0.05, 1.80, r"ReLU expansion of $B_h$", TEAL)
    FX, FY = 0.27, 0.25  # anchor f
    L, R, B, T = 0.99, 1.90, 0.74, 1.24  # selected box bounds
    pill_y, pill_h = 1.57, 0.195

    # The same signed corners drive both the formula and the diagram.
    corners = [
        (L, B, 1, "+", BLUE),
        (L, T, 2, "-", ORANGE),
        (R, B, 3, "-", ORANGE),
        (R, T, 4, "+", BLUE),
    ]
    fig_rect(
        FX,
        pill_y - pill_h / 2,
        R - FX,
        pill_h,
        fc=WHITE,
        ec=SPINE_LIGHT,
        lw=0.75,
        rounding=0.045,
        z=3,
    )
    parts = [TextArea(r"$\mathrm{EHVI}_{B_h} =$", textprops={"fontsize": 7.8, "color": INK})]
    for _, _, i, sign, c in corners:
        prefix = "" if i == 1 else (r"+\," if sign == "+" else r"-\,")
        parts.append(
            TextArea(
                rf"${prefix}\Psi_{{\boldsymbol{{b}}_{i}}}$",
                textprops={"fontsize": 7.8, "color": c},
            )
        )
    sum_box = HPacker(children=parts, align="center", pad=0, sep=1.0)
    fig.add_artist(
        AnnotationBbox(
            sum_box,
            xy((FX + R) / 2, pill_y),
            xycoords=fig.transFigure,
            frameon=False,
            box_alignment=(0.5, 0.5),
            pad=0,
            zorder=9,
        )
    )

    # Inclusion-exclusion fill layers and hatches (draw order matters).
    fig_rect(FX, FY, R - FX, T - FY, fc=BLUE_SOFT, z=1)
    for region, hatch in [((FX, B, L - FX, T - B), "||"), ((L, FY, R - L, B - FY), "--")]:
        fig_rect(*region, fc=ORANGE_SOFT)
        fig_rect(*region, ec=ORANGE, alpha=0.38, hatch=hatch, z=3)

    overlap = (FX, FY, L - FX, B - FY)
    fig_rect(*overlap, fc=BLUE_FILL, alpha=0.65)
    for hatch in ("||", "--"):
        fig_rect(*overlap, ec=ORANGE, alpha=0.22, hatch=hatch, z=3)
    fig_rect(*overlap, ec=BLUE, alpha=0.45, hatch="//", z=4)
    fig_rect(L, B, R - L, T - B, fc=TEAL_FILL, z=3)

    fig_line(L, FY, L, T, c=ORANGE, lw=0.80, z=5)
    fig_line(FX, B, R, B, c=ORANGE, lw=0.80, z=5)
    fig_rect(FX, FY, R - FX, T - FY, ec=BLUE, lw=1.25, z=6)
    ft((L + R) / 2, (B + T) / 2, r"$B_h$", fontsize=9.0, color=TEAL, zorder=7)

    # Anchor f and signed vertices.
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

    v_rad = 0.056
    for vx, vy, i, sign, c in corners:
        fig_circle(vx, vy, v_rad + 0.012)
        fig_circle(vx, vy, v_rad, ec=c, lw=0.85, z=8)
        ft(
            vx,
            vy + (0.002 if sign == "+" else 0.003),
            sign,
            fontsize=7.8,
            fontweight="bold",
            color=c,
            zorder=9,
        )
        dx = 0.088 if vx == L else -0.088
        dy = 0.068 if vy == B else -0.072
        ft(
            vx + dx,
            vy + dy,
            rf"$\boldsymbol{{b}}_{i}$",
            ha="left" if vx == L else "right",
            fontsize=7.5,
            color=c,
            zorder=9,
        )

    dimension(FX, L, T, +0.125, r"$b_{h,1}^{\mathrm{low}}-f_1$")
    dimension(FX, R, FY, -0.125, r"$b_{h,1}^{\mathrm{up}}-f_1$")
    dimension(FY, T, FX, -0.125, r"$b_{h,2}^{\mathrm{up}}-f_2$", vertical=True)
    dimension(FY, B, R, +0.125, r"$b_{h,2}^{\mathrm{low}}-f_2$", vertical=True)


# ── (c)-(d) Shared objective panels ─────────────────────────────────────────
def z_sym(m, q):
    return rf"(\boldsymbol{{z}}_{{\boldsymbol{{b}}}}^{{(\boldsymbol{{q}}^\star)}})_{{{m},{q}}}"


def draw_objective(m, qstar, x, c, fill, soft):
    # Top: maximizer partition (triangle vertices, outline, argmax label position).
    a = make_axes(x, top_y, S, top_h, top_xlim, top_ylim, hatched=True)
    a.add_patch(Rectangle((-2, -2), 2, 2, facecolor=WHITE, edgecolor="none", zorder=1))
    a.plot([-2, 0], [-2, 0], color=SPINE_LIGHT, lw=0.75, ls=":", zorder=2)
    if qstar == 1:
        tri = [(-2, -2), (0, -2), (0, 0)]
        edge = [(-2, -2), (0, 0), (0, -2)]
        sel = (-0.42, -0.88)
    else:
        tri = [(-2, -2), (-2, 0), (0, 0)]
        edge = [(-2, 0), (0, 0), (-2, -2)]
        sel = (-0.69, -0.22)
    a.add_patch(Polygon(tri, closed=True, facecolor=fill, edgecolor="none", zorder=2))
    dashed_axes(a)
    a.plot(
        *zip(*edge), color=c, lw=1.65, zorder=4, solid_capstyle="round", solid_joinstyle="miter"
    )
    a.text(
        *sel,
        rf"$\arg\max_{{q\in\{{1,2\}}}}\, f_{m}^{{(q)}} = {qstar}$",
        ha="center",
        va="center",
        fontsize=7.5,
        color=c,
        zorder=5,
    )
    a.text(
        -0.555,
        0.12,
        "Zero overlap contribution",
        ha="center",
        va="center",
        fontsize=6.5,
        color=MUTED,
        zorder=5,
        bbox=text_bg(0.12, 0.88),
    )
    origin_marker(a, c)
    a.annotate(
        rf"$(b_{m}, b_{m})$",
        (0, 0),
        xytext=(3.8, 3.5),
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

    # Common formulas for the lower orthant and the transform.
    fmax, fother = rf"f_{m}^{{({qstar})}}", rf"f_{m}^{{({3 - qstar})}}"
    threshold, maximizer = rf"b_{m} - {fmax}", rf"{fmax} - {fother}"

    # Bottom: positive orthant.
    a = make_axes(x, bot_y, S, bot_h, bot_xlim, bot_ylim)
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
        ("Threshold Condition", threshold, 0.67),
        ("Maximizer Condition", maximizer, 0.31),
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
            0.83,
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

    # Transform arrow and formula badge between top/bottom.
    cx, py, ph = x + S / 2, 1.355, 0.215
    fig_arrow((cx, top_y - 0.020), (cx, bot_y + bot_h + 0.045), c=c, lw=1.15, scale=8.5)
    fig_rect(x, py - ph / 2, S, ph, fc=WHITE, ec=c, lw=0.75, rounding=0.05, z=3)
    form = (
        rf"$\left({z_sym(m, qstar)},\,{z_sym(m, 3 - qstar)}\right)"
        rf" = \left({threshold},\,{maximizer}\right)$"
    )
    ft(cx, py, form, fontsize=6.9, color=INK, zorder=4)


# ── Maximizer pattern header and branches ───────────────────────────────────
def draw_patterns():
    left, right = OBJECTIVES[0][0], OBJECTIVES[-1][0] + S
    ft(
        left,
        H - 0.125,
        r"Maximizer patterns  $\boldsymbol{q}^\star\in\mathcal{I}^M$",
        ha="left",
        fontsize=8.1,
        fontweight="bold",
        color=INK,
    )
    ft(
        left,
        H - 0.26,
        r"$|\mathcal{I}|^M$ cases ($Q^M$ if $\mathcal{I}=[Q]$)",
        ha="left",
        fontsize=7.0,
        color=MUTED,
    )

    tile_w, tile_h, tile_gap, tile_y = 0.52, 0.22, 0.075, H - 0.31
    patterns = [(1, 1), (1, 2), (2, 1), (2, 2)]
    tile_left = right - (len(patterns) * tile_w + (len(patterns) - 1) * tile_gap)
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
            for bx, c in [(tx + 0.038, "#60A5FA"), (tx + tile_w / 2 + 0.007, "#FB923C")]:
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
    draw_box_decomposition()
    draw_relu_expansion()
    for m, objective in enumerate(OBJECTIVES, start=1):
        draw_objective(m, SELECTED_PATTERN[m - 1], *objective)
    draw_patterns()
    fig_line(2.18, 0.14, 2.18, H - 0.08, c=SPINE_LIGHT, lw=0.80, ls=(0, (3, 3)), z=0)

    plt.savefig("conceptual.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
