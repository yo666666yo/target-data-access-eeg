#!/usr/bin/env python3
"""Figure 1 redraw v9: two banded zones delimit the information boundary;
the four leakage crossings drop from the held-out band into the exact stage
where each occurs. Stage icons are true vector graphics, converted from the
source SVG path data (arcs approximated by cubic Beziers), so the PDF is
infinitely zoomable. Self-contained: only matplotlib is required.
Run: python3 fig1.py  ->  fig1.pdf (+ fig1_preview.png).
"""
import math
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch, Rectangle
from matplotlib.transforms import Affine2D

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42

# >>> ICON_SVG_DATA
ICON_SVG = {
    "preprocess": {"w": 1024.0, "h": 1024.0, "d": ["M192.333 145.826c0-44.99 35.837-81.43 79.993-81.43H752.27c44.183 0 79.994 36.44 79.994 81.43v87.936c0 59.448-25.494 115.929-69.831 154.572L620.445 512.249l141.988 123.89a205.125 205.125 0 0 1 69.831 154.572v87.959c0 44.967-35.838 81.435-79.994 81.435H272.326a79.275 79.275 0 0 1-56.573-23.855 82.164 82.164 0 0 1-23.42-57.58v-87.933c0-59.421 25.521-115.876 69.83-154.571l141.985-123.917L262.163 388.36a205.126 205.126 0 0 1-69.83-154.598v-87.936z m559.937-1.999H272.326v89.936a123.067 123.067 0 0 0 41.929 92.743l141.958 123.89a82.05 82.05 0 0 1 27.955 61.829c0 23.775-10.217 46.347-27.955 61.828L314.255 697.994a123.07 123.07 0 0 0-41.929 92.743v88.933H752.27v-88.933a123.08 123.08 0 0 0-41.927-92.743L568.38 574.051a82.036 82.036 0 0 1-27.951-61.828c0-23.776 10.212-46.347 27.951-61.829L710.342 326.53a123.07 123.07 0 0 0 41.927-92.769v-89.934z m0 1.999", "M469.347 615.039a41.241 41.241 0 0 1 60.308 0l85.336 89.591c12.185 12.826 15.845 32.103 9.241 48.817-6.604 16.737-22.141 27.643-39.419 27.643H414.157c-17.251 0-32.788-10.906-39.419-27.643a46.432 46.432 0 0 1 9.268-48.817l85.341-89.591z m0 0"]},
    "align": {"w": 1462.0, "h": 1024.0, "d": ["M258.20947288 353.06942282h741.55596063c14.61966409 0 27.099348 5.19104004 37.40373846 15.52368213 10.41739334 10.40326789 15.58018248 22.83351381 15.58018247 37.47436499 0 14.61966409-5.16278913 27.04990928-15.58018247 37.46730263-10.30439118 10.325579-22.78407509 15.52368141-37.40373846 15.52368139H258.20947288c-14.60553864 0-27.0710971-5.1981024-37.48849044-15.52368139C210.42365363 433.11031686 205.21142577 420.68007094 205.21142577 406.06040757c0-14.64085191 5.21222786-27.0710971 15.50955667-37.47436572 10.41739334-10.33264136 22.88295181-15.52368141 37.48849044-15.52368139m0 211.85799704h953.39983222c14.60553864 0 27.0710971 5.13453896 37.48849045 15.5519323 10.2973281 10.31145354 15.50955667 22.81232527 15.50955666 37.41786463 0 14.64085191-5.21222786 27.13466127-15.50955666 37.45317718-10.41739334 10.38208008-22.88295181 15.56605776-37.48849045 15.56605703H258.20947288c-14.60553864 0-27.0710971-5.17691458-37.48849044-15.56605703C210.42365363 645.03894043 205.21142577 632.53806869 205.21142577 617.8972168c0-14.60553864 5.21222786-27.099348 15.50955667-37.41786391 10.41739334-10.41739334 22.88295181-15.5519323 37.48849044-15.55193231m0 211.88624794h741.55596063c14.61966409 0 27.099348 5.15572678 37.40373845 15.53780685 10.41739334 10.33264136 15.58018248 22.82645072 15.58018248 37.46730264 0 14.61966409-5.16278913 27.099348-15.58018248 37.40373845-10.30439118 10.41739334-22.78407509 15.56605776-37.40373845 15.56605776H258.20947288c-14.60553864 0-27.0710971-5.15572678-37.48849044-15.56605776C210.42365363 856.91812601 205.21142577 844.43844138 205.21142577 829.818778c0-14.64085191 5.21222786-27.13466127 15.50955667-37.46730263 10.41739334-10.38208008 22.88295181-15.53780686 37.48849044-15.53780685M258.20947288 141.21142578h953.39983222c14.60553864 0 27.0710971 5.16278913 37.48849045 15.5519323C1259.39512436 167.07481163 1264.60735221 179.58980881 1264.60735221 194.20947289c0 14.61966409-5.21222786 27.10641037-15.50955667 37.43198937-10.41739334 10.41033098-22.88295181 15.55899466-37.48849044 15.55899467H258.20947288c-14.60553864 0-27.0710971-5.15572678-37.48849044-15.5519323C210.42365363 221.31588327 205.21142577 208.8220739 205.21142577 194.21653526c0-14.62672646 5.21222786-27.13466127 15.50955667-37.45317718C231.13131271 146.38127801 243.60393424 141.21142578 258.20947288 141.21142578"]},
    "normalize": {"w": 1024.0, "h": 1024.0, "d": ["M731.52 885.12h219.52V138.88h-219.52V64h219.52c40.32 0 72.96 33.28 72.96 74.88v746.88c0 40.96-32.64 74.88-72.96 74.88h-219.52v-75.52zM292.48 138.88H72.96v746.88h219.52V960H72.96C32.64 960 0 926.72 0 885.12V138.88C0 97.28 32.64 64 72.96 64h219.52v74.88z m0 224c20.48 0 36.48 16.64 36.48 37.12v373.12c0 20.48-16.64 37.12-36.48 37.12a36.224 36.224 0 0 1-36.48-37.12V400c0-20.48 16.64-37.12 36.48-37.12zM512 213.12c20.48 0 36.48 16.64 36.48 37.12v522.88c0 20.48-16.64 37.12-36.48 37.12s-36.48-16.64-36.48-37.12V250.88c0-20.48 16-37.76 36.48-37.76z m219.52 224c20.48 0 36.48 16.64 36.48 37.12v298.88c0 20.48-16.64 37.12-36.48 37.12-20.48 0-36.48-16.64-36.48-37.12V474.88c0-21.12 16-37.76 36.48-37.76z"]},
    "split": {"w": 1024.0, "h": 1024.0, "d": ["M765.056 465.024h-73.024a10.432 10.432 0 0 0-10.432 10.432V548.48c0 5.76 4.672 10.432 10.432 10.432h73.024c5.76 0 10.432-4.672 10.432-10.432V475.456a10.496 10.496 0 0 0-10.432-10.432zM765.056 898.112h-73.024a10.432 10.432 0 0 0-10.432 10.432v73.024c0 5.76 4.672 10.432 10.432 10.432h73.024c5.76 0 10.432-4.672 10.432-10.432v-73.024a10.496 10.496 0 0 0-10.432-10.432zM765.056 681.536h-73.024a10.432 10.432 0 0 0-10.432 10.432v73.024c0 5.76 4.672 10.432 10.432 10.432h73.024c5.76 0 10.432-4.672 10.432-10.432v-73.024a10.496 10.496 0 0 0-10.432-10.432zM765.056 248.512h-73.024a10.432 10.432 0 0 0-10.432 10.432v73.024c0 5.76 4.672 10.432 10.432 10.432h73.024c5.76 0 10.432-4.672 10.432-10.432V258.944a10.496 10.496 0 0 0-10.432-10.432zM765.056 32h-73.024a10.432 10.432 0 0 0-10.432 10.432v73.024c0 5.76 4.672 10.432 10.432 10.432h73.024c5.76 0 10.432-4.672 10.432-10.432V42.432A10.496 10.496 0 0 0 765.056 32zM115.456 32H42.432A10.432 10.432 0 0 0 32 42.432v939.136c0 5.76 4.672 10.432 10.432 10.432h73.024c5.76 0 10.432-4.672 10.432-10.432V42.432A10.432 10.432 0 0 0 115.456 32zM332.032 32H258.944a10.432 10.432 0 0 0-10.432 10.432v939.072c0 5.76 4.672 10.432 10.432 10.432h73.024c5.76 0 10.432-4.672 10.432-10.432V42.432A10.368 10.368 0 0 0 332.032 32zM548.544 32H475.456a10.432 10.432 0 0 0-10.432 10.432v939.136c0 5.76 4.672 10.432 10.432 10.432H548.48c5.76 0 10.432-4.672 10.432-10.432V42.432A10.368 10.368 0 0 0 548.544 32zM981.568 32h-73.024a10.432 10.432 0 0 0-10.432 10.432v939.072c0 5.76 4.672 10.432 10.432 10.432h73.024c5.76 0 10.432-4.672 10.432-10.432V42.432A10.432 10.432 0 0 0 981.568 32z"]},
    "train": {"w": 1024.0, "h": 1024.0, "d": ["M830.2 638.7c-26.9 0-51.7 9.2-71.3 24.5L648.6 544.7l108.2-115.5c20 16.3 45.5 26.1 73.4 26.1 64.1 0 116-51.9 116-116s-51.9-116-116-116c-45.6 0-85.1 26.3-104 64.6L313.4 149.5c3.2-10.6 4.9-21.9 4.9-33.5 0-64.1-51.9-116-116-116s-116 51.9-116 116 51.9 116 116 116c27.6 0 52.9-9.6 72.8-25.7l208.6 224.3L313 487.9c-14.8-47.1-58.7-81.2-110.7-81.2-64.1 0-116 51.9-116 116s51.9 116 116 116c39.8 0 75-20.1 95.9-50.7l190.9 64.1-186 198.5c-20-35-57.6-58.6-100.8-58.6-64.1 0-116 51.9-116 116s51.9 116 116 116c55.7 0 102.2-39.3 113.4-91.6L721.8 796c16.7 43.6 58.9 74.7 108.4 74.7 64.1 0 116-51.9 116-116s-51.9-116-116-116z m-110.7 45.4l-153.3-51.4 52.9-56.5 100.4 107.9z m9.5-288L619.3 513.2l-58.6-63L727.8 394l1.2 2.1zM327.8 199.7l386.9 129.8c-0.3 3.3-0.4 6.6-0.4 9.9 0 4.6 0.3 9.1 0.8 13.6l-186.5 62.6-200.8-215.9z m-12.4 348.8c1.2-5.5 2.1-11.1 2.5-16.9l198-66.5 73.9 79.5-68.4 73-206-69.1z m401.7 180.1c-1.8 7.9-2.8 16.2-2.9 24.6L333.4 881.1l200.5-213.9 183.2 61.4z"]},
    "select": {"w": 1024.0, "h": 1024.0, "d": ["M458.9 421.7l129 7.3c22.6 0.1 41 18.5 41 41L465.8 633.2c-22.6-0.1-41-18.5-41-41L418 462.6c-0.2-22.5 18.3-41.1 40.9-40.9z", "M835.7 841.3c-19.5 19.5-51.2 19.5-70.7 0L452.5 528.8c-19.5-19.5-19.5-51.2 0-70.7s51.2-19.5 70.7 0l312.5 312.5c19.5 19.5 19.5 51.2 0 70.7z", "M902 119.2c17.7 17.7 27.5 41.4 27.5 66.7v164c0 19.3-15.7 35-35 35s-35-15.7-35-35V185.8c0-6.5-2.5-12.7-7-17.2-4.6-4.5-10.8-7.1-17.2-7.1H188.9c-6.5 0-12.6 2.5-17.1 7-4.7 4.7-7.3 11-7.3 17.4v652.3c0 13.4 10.9 24.3 24.4 24.3h164.6c19.3 0 35 15.7 35 35s-15.7 35-35 35H188.9c-52.1 0-94.4-42.3-94.4-94.3V185.9c0-25.1 9.8-48.7 27.5-66.6 17.8-17.9 41.5-27.8 66.9-27.8h646.4c24.8 0 49.1 10.1 66.7 27.7z"]},
}
# <<< ICON_SVG_DATA

# ---------------------------------------------------------------- SVG parsing
_NUM = r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"
_TOKEN = re.compile(r"([MmLlHhVvCcSsAaZz])|(" + _NUM + r")")


def _tokenize(d):
    out = []
    for m in _TOKEN.finditer(d):
        out.append(m.group(1) if m.group(1) else float(m.group(2)))
    return out


def _arc_cubics(x0, y0, rx, ry, phi_deg, laf, sf, x1, y1):
    """SVG F.6.5 endpoint->centre arc conversion, cubic Bezier approximation."""
    if (x0, y0) == (x1, y1):
        return []
    if rx == 0 or ry == 0:
        return [(x0, y0, x1, y1, x1, y1)]
    phi = math.radians(phi_deg % 360.0)
    cp, sp = math.cos(phi), math.sin(phi)
    dx, dy = (x0 - x1) / 2.0, (y0 - y1) / 2.0
    x1p = cp * dx + sp * dy
    y1p = -sp * dx + cp * dy
    rx, ry = abs(rx), abs(ry)
    lam = x1p * x1p / (rx * rx) + y1p * y1p / (ry * ry)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s
    num = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    co = math.sqrt(max(0.0, num / den)) if den else 0.0
    if bool(laf) == bool(sf):
        co = -co
    cxp = co * rx * y1p / ry
    cyp = -co * ry * x1p / rx
    cx = cp * cxp - sp * cyp + (x0 + x1) / 2.0
    cy = sp * cxp + cp * cyp + (y0 + y1) / 2.0

    def _ang(ux, uy, vx, vy):
        dd = math.hypot(ux, uy) * math.hypot(vx, vy)
        cc = max(-1.0, min(1.0, (ux * vx + uy * vy) / dd))
        a = math.acos(cc)
        return -a if ux * vy - uy * vx < 0 else a

    th1 = _ang(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dth = _ang((x1p - cxp) / rx, (y1p - cyp) / ry,
               (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not sf and dth > 0:
        dth -= 2.0 * math.pi
    elif sf and dth < 0:
        dth += 2.0 * math.pi
    n = max(1, int(math.ceil(abs(dth) / (math.pi / 2.0))))
    seg = dth / n
    alpha = 4.0 / 3.0 * math.tan(seg / 4.0)

    def _pt(t):
        ct, st = math.cos(t), math.sin(t)
        return (cx + rx * cp * ct - ry * sp * st,
                cy + rx * sp * ct + ry * cp * st)

    def _dpt(t):
        ct, st = math.cos(t), math.sin(t)
        return (-rx * cp * st - ry * sp * ct,
                -rx * sp * st + ry * cp * ct)

    out = []
    t0 = th1
    for _ in range(n):
        t1 = t0 + seg
        e0, e1 = _pt(t0), _pt(t1)
        d0, d1 = _dpt(t0), _dpt(t1)
        out.append((e0[0] + alpha * d0[0], e0[1] + alpha * d0[1],
                    e1[0] - alpha * d1[0], e1[1] - alpha * d1[1],
                    e1[0], e1[1]))
        t0 = t1
    return out


def _parse_d(d, vb_h):
    """Parse one SVG path string; return (verts, codes), y flipped to y-up."""
    toks = _tokenize(d)
    verts, codes = [], []
    i = 0
    cx = cy = 0.0
    sx0 = sy0 = 0.0
    last_c2 = None
    cmd = None

    def _num():
        nonlocal i
        v = toks[i]
        i += 1
        return v

    while i < len(toks):
        if isinstance(toks[i], str):
            cmd = toks[i]
            i += 1
        rel = cmd.islower()
        c = cmd.upper()
        if c == "M":
            x, y = _num(), _num()
            if rel:
                x += cx
                y += cy
            cx, cy = x, y
            sx0, sy0 = cx, cy
            verts.append((cx, vb_h - cy))
            codes.append(Path.MOVETO)
            cmd = "l" if rel else "L"  # implicit repeats become lineto
        elif c in ("L", "H", "V"):
            if c == "L":
                x, y = _num(), _num()
                if rel:
                    x += cx
                    y += cy
                cx, cy = x, y
            elif c == "H":
                x = _num()
                cx = cx + x if rel else x
            else:
                y = _num()
                cy = cy + y if rel else y
            verts.append((cx, vb_h - cy))
            codes.append(Path.LINETO)
        elif c in ("C", "S"):
            if c == "C":
                x1, y1, x2, y2, x, y = (_num() for _ in range(6))
                if rel:
                    x1 += cx
                    y1 += cy
                    x2 += cx
                    y2 += cy
                    x += cx
                    y += cy
            else:
                x2, y2, x, y = (_num() for _ in range(4))
                if rel:
                    x2 += cx
                    y2 += cy
                    x += cx
                    y += cy
                if last_c2 is not None:
                    x1, y1 = 2 * cx - last_c2[0], 2 * cy - last_c2[1]
                else:
                    x1, y1 = cx, cy
            verts += [(x1, vb_h - y1), (x2, vb_h - y2), (x, vb_h - y)]
            codes += [Path.CURVE4] * 3
            cx, cy = x, y
            continue
        elif c == "A":
            rx, ry, phi, laf, sf, x, y = (_num() for _ in range(7))
            if rel:
                x += cx
                y += cy
            for c1x, c1y, c2x, c2y, ex, ey in _arc_cubics(
                    cx, cy, rx, ry, phi, laf, sf, x, y):
                verts += [(c1x, vb_h - c1y), (c2x, vb_h - c2y), (ex, vb_h - ey)]
                codes += [Path.CURVE4] * 3
            cx, cy = x, y
        elif c == "Z":
            verts.append((sx0, vb_h - sy0))
            codes.append(Path.CLOSEPOLY)
            cx, cy = sx0, sy0
        else:
            raise ValueError(f"unsupported SVG command: {cmd}")
        last_c2 = None
    return verts, codes


def _icon_path(entry):
    verts, codes = [], []
    for d in entry["d"]:
        v, c = _parse_d(d, entry["h"])
        verts += v
        codes += c
    return Path(verts, codes)


ICON_PATHS = {n: (e["w"], e["h"], _icon_path(e)) for n, e in ICON_SVG.items()}

# ------------------------------------------------------------------- drawing
W, H = 7.16, 2.18
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0.36, H + 0.36)
ax.axis("off")

INK, SUB = "#1a1a1a", "#4d4d4d"
FLOW, GREEN, GRAY = "#3d3d3d", "#3a7d44", "#68727e"
LC = {"ALIGN": "#2a8c82", "POOL": "#5276a5", "SPLIT": "#b04a3a", "SEL": "#c9821e"}
YEL_BG, YEL_DK = "#fbf6ed", "#8f6a10"   # held-out band fill + dark amber label
GRN_BG, GRN_DK = "#eef5ee", "#2f6a38"   # pipeline band fill + dark green label


def rbox(x, y, w, h, fc, ec, lw=1.0, rs=0.045, ls="-", z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rs}",
                       fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=z)
    ax.add_patch(p)
    return p


def text(x, y, s, size, color=INK, weight="normal", ha="center", va="center",
         z=6):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
            ha=ha, va=va, zorder=z)


def text_width(s, size, weight="normal"):
    """Rendered width of a string in data units (1 unit = 1 inch)."""
    t = ax.text(0, -100, s, fontsize=size, fontweight=weight)
    bb = t.get_window_extent(fig.canvas.get_renderer())
    t.remove()
    return bb.width / fig.dpi


def icon_v(name, cx, cy, half_h, color, z=8):
    """Draw a vector icon centred at (cx, cy); all icons fit one height."""
    vbw, vbh, path = ICON_PATHS[name]
    s = 2 * half_h / vbh
    hw = half_h * vbw / vbh
    t = Affine2D().scale(s).translate(cx - hw, cy - half_h) + ax.transData
    ax.add_patch(PathPatch(path, transform=t, fc=color, ec="none", zorder=z))


def flow_arrow(x1, x2, y, color=FLOW, ms=8, lw=1.2):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>",
                                 mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0.5, shrinkB=0.5, zorder=4))


def leak_arrow(x, color, y_top=1.82, y_bot=1.27):
    # dashed shaft as a line + solid head as a separate patch, so the dash
    # pattern cannot fragment the arrowhead outline
    ax.plot([x, x], [y_top, y_bot + 0.105], ls=(0, (4, 2.4)), lw=1.4,
            color=color, zorder=4, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch((x, y_bot + 0.125), (x, y_bot),
                                 arrowstyle="-|>", mutation_scale=11, lw=1.4,
                                 color=color, shrinkA=0, shrinkB=0, zorder=5))


# ---------------- geometry ----------------
BY0, BY1 = 0.55, 1.27              # pipeline boxes vertical span
BW, GAP, X0 = 0.86, 0.14, 0.08
BX = [X0 + i * (BW + GAP) for i in range(6)]
MIDY = (BY0 + BY1) / 2             # 0.91
EVX0, EVX1 = 6.10, 7.08            # evaluate box
EVY0, EVY1 = 0.46, 2.42            # spans both band levels, clear of the bands
BAND_X0, BAND_X1 = 0.02, 6.05      # bands: margin left of Preprocess .. past L4 tab
YNY0, YNY1 = 1.74, 2.42            # held-out (yellow) band
GNY0, GNY1 = 0.46, 1.62            # pipeline (green) band, wraps its label
YEL_EC, GRN_EC = "#e6dabe", "#d3e3d4"   # soft thin band outlines

# ---------------- bands (the two colour fields ARE the boundary) -------------
rbox(BAND_X0, YNY0, BAND_X1 - BAND_X0, YNY1 - YNY0, YEL_BG, YEL_EC, lw=0.8,
     rs=0.07, z=0)
rbox(BAND_X0, GNY0, BAND_X1 - BAND_X0, GNY1 - GNY0, GRN_BG, GRN_EC, lw=0.8,
     rs=0.07, z=0)

# band labels: held-out at the yellow band's lower-left, pipeline at the green
# band's upper-left; both tinted to match their band
text(0.14, 1.955, "HELD-OUT SUBJECT $s$", 5.8, weight="bold", ha="left",
     color=YEL_DK)
text(0.14, 1.84, "evaluation only", 5.4, color=YEL_DK, ha="left")
text(0.14, 1.51, "TRAINING PIPELINE — CLEAN", 5.8, weight="bold", ha="left",
     color=GRN_DK)
text(0.14, 1.395, "outer training pool, $n-1$ subjects", 5.4, color=GRN_DK,
     ha="left")

# ---------------- pipeline stage boxes ----------------
stages = [
    dict(titles=[("Preprocess", 1.055, "l")],
         subs=[("band-pass 8\u201332 Hz", 0.923), ("4 s epochs", 0.823)],
         tag=None, ic="preprocess"),
    dict(titles=[("Euclidean", 1.06, "c"), ("alignment", 0.95, "c")],
         subs=[("per-subject", 0.828), ("whitening", 0.728)],
         tag=(None, "ALIGN"), ic="align"),
    dict(titles=[("Cut folds", 1.045, "c")],
         subs=[("subject-level", 0.923), ("LOSO", 0.823)],
         tag=(None, "SPLIT"), ic="split"),
    dict(titles=[("Standardizing", 1.06, "c"), ("scaler fit", 0.95, "c")],
         subs=[("z-score", 0.828), ("outer pool only", 0.728)],
         tag=(None, "POOL"), ic="normalize"),
    dict(titles=[("Train", 1.03, "l")],
         subs=[("EEGNet \u00b7 50 epochs", 0.898)],
         tag=None, ic="train"),
    dict(titles=[("Select", 1.06, "c"), ("checkpoint", 0.95, "c")],
         subs=[("stratified 80/20", 0.828), ("val \u00b7 outer pool", 0.728)],
         tag=(None, "SEL"), ic="select"),
]

TW, TH = 0.38, 0.20  # tab size
for bx, st in zip(BX, stages):
    rbox(bx, BY0, BW, BY1 - BY0, "white", "#9aa0a6", lw=1.0)
    if st["tag"]:
        tname, lname = st["tag"]
        # tab straddles the top border at the right corner: half in, half out
        tx = bx + BW - 0.38 + 0.06
        ty = BY1 - TH / 2
        rbox(tx, ty, TW, TH, LC[lname], "none", rs=0.035, z=5)
        text(tx + 0.035, ty + TH / 2, tname, 6.2, color="white",
             weight="bold", ha="left", z=7)
        icon_v(st["ic"], tx + 0.2575, ty + TH / 2, 0.055, "white")
    else:
        # grey icon + title centred as one group (measured text width)
        t0, ty0, _ = st["titles"][0]
        vbw, vbh, _ = ICON_PATHS[st["ic"]]
        ihw = 0.07 * vbw / vbh
        gw = 2 * ihw + 0.06 + text_width(t0, 6.3, "bold")
        x0 = bx + (BW - gw) / 2
        icon_v(st["ic"], x0 + ihw, ty0, 0.07, GRAY)
        text(x0 + 2 * ihw + 0.06, ty0, t0, 6.3, weight="bold", ha="left")
    for t, ty, mode in st["titles"]:
        if mode == "c":
            text(bx + BW / 2, ty, t, 6.3, weight="bold")
    for s, sy in st["subs"]:
        text(bx + BW / 2, sy, s, 5.4, color=SUB)

for i in range(5):
    flow_arrow(BX[i] + BW, BX[i + 1], MIDY)

# ---------------- leak chips + crossing arrows ----------------
CHW = 0.78
chips = [
    (None, "ALIGN", "own signals", "no labels", BX[1] + BW / 2),
    (None, "SPLIT", "labels + labelled", "train trials", BX[2] + BW / 2),
    (None, "POOL", "pooled statistics", "in scaler fit", BX[3] + BW / 2),
    (None, "SEL", "labels", "checkpoint choice", BX[5] + BW / 2),
]
for tname, lname, d1, d2, cx in chips:
    rbox(cx - CHW / 2, 1.82, CHW, 0.52, "white", LC[lname], lw=1.2, rs=0.04, z=3)
    heading = lname if tname is None else f"{tname} · {lname}"
    text(cx, 2.225, heading, 6.3, color=LC[lname], weight="bold")
    text(cx, 2.095, d1, 5.2, color=SUB)
    text(cx, 1.98, d2, 5.2, color=SUB)
    leak_arrow(cx, LC[lname])

# ---------------- evaluate box: the permitted crossing ----------------
rbox(EVX0, EVY0, EVX1 - EVX0, EVY1 - EVY0, "white", GREEN, lw=1.3, z=2)
ecx = (EVX0 + EVX1) / 2  # 6.59
rbox(6.22, 1.62, 0.74, 0.24, GREEN, "none", rs=0.035, z=5)
ax.plot([6.315, 6.340], [1.745, 1.723], color="white", lw=0.9, zorder=7,
        solid_capstyle="round")
ax.plot([6.340, 6.400], [1.723, 1.785], color="white", lw=0.9, zorder=7,
        solid_capstyle="round")
text(6.425, 1.74, "PERMITTED", 5.6, color="white", weight="bold", ha="left", z=7)
text(ecx, 1.48, "Evaluate", 6.8, weight="bold")
text(ecx, 1.32, "on held-out subject $s$", 5.4, color=SUB)
text(ecx, 1.20, "the only permitted", 5.4, color=SUB)
text(ecx, 1.08, "boundary crossing", 5.4, color=SUB)
flow_arrow(BX[5] + BW, EVX0, MIDY)

# The in-figure legend was removed: the caption carries the same key,
# and the height it cost pushed the paper past four pages.

fig.savefig("fig1.pdf", format="pdf")
fig.savefig("fig1_preview.png", dpi=200)
print("saved")
