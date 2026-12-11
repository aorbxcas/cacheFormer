#!/usr/bin/env python3
"""Render cacheformer_figs.drawio pages to PNG for LaTeX includegraphics."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SRC = Path(r"d:\DevProject\ForkPro\cacheFormer\papers\icassp2027\figures\cacheformer_figs.drawio")
OUT_DIR = SRC.parent
SCALE = 2  # retina


def parse_color(style: str, key: str, default: str) -> str:
    m = re.search(rf"{key}=(#[0-9A-Fa-f]{{6}})", style or "")
    return m.group(1) if m else default


def parse_style(style: str) -> dict:
    style = style or ""
    return {
        "fill": parse_color(style, "fillColor", "#FFFFFF"),
        "stroke": parse_color(style, "strokeColor", "#000000"),
        "font_color": parse_color(style, "fontColor", "#000000"),
        "font_size": int(re.search(r"fontSize=(\d+)", style).group(1)) if re.search(r"fontSize=(\d+)", style) else 11,
        "rounded": "rounded=1" in style,
        "rhombus": "rhombus" in style,
        "text": "text;" in style or style.startswith("text"),
        "bold": "fontStyle=1" in style,
    }


def get_font(size: int, bold: bool = False):
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\times.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size * SCALE)
            except OSError:
                pass
    return ImageFont.load_default()


def draw_wrapped(draw, text, xy, font, fill, box_w, box_h, align="center"):
    text = (text or "").replace("&#xa;", "\n").replace("<br/>", "\n")
    lines = text.split("\n")
    # measure
    line_hs = []
    line_ws = []
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        line_ws.append(bbox[2] - bbox[0])
        line_hs.append(bbox[3] - bbox[1])
    total_h = sum(line_hs) + max(0, len(lines) - 1) * 2 * SCALE
    y = xy[1] + (box_h - total_h) / 2
    for ln, w, h in zip(lines, line_ws, line_hs):
        if align == "right":
            x = xy[0] + box_w - w - 4 * SCALE
        elif align == "left":
            x = xy[0] + 4 * SCALE
        else:
            x = xy[0] + (box_w - w) / 2
        draw.text((x, y), ln, font=font, fill=fill)
        y += h + 2 * SCALE


def render_page(diagram, out_path: Path, page_w: int, page_h: int):
    root = diagram.find(".//root")
    cells = {c.get("id"): c for c in root.findall("mxCell")}
    W, H = page_w * SCALE, page_h * SCALE
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    # vertices first
    vertices = []
    edges = []
    for cid, cell in cells.items():
        if cell.get("vertex") == "1":
            vertices.append(cell)
        elif cell.get("edge") == "1":
            edges.append(cell)

    geom = {}
    for cell in vertices:
        g = cell.find("mxGeometry")
        if g is None:
            continue
        x = float(g.get("x", 0)) * SCALE
        y = float(g.get("y", 0)) * SCALE
        w = float(g.get("width", 40)) * SCALE
        h = float(g.get("height", 20)) * SCALE
        geom[cell.get("id")] = (x, y, w, h)
        st = parse_style(cell.get("style", ""))
        val = cell.get("value") or ""
        # strip simple html
        val = re.sub(r"<[^>]+>", "", val)
        font = get_font(st["font_size"], st["bold"])
        if st["text"]:
            align = "right" if "align=right" in (cell.get("style") or "") else "left"
            draw_wrapped(draw, val, (x, y), font, st["font_color"], w, h, align=align)
            continue
        if st["rhombus"]:
            pts = [(x + w / 2, y), (x + w, y + h / 2), (x + w / 2, y + h), (x, y + h / 2)]
            draw.polygon(pts, fill=st["fill"], outline=st["stroke"])
        else:
            r = 8 * SCALE if st["rounded"] else 0
            draw.rounded_rectangle([x, y, x + w, y + h], radius=r, fill=st["fill"], outline=st["stroke"], width=max(1, SCALE))
        draw_wrapped(draw, val, (x, y), font, "#000000", w, h)

    def anchor(box, ex, ey):
        x, y, w, h = box
        return x + ex * w, y + ey * h

    for cell in edges:
        style = cell.get("style") or ""
        src = geom.get(cell.get("source"))
        tgt = geom.get(cell.get("target"))
        if not src or not tgt:
            continue
        # exit/entry
        em = re.search(r"exitX=([0-9.]+);exitY=([0-9.]+)", style)
        nm = re.search(r"entryX=([0-9.]+);entryY=([0-9.]+)", style)
        ex = float(em.group(1)) if em else 1.0
        ey = float(em.group(2)) if em else 0.5
        nx = float(nm.group(1)) if nm else 0.0
        ny = float(nm.group(2)) if nm else 0.5
        # default orthogonal middle connections
        if not em:
            # choose side toward target
            sx, sy, sw, sh = src
            tx, ty, tw, th = tgt
            if abs((sx + sw / 2) - (tx + tw / 2)) > abs((sy + sh / 2) - (ty + th / 2)):
                if sx < tx:
                    ex, ey, nx, ny = 1, 0.5, 0, 0.5
                else:
                    ex, ey, nx, ny = 0, 0.5, 1, 0.5
            else:
                if sy < ty:
                    ex, ey, nx, ny = 0.5, 1, 0.5, 0
                else:
                    ex, ey, nx, ny = 0.5, 0, 0.5, 1
        p0 = anchor(src, ex, ey)
        p1 = anchor(tgt, nx, ny)
        pts = [p0]
        g = cell.find("mxGeometry")
        if g is not None:
            arr = g.find("Array")
            if arr is not None:
                for pt in arr.findall("mxPoint"):
                    pts.append((float(pt.get("x", 0)) * SCALE, float(pt.get("y", 0)) * SCALE))
        pts.append(p1)
        # orthogonal simplify if no waypoints: route via mid
        if len(pts) == 2:
            (x0, y0), (x1, y1) = pts
            if abs(x0 - x1) > 1 and abs(y0 - y1) > 1:
                pts = [(x0, y0), (x1, y0), (x1, y1)] if abs(x1 - x0) > abs(y1 - y0) else [(x0, y0), (x0, y1), (x1, y1)]
        draw.line(pts, fill="#333333", width=max(2, SCALE))
        # arrow head
        if "endArrow=none" not in style:
            x1, y1 = pts[-1]
            x0, y0 = pts[-2]
            import math
            ang = math.atan2(y1 - y0, x1 - x0)
            s = 7 * SCALE
            a1 = (x1 - s * math.cos(ang - 0.4), y1 - s * math.sin(ang - 0.4))
            a2 = (x1 - s * math.cos(ang + 0.4), y1 - s * math.sin(ang + 0.4))
            draw.polygon([ (x1, y1), a1, a2 ], fill="#333333")
        label = cell.get("value")
        if label:
            label = re.sub(r"<[^>]+>", "", label)
            mx = sum(p[0] for p in pts) / len(pts)
            my = sum(p[1] for p in pts) / len(pts) - 8 * SCALE
            font = get_font(10)
            draw.text((mx, my), label, font=font, fill="#333333")

    # crop whitespace (RGB white is opaque; getbbox keeps full canvas)
    pix = img.load()
    minx, miny, maxx, maxy = W, H, 0, 0
    bg = (255, 255, 255)
    for y in range(H):
        for x in range(W):
            if pix[x, y] != bg:
                if x < minx:
                    minx = x
                if y < miny:
                    miny = y
                if x > maxx:
                    maxx = x
                if y > maxy:
                    maxy = y
    if maxx >= minx and maxy >= miny:
        pad = 12 * SCALE
        img = img.crop(
            (
                max(0, minx - pad),
                max(0, miny - pad),
                min(W, maxx + pad + 1),
                min(H, maxy + pad + 1),
            )
        )
    img.save(out_path, dpi=(150 * SCALE, 150 * SCALE))
    print("wrote", out_path, img.size)


def main():
    # Prefer user Downloads copy if newer
    dl = Path(r"c:\Users\aorb\Downloads\cacheformer_figs.drawio")
    src = dl if dl.exists() else SRC
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # copy into repo
    if dl.exists():
        SRC.write_bytes(dl.read_bytes())

    tree = ET.parse(src)
    root = tree.getroot()
    outs = [
        ("Fig1-Pipeline", "fig_pipeline.png", 1100, 520),
        ("Fig2-L3-Refresh", "fig_l3.png", 700, 700),
    ]
    for name, fname, pw, ph in outs:
        diagram = None
        for d in root.findall("diagram"):
            if d.get("name") == name:
                diagram = d
                break
        if diagram is None:
            raise SystemExit(f"missing diagram {name}")
        render_page(diagram, OUT_DIR / fname, pw, ph)


if __name__ == "__main__":
    main()
