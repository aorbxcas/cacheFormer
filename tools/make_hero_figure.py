#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把仓库里已有的对比图拼成一张"证据图"（2×2），供论文/汇报直接引用。

四个面板全部来自**已有产物**，不做任何重新渲染：
  (a) 完整 RF 参考        output/cache_compare_cbox/cbox_f000_ref.png
  (b) 三角级缓存（负结果） output/cache_compare_cbox/cbox_f000_cache.png   ← PSNR 12~13 dB
  (c) 仅 Direct（无 GI）   tmp/renders_video/cbox-orbit/runtime_direct/frames/frame_000.png
  (d) CacheFormer         tmp/renders_video/cbox-orbit/cacheformer/frames/frame_000.png

用法：python tools/make_hero_figure.py [--out out/report_figs/fig5_evidence.png]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT = "C:/Windows/Fonts/msyh.ttc"

PANELS = [
    ("(a) 实验A：完整 RF（参考）", "output/cache_compare_cbox/cbox_f000_ref.png",
     "512²、VI+VD，质量锚点"),
    ("(b) 实验A：三角级缓存（负结果）", "output/cache_compare_cbox/cbox_f000_cache.png",
     "rel-L2 0.977~0.985、PSNR 12.2~13.2 dB"),
    ("(c) 实验B：仅 Direct（无间接光）", "tmp/renders_video/cbox-orbit/runtime_direct/frames/frame_000.png",
     "运行时直接光，990.75 ms/帧"),
    ("(d) 实验B：CacheFormer（VI 缓存+VD）", "tmp/renders_video/cbox-orbit/cacheformer/frames/frame_000.png",
     "VI 缓存 + VD，265.69 ms/帧（2.83×）"),
]

TILE = 360
PAD = 24
CAP_H = 64


def _font(size: int):
    for path in (FONT, "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> int:
    ap = argparse.ArgumentParser(description="拼装证据图（2×2）")
    ap.add_argument("--out", type=str, default="out/report_figs/fig5_evidence.png")
    args = ap.parse_args()

    W = PAD * 3 + TILE * 2
    H = PAD * 3 + (TILE + CAP_H) * 2 + 46
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    f_title = _font(22)
    f_cap = _font(15)
    f_sub = _font(13)

    d.text((PAD, 12), "CacheFormer 的两组对照：行内为同一帧，负结果与消融（比例已统一）", fill=(25, 25, 25), font=f_title)

    for i, (title, rel, sub) in enumerate(PANELS):
        p = ROOT / rel
        row, col = divmod(i, 2)
        x0 = PAD + col * (TILE + PAD)
        y0 = 46 + PAD + row * (TILE + CAP_H + PAD)
        if p.is_file():
            im = Image.open(p).convert("RGB")
            im = im.resize((TILE, TILE), Image.LANCZOS)
            canvas.paste(im, (x0, y0))
        else:
            d.rectangle([x0, y0, x0 + TILE, y0 + TILE], outline=(200, 80, 80), width=2)
            d.text((x0 + 12, y0 + 12), f"缺文件：{rel}", fill=(200, 80, 80), font=f_sub)
        d.rectangle([x0, y0, x0 + TILE, y0 + TILE], outline=(60, 60, 60), width=2)
        d.text((x0, y0 + TILE + 8), title, fill=(20, 20, 20), font=f_cap)
        d.text((x0, y0 + TILE + 30), sub, fill=(90, 90, 90), font=f_sub)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(f"[ok] {out}  ({canvas.size[0]}x{canvas.size[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
