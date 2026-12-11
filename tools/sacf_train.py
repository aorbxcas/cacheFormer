#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练 SACF 置信度场（冻结 RF，只训本模块）。

对应论文 4.4.3 的四项损失。数据由 tools/sacf_build_dataset.py 生成。

用法：
  python tools/sacf_train.py --selftest                      # 2 步自检（随机张量）
  python tools/sacf_train.py --data_dir data/sacf/cbox \
      --config sacf_profiles/default.json --out checkpoints/sacf
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, default_collate

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from renderformer.hybrid.sacf import (  # noqa: E402
    IN_CHANNELS,
    SACFConfidence,
    SACFNet,
    count_params,
    sacf_losses,
    save_sacf,
)
from renderformer.hybrid.sacf_data import SACFDataset  # noqa: E402


def _load_config(path: str | None) -> Dict:
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _split(files: List[Path], val_ratio: float) -> Tuple[List[Path], List[Path]]:
    """按场景分组切分：同名场景的所有帧必须同侧，否则相邻帧泄漏。"""
    scenes: Dict[str, List[Path]] = {}
    for f in files:
        scene = f.parent.name
        scenes.setdefault(scene, []).append(f)
    keys = sorted(scenes)
    n_val = max(1, int(round(len(keys) * val_ratio))) if len(keys) > 1 else 0
    val_keys = set(keys[-n_val:]) if n_val else set()
    train = [f for k in keys if k not in val_keys for f in scenes[k]]
    val = [f for k in keys if k in val_keys for f in scenes[k]]
    return train, val


def _step(net, batch, device, weights) -> Tuple[torch.Tensor, Dict[str, float]]:
    feats = batch["features"].to(device)
    direct = batch["direct"].to(device)
    i_warp = batch["i_warp"].to(device)
    i_true = batch["i_true"].to(device)
    ref = batch["ref"].to(device)
    edge = batch["edge"].to(device)
    alpha = torch.sigmoid(net(feats))
    fused = direct + alpha * i_warp
    return sacf_losses(
        alpha, fused, ref, i_warp, i_true, edge,
        w_main=weights["main"], w_conf=weights["conf"], w_sup=weights["sup"],
        w_smooth=weights["smooth"], w_edge=weights["edge"],
        conf_tau=weights["tau"],
    )


def _collate(items):
    return default_collate([vars(item) for item in items])


def _selftest() -> int:
    torch.manual_seed(0)
    net = SACFNet()
    n_param = count_params(net)
    assert n_param < 500_000, f"参数量 {n_param} 超过 0.5M"
    batch = {
        "features": torch.rand(2, IN_CHANNELS, 32, 32),
        "direct": torch.rand(2, 3, 32, 32) * 0.5,
        "i_warp": torch.rand(2, 3, 32, 32) * 0.3,
        "i_true": torch.rand(2, 3, 32, 32) * 0.3,
        "ref": torch.rand(2, 3, 32, 32) * 0.8,
        "edge": torch.rand(2, 1, 32, 32),
    }
    weights = {"main": 1.0, "conf": 0.5, "sup": 0.5, "smooth": 0.05, "edge": 0.05, "tau": 2.0}
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    p0 = next(net.parameters()).detach().clone()
    for step in range(2):
        loss, parts = _step(net, batch, torch.device("cpu"), weights)
        assert torch.isfinite(loss), parts
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        print(f"[step {step}] loss={parts['loss']:.4f} main={parts['main']:.4f} "
              f"sup={parts['sup']:.4f} α={parts['alpha_mean']:.3f}")
    assert not torch.allclose(p0, next(net.parameters()).detach()), "参数没更新"
    # 前向形状 + 值域
    with torch.no_grad():
        a = torch.sigmoid(net(batch["features"]))
    assert a.shape == (2, 1, 32, 32) and a.min() >= 0 and a.max() <= 1
    print(f"[selftest] SACF 训练链路通过（参数量 {n_param/1e3:.1f}K）")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Train SACF confidence field")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data_dir", type=str, nargs="+", default=None)
    ap.add_argument("--config", type=str, default="sacf_profiles/default.json")
    ap.add_argument("--out", type=str, default="checkpoints/sacf")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--base", type=int, default=None, help="U-Net 基础通道数（默认 32）")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
    if not args.data_dir:
        ap.error("--data_dir 必填（或 --selftest）")
    torch.manual_seed(args.seed)

    cfg = _load_config(args.config)
    train_cfg = cfg.get("train", {})
    loss_cfg = cfg.get("loss", {})
    epochs = args.epochs or int(train_cfg.get("epochs", 40))
    batch_size = args.batch_size or int(train_cfg.get("batch_size", 4))
    lr = args.lr or float(train_cfg.get("lr", 3e-4))
    base = args.base or int(cfg.get("net", {}).get("base", 32))
    weights = {
        "main": float(loss_cfg.get("w_main", 1.0)),
        "conf": float(loss_cfg.get("w_conf", 0.5)),
        "sup": float(loss_cfg.get("w_sup", 0.5)),
        "smooth": float(loss_cfg.get("w_smooth", 0.05)),
        "edge": float(loss_cfg.get("w_edge", 0.05)),
        "tau": float(loss_cfg.get("conf_tau", 2.0)),
    }
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    ds = SACFDataset(args.data_dir)
    train_files, val_files = _split(ds.files, args.val_ratio)
    print(f"[sacf] 样本总数 {len(ds.files)} → train {len(train_files)} / val {len(val_files)}")
    if not train_files:
        raise SystemExit("训练集为空")

    def _make_ds(files: List[Path]):
        """复用 SACFDataset 的读取逻辑，只替换文件列表。"""
        d = SACFDataset.__new__(SACFDataset)
        d.files = list(files)
        d.manifest = ds.manifest
        return d

    tr_ds, va_ds = _make_ds(train_files), (_make_ds(val_files) if val_files else None)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=args.num_workers,
                           collate_fn=_collate, drop_last=False)
    va_loader = (
        DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=args.num_workers,
                   collate_fn=_collate)
        if va_ds else None
    )

    net = SACFNet(in_channels=IN_CHANNELS, base=base).to(device)
    print(f"[sacf] 参数量 {count_params(net)/1e3:.1f}K，device={device}")
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    history: List[Dict] = []
    best_val = float("inf")
    best_path = out_dir / "best.pt"

    for epoch in range(1, epochs + 1):
        net.train()
        t0 = time.perf_counter()
        tr_loss, tr_parts = 0.0, {}
        n_batch = 0
        for batch in tr_loader:
            loss, parts = _step(net, batch, device, weights)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss)
            n_batch += 1
            tr_parts = parts
        sched.step()
        tr_loss /= max(1, n_batch)

        val_loss = float("nan")
        if va_loader is not None:
            net.eval()
            with torch.no_grad():
                acc, nb = 0.0, 0
                for batch in va_loader:
                    loss, _ = _step(net, batch, device, weights)
                    acc += float(loss)
                    nb += 1
                val_loss = acc / max(1, nb)

        rec = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "val_loss": val_loss,
            "alpha_mean": tr_parts.get("alpha_mean", float("nan")),
            "sec": round(time.perf_counter() - t0, 2),
        }
        history.append(rec)
        print(f"[{epoch:03d}] train={tr_loss:.5f} val={val_loss:.5f} "
              f"α={rec['alpha_mean']:.3f} {rec['sec']}s")

        score = val_loss if val_loss == val_loss else tr_loss
        if score < best_val:
            best_val = score
            conf = SACFConfidence(net=net)
            save_sacf(conf, best_path, meta={"epoch": epoch, "val_loss": score, "weights": weights})
            print(f"[{epoch:03d}] 保存 {best_path}")

    conf = SACFConfidence(net=net)
    save_sacf(conf, out_dir / "last.pt", meta={"epoch": epochs, "weights": weights})
    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"[sacf] 完成：{out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
