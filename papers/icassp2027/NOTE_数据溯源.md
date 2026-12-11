# ICASSP 稿数据溯源说明（勿直接引用）

> 用途：防止把 `cacheformer_icassp.tex` 表 1–3 的数字直接搬进学位论文。
> 结论：**表 1（tab:cbox）、表 2（tab:static）、表 3（tab:fail）在当前磁盘上都不可复现**，
> 其中表 2、表 3 连结果目录都不存在。

---

## 1. 逐表核对

### 表 1 `tab:cbox`（Cornell 动态 vs CF，7 用例）

| 稿中数字 | 磁盘现状 | 结论 |
|---|---|---|
| `orbit_only`：CF 1208.6 ms / L123 687.4 ms / 1.76× / absL1 0.0121 | `out/compare_multi_dynamic_vs_cf/cbox/orbit_only/report.json`：CF 269.0 / pruned 251.8 / 1.07× / absL1 0.0091 | 数字量级不同（旧配置、旧机器或旧管线） |
| `roughness_orbit`：2757.2 / 2295.1 / 1.20× / 0.0082 | 同目录：317.8 / 207.6 / 1.53× / 0.0072 | 不一致 |
| 其余 5 行 | 同目录均有对应 report | 数值均不同 |

全盘搜索 `1208.6`、`2757.2` 等字符串：**无任何文件命中**。

### 表 2 `tab:static`（静止相机材质动画，9 组，声称 ~3× vs RF）

- 目录里没有 `room/`、`tree/` 的**结果**文件（只有 `examples/room.json`、`examples/tree.json`；H5 直到本次才用 `tools/build_scene_h5.py` 构建出来）。
- 唯一接近的证据是 `tmp/renders_video/manifest_video.json`：RF 752.98 ms vs CF 265.69 ms（10 帧 cbox），即 **2.83× vs 完整 RF**，与稿中"ball/room/tree 九组 2.96–3.01×"不是同一实验。
- 结论：表 2 **没有数据支撑**，必须重跑。

### 表 3 `tab:fail`（大运动摘录，含 room/combined=0.1092、tree/combined=0.0830）

- 磁盘上不存在这两个数字，也不存在 room/tree 的 absL1 记录。
- 该表是论文 4.5 节"大运动失败"论证的全部依据 → **必须先重跑**（H5 已就绪）。

## 2. 可复现的那一份

`out/compare_multi_dynamic_vs_cf/SUMMARY.md`（5 场景 × 7 动态 = 35 用例）是当前唯一自洽的证据：

- 旧口径（含 warmup）：均值 **1.740×**，35/35 PASS；
- 稳态均值：**2.055×**；稳态 median 合成：**1.799×**（`out/compare_multi_dynamic_vs_cf/rescore/RESCORE.md`）；
- 有 5 个用例稳态合成 < 1×（`combined` 类，刷新比例 66.7%），需要在正文解释。

## 3. 处理建议

1. **不要修 ICASSP 稿的数字**（会议稿若已投出就保留原样，改稿另开分支）；
2. 学位论文一律引用 `RESCORE.md` + 新跑的消融/时间分解表；
3. 若必须在论文中引用会议稿结果，写"会议稿报告的是早期配置，本文统一用新口径重测"；
4. 表 2/表 3 重跑后再决定是否保留"~3× vs RF"和"大运动失败"这两个卖点。

## 4. 重跑命令

```bash
# 表 1/3 的替代：35 用例重打分
python tools/benchmark_metrics.py --scan out/compare_multi_dynamic_vs_cf

# 表 3：大转角边界（含 CF 参照与三联图）
python tools/build_scene_h5.py --scenes room,tree
python tools/benchmark_warp_modes.py --h5_file tmp/c1_scenes/room.h5 \
    --angles 0,10,20,30,40 --modes analytic,depth --with_cf --dump_images

# 表 2：完整 RF 基线（静止相机轨迹请把 --start_deg/--end_deg 设为相同值）
python tools/benchmark_full_rf.py --h5_file tmp/c1_scenes/cbox.h5 --split
```
