# 光流遮挡感知 Warp：设计与实现说明

> 对应论文 4.5 节；代码 `renderformer/c1/depth_warp.py`（I3a）、`renderformer/c1/flow_warp.py`（I3b）、
> `renderformer/c1/pruned_pipeline.py`（`warp_mode` 接入）；工具 `tools/benchmark_warp_modes.py`

---

## 1. 问题：不是"没做遮挡"，而是"遮挡判据被关掉了"

代码里有深度一致性判据（`reproject.py:231-233`，`z_rel_tol`），但在实际跳过帧路径上被写死成 `-1`：

```python
# pruned_pipeline.py:415-419
if self.depth_mode == "raycast":
    depth_dst = warp_depth_forward(...)
    z_tol = -1.0        # 深度已由同一几何 warp，关闭苛刻遮挡测试以免大片误判成洞
else:
    depth_dst = analytic_plane_depth(...)
    z_tol = -1.0
```

所以论文 4.5.1 的正确陈述是：

> 现有实现用**过原点、法线朝相机的解析平面**近似深度；该近似下前后向深度一致性判据会把整片区域误判为空洞（填洞后出现锯齿），因此代码里只好把遮挡测试关闭（`z_tol=-1`）。遮挡感知缺失的**根因是深度来源**，不是判据本身。

这条陈述可以直接支撑"为什么先换深度、再谈光流"的技术路线。

## 2. 两级路线

| 级别 | 内容 | 是否需要训练 | 代码 |
|---|---|---|---|
| **I3a** | 真实深度前向溅射 → 前后向一致性 → push-pull 填洞 → 空洞率触发刷新 | 否 | `depth_warp.py` |
| **I3b** | 网络估计 dense flow → 前后向一致性 → 遮挡感知填充 | 是（权重待补） | `flow_warp.py` |

**当前可交付的定量结论只到 I3a**：I3b 的网络与训练接口已就位，但仓库没有权重；`flow` 模式默认走"解析光流"（`flow_from_geometry`），即用同一几何但换成光流接口搬图——它用于验证接口与消融，不构成"学习光流的收益"。

## 3. I3a 的三个组件

1. **`splat_depth`**：源帧深度前向溅射到目标帧，z-buffer 取最近者；**不用解析平面填洞**（与旧的 `warp_depth_forward` 的关键区别），保留空洞信号。
2. **`fwd_bwd_consistency`**：目标帧逐像素反投影到源帧，比较"期望视线距离"与"源深度图采样值"；相对误差 > `occ_tau`、越界、或目标深度为空 → 判为遮挡。
3. **`push_pull_fill`**：5 级金字塔 push-pull 填洞（粗层插值 + 细层已知值覆盖），比 3×3 膨胀 ×3 更适合大洞；`dilate` 保留为对照。

触发逻辑复用现有 `max_hole_ratio`：`hole_ratio > 0.35` 时返回 `need_retry`，由管线改判为强制刷新（`reason="hole_ratio"`）。

## 4. 接入方式（默认关闭）

```python
PrunedIndirectPipeline(
    ...,
    warp_mode="depth",     # analytic(默认，保持可复现) | depth | flow
    z_rel_tol=0.05,        # 深度一致性相对阈值（depth 模式生效）
    occ_tau=0.05,          # 遮挡判据阈值
    flow_occ_tau=2.0,      # 光流前后向一致性的像素阈值
    occ_fill="push_pull",  # none | dilate | push_pull
)
```

meta 新增字段：`warp_mode`、`occ_ratio`、`hole_ratio`、`fill_method`、`reproject_ms`，可直接进报告。

## 5. 验收与实验

```bash
# 纯几何自检（秒级，无模型）
python tools/benchmark_warp_modes.py --selftest

# 大转角边界：θ_hard = 仍满足 absL1<0.08 的最大转角
python tools/benchmark_warp_modes.py --h5_file tmp/c1_scenes/cbox.h5 \
    --angles 0,5,10,15,20,25,30,35,40 --modes analytic,depth,flow
```

输出 `out/warp_modes/warp_modes.json`，含每 (θ, mode) 的 absL1 / occ_ratio / hole_ratio / θ_hard。

预期（待实测填表）：analytic 的 θ_hard ≈ 25°（现有 `max_camera_rot_deg` 默认值），depth 应显著提高；若 depth 与 analytic 差距不大，说明瓶颈不在深度近似，需要检查 `direct_mode`（stub 下没有真实 Direct，误差会被掩盖）。

## 6. I3b 的监督来源（必须写清）

1. **伪标签**：用 `flow_from_geometry` 的解析流做自监督微调（等价于"网络拟合几何流"，收益有限，但能验证网络容量）；
2. **无监督**：warp 后亮度一致性 + 平滑项 + 前后向一致性；
3. **真值**（需 Blender，属于被排除的 3.5）：Cycles 的 motion pass。

## 6. 实现记录（已在真机验证）

用 `tmp/c1_scenes/cbox.h5` + 6 帧（每 3 帧刷新，`warp_mode=depth`）实测：

| 项 | 结果 |
|---|---|
| 刷新帧 | ~440 ms（RF ~290 ms + 深度 ~155 ms） |
| 跳过帧 | **~17 ms**（warp + 填洞），首个跳过帧 ~189 ms（kernel 预热） |
| 深度空洞率 | 18.5%（`depth_fill_ratio`） |
| 遮挡比例 | ~34%（`occ_ratio`），`hole_ratio` ≈ 9.8% → 不触发强制刷新 |

过程中修掉的两个坑（写进论文"实现"小节会加分）：

1. **前向溅射必然留洞**：`splat_depth` 在 256² 下命中率只有 ~66%，若直接拿它的空洞当"无效像素"，
   每个跳过帧都会被判成"洞太大 → 强制刷新"（实测每帧都刷新、加速比回落到 1×）。
   修正：空洞用 push-pull 补全**深度**（只补几何），遮挡判据只在真实命中像素上生效，
   `hole_ratio` 只统计"遮挡 + 越界"，`depth_fill_ratio` 单独记录。
2. **场景相机不能随便重摆**：新脚本原先用"包围球半径 × 倍数"重新生成 orbit 相机，
   对 cbox 这类"相机在盒外朝内"的场景会把相机放到盒子背面/过远处，直接光渲染出空图（深度 76% 为空）。
   修正：新增 `orbit_from_camera()`，用**刚体转台** `T(c)·Rz(θ)·T(−c)·c2w_base`，
   保证 θ=0 与原相机逐位一致，所有新脚本（SACF 造数据、消融、时间分解、RF 基线、warp 扫角）统一使用它。

## 7. 已知局限

- `flow` 模式目前是"解析光流"，**不能**在论文里声称"学习光流有效"；
- 遮挡判据依赖深度质量：`direct_mode=stub` 时深度来自 `depth_only` 渲染，薄几何处会有噪；
- push-pull 在超大洞（>50%）会糊，此时应直接触发刷新（阈值已接）；
- 没有做时序累积（这是 L1 历史缓冲的事，不在 4.5 范围）。

## 8. 待补

- I3b 训练脚本与权重（1 周）；
- 与 SACF 的联合消融：`warp_mode × alpha_mode` 的 3×3 表格（4.7 节需要）；
- Blender 端 motion pass 接入（依赖被排除的 3.5）。
