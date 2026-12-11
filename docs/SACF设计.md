# SACF：空间自适应置信度场（设计与实现说明）

> 对应论文 4.4 节；代码 `renderformer/hybrid/sacf.py`、`renderformer/hybrid/sacf_data.py`、
> `renderformer/hybrid/confidence.py`；工具 `tools/sacf_build_dataset.py`、`tools/sacf_train.py`、`tools/sacf_eval.py`
>
> 跳过帧的接口、训练权重与留出场景结果见 [SACF 与光流复用实测](SACF与光流复用实测.md)。下文保留原设计和其中的验收指标。

---

## 1. 先修正 baseline（写论文前必须改的一句）

现有稿件写"现状：α 是一帧一个全局标量"。**这与代码不符**：`hybrid/confidence.py` 早已实现逐像素启发式 α（H3：梯度 + violation 加权 sigmoid）。因此 4.4.1 的问题陈述应改为：

> 现状有两个层次：① 全局标量 α（`HybridProfile.fixed_alpha`）；② 逐像素启发式 α（H3，手工权重、不可训练）。两者都无法根据"warp 间接光在何处不可靠"自适应分配信任。

对照实验也必须是**三方**：`global` / `heuristic` / `sacf`。`tools/sacf_eval.py` 已按此实现，并额外给一个不可实现的 `oracle`（逐像素最小二乘上界）作为参照。

## 2. 输入特征（11 通道）

| 通道 | 来源（当前，无 Blender） | 归一化 |
|---|---|---|
| depth ×1 | 直接光栅深度缓冲（`depth_mode=raycast`） | `clamp(d,0,20)/20` |
| normal ×3 | `normals_from_depth()` 由深度反投影求有限差分法线 | 单位向量 |
| motion ×2 | `motion_from_depth()` 由两帧深度 + 相机矩阵反投影 | 像素位移 / H |
| ∇L ×2 | 参考亮度梯度 | `sign·log1p(|g|)` |
| I_warp ×3 | 上一帧间接光按当前相机重投影 | `log1p(clamp(I,0))` |

**论文里要如实写**：当前是"深度反推的 GBuffer 代理"（`features_source="depth_derived"`），不是引擎原生 pass；接 Blender Eevee GBuffer 后只需替换 `pack_features` 的输入，网络结构不变。这一点正好衔接 4.3（GBuffer 导出）。

## 3. 网络与损失

- **网络**：4 级 U-Net，base=24，`GroupNorm + SiLU`，输出 1 通道 logit；**476 K 参数**（`count_params`），目标 < 0.5 M。
- **初始化**：head bias=2.0 → 初始 α≈0.88（接近"信任"，避免一上来就全关）。
- **损失**（`sacf_losses`）：

| 项 | 公式 | 作用 |
|---|---|---|
| main | `|D + α⊙I_warp − ref|` | 在 warp 有用的地方把 α 推大 |
| conf | `α·|I_warp − I_true|` | 惩罚"错误地信任" |
| sup | `|α − clip(1−err/(τ·mean_err))|` | 显式目标，防塌陷 |
| smooth | `|∇α|` | 抑制块状伪影 |
| edge | `(1−edge)·|∇α|` | 在深度/法线边缘允许突变 |

权重默认 `1.0 / 0.5 / 0.5 / 0.05 / 0.05`，`τ=2.0`，见 `sacf_profiles/default.json`。

## 4. 合成与接入

```
L = L_direct + α_map ⊙ I_buffer        # 逐像素 Hadamard
```

- 接入点：`HybridFusionPipeline`（`alpha_mode="sacf"`），`render()` 新增可选 `normal/motion/i_warp`；
- 若调用方没给 `i_warp`，`SACFConfidence` **自动退化到启发式**并在 meta 标 `alpha_features_partial=1`，保证不崩；
- `prev_alpha` 现在真正被传入（原来是死参数），`alpha_temporal_beta>0` 时做跨帧指数平滑（`TemporalConfidence`）。

## 5. 工作流

```bash
# 1) 造样本（每帧一次 RF + 一次 Direct，16 帧约 1–2 分钟）
python tools/sacf_build_dataset.py --h5_file tmp/c1_scenes/cbox.h5 --out data/sacf/cbox --num_frames 16

# 2) 训练（按场景切 train/val，避免相邻帧泄漏）
python tools/sacf_train.py --data_dir data/sacf/cbox --out checkpoints/sacf

# 3) 三方对比
python tools/sacf_eval.py --data_dir data/sacf/cbox --checkpoint checkpoints/sacf/best.pt --dump-alpha

# 4) 延迟
python tools/sacf_eval.py --bench --resolution 256
```

自检（不需要权重与数据）：`--selftest` 分别在各脚本里。

## 6. 验收指标

| 项 | 目标 | 当前状态 |
|---|---|---|
| 参数量 | < 0.5 M | 476 K ✅ |
| 单帧延迟 | < 5 ms @256²（GPU） | 待实测（`--bench`） |
| 大运动序列 absL1 | 相对 H3 下降 ≥ 15% | 见 [跳过帧端到端对照](SACF与光流复用实测.md#实验结果) |
| α_map 可视化 | 遮挡/边缘处变暗 | 待训练后看图 |

## 7. 已知局限

1. **特征来源**是深度反推，法线在薄几何/深度不连续处会错，可能限制 α 的分辨能力；
2. **标签**用 `err/(τ·mean_err)` 归一，场景内自洽但跨场景尺度不同 → 多场景训练时要按场景归一；
3. **训练数据规模**：单场景 16 帧只能验证链路，正式结论需要 ≥5 场景 × 16 帧；
4. **未做**：与 L2 门控的组合、时序一致性的定量指标（tLP 上的收益）。

## 8. 待补（不在本次范围）

- 用 Blender GBuffer 替换深度反推特征（依赖被排除的 3.5）；
- 在真实 Blender 视口里做在线评测（依赖被排除的 3.5）；
- 更大规模的跨场景泛化评测。
