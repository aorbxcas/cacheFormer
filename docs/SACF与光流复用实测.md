# SACF 与光流复用实现及实测

## 推理管线

两项功能已接入 `PrunedIndirectPipeline.render()`。刷新帧执行 RenderFormer，并缓存关键帧的相机参数、深度、直接光 D 和间接光代理 I = max(N − D, 0)。跳过帧由项目的 lite 渲染器生成当前视角的直接光和深度。RenderFormer 权重保持冻结。

光流路径分别用当前帧和关键帧深度计算双向位移。可选的 FlowNet 输入两帧的深度、RGB、深度推导法线和解析位移，在深度不连续处预测像素位移残差。从当前帧出发往返映射，偏差超过阈值、越界或缺少深度支持时，丢弃对应的历史采样。较小的空洞可用附近有效像素做 push-pull 填充。超过整帧空洞阈值时，回退到神经刷新。

跳过帧按 D + α(x) × I_warp 合成。全局对照使用 α = 1。启发式按深度、法线的局部梯度和像素位移降低权重。学习式 SACF 使用 11 通道输入，包含当前帧深度、法线、筛选后的采样位移、重投影间接光及其亮度梯度。推理使用当前帧的直接光和深度，SACF 的监督参考在离线生成样本时计算。

以下 C1 管线示例加载两套实验权重。两套权重使用关闭直接光自动尺度对齐的数据训练，示例沿用该设置。单独使用启发式置信度时，将 `alpha_mode` 设为 `"heuristic"` 并省略 `sacf_checkpoint`。使用全分辨率解析光流时，省略 `flow_checkpoint` 并设 `flow_depth_scale=1.0`。

```python
from renderformer.c1.pruned_pipeline import PrunedIndirectPipeline
from renderformer.hybrid.runtime_direct.factory import create_runtime_direct_renderer

pipe = PrunedIndirectPipeline(
    rf_pipeline,
    direct_renderer=create_runtime_direct_renderer(backend="lite"),
    direct_mode="always",
    auto_align_direct=False,
    depth_mode="raycast",
    warp_mode="flow",
    flow_depth_scale=0.5,
    flow_checkpoint="out/temporal_learning/flow/best.pt",
    alpha_mode="sacf",
    sacf_checkpoint="out/temporal_learning/sacf/best.pt",
)
result = pipe.render(triangles, texture, mask, vn, c2w, fov, resolution=128)
```

## 数据与训练

- 使用 RTX 4060、CUDA PyTorch、SDPA、128×128、FP16 RenderFormer 和 lite 渲染器。模型沿用 [消融实验](消融实验结果.md) 的固定 revision。
- 每个场景生成 36 帧，其中每三帧组成一组，后两帧与组首关键帧配对。训练场景为 `cbox`、`crystals`，验证为 `shader-ball`，留出测试为 `room`、`tree`。模型选择使用验证集。
- FlowNet 共使用 96 个有方向的训练帧对和 48 个验证帧对。全分辨率深度生成可见区域的几何位移目标。将输入深度降到 64×64 并放回 128×128，保留原尺寸 RGB，用相同粗深度比较解析和学习位移。训练时用解析位移误差加权，着重优化先验误差大的像素。降采样用于控制深度精度，基准仍包含当前帧的全分辨率辅助渲染开销。
- SACF 用两种光流分别生成样本，得到 96 个训练样本和 48 个验证样本。间接光参考来自逐帧 RenderFormer 减去 lite 直接光的非负残差。损失包含最终 HDR 重建、错误历史的置信度惩罚、按重投影误差构造的置信度监督及空间正则。训练 24 轮，第 22 轮取得最低验证损失 0.06333。配置见 `sacf_profiles/skip_reprojection.json`。

## 复现

在仓库根目录运行。若缺少场景 H5 或 RenderFormer 权重，先生成场景并下载固定版本的权重。

```powershell
$env:ATTN_IMPL = 'sdpa'
$py = '.venv/Scripts/python.exe'
& $py tools/build_scene_h5.py --scenes cbox,crystals,shader-ball,room,tree
hf download microsoft/renderformer-v1.1-swin-large config.json model.safetensors --revision d45d4531548a809ab8e5eb474cc7d89be3f90b34 --local-dir tmp/ablation_verified
& $py tools/temporal_training_data.py frames --scenes cbox crystals shader-ball room tree --out out/temporal_learning/frames
& $py tools/flow_train.py --train cbox crystals --val shader-ball --test room tree --epochs 40
& $py tools/temporal_training_data.py sacf --scenes cbox crystals shader-ball --out out/temporal_learning/sacf_data --flow-checkpoint out/temporal_learning/flow/best.pt
& $py tools/sacf_train.py --data_dir out/temporal_learning/sacf_data --config sacf_profiles/skip_reprojection.json --out out/temporal_learning/sacf
& $py tools/benchmark_temporal_learning.py
& $py tools/benchmark_warp_modes.py --selftest
```

训练输出保存到 `out/temporal_learning/flow/best.pt` 和 `out/temporal_learning/sacf/best.pt`。训练报告分别为 `flow/metrics.json` 和 `sacf/history.json`。基准的配置、逐帧明细与场景汇总分别保存到 `benchmark/config.json`、`benchmark/frames.csv`、`benchmark/summary.csv`，均相对于 `out/temporal_learning`。

## 实验结果

在 CPU 自检中，用前景细长遮挡条、背景平面和横向移动的相机生成深度。双向检查剔除了测试区域的 960/960 个新露出背景像素，并保留了 2,320/2,400 个两帧共视的背景像素。判据还检查边界和深度支持，因此会丢弃部分有几何对应的像素。自检也覆盖了当前帧深度完全缺失时清空历史采样并触发刷新。

FlowNet 验证集的平均端点误差（EPE）从 0.1282 像素降至 0.1255 像素。按验证集结果选择第 39 轮权重。两个留出场景共 96 个有方向的帧对，结果如下。边缘像素由全分辨率深度与法线梯度标记，两个方法在相同的 1,168,548 个可见像素上评分，其中 141,886 个为边缘像素。

| 光流 | 留出集 EPE（像素） | 边缘 EPE（像素） |
| --- | ---: | ---: |
| 粗深度解析光流 | 0.0713 | 0.3325 |
| FlowNet 残差 | 0.1067 | 0.4605 |

端到端基准采用两个留出场景，每个场景两条 36 帧轨迹（平滑与突发）。每条轨迹的六种配置共用同样的 12 个刷新帧，跳过帧的参考为逐帧 RenderFormer 的线性 HDR。固定刷新用于量化光流和置信度的影响。实际管线仍可在空洞或转角超过阈值时刷新。

基准共记录 864 帧，其中 576 帧跳过 RenderFormer。学习式 SACF 在全部 192 个启用该模块的跳过帧上收到完整的 11 通道特征。下表对每种配置的 96 个跳过帧汇总。P95 从各帧的 HDR 平均绝对误差（absL1）计算。空洞比例表示填充前被判据拒绝的像素比例。计时为每组预热后单次运行的均值，包含当前帧 lite 渲染。

| 光流与融合配置 | 跳过帧 absL1 | 跳过帧 P95 | 填充前空洞比例 | 跳过帧耗时（ms） | 全帧耗时（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全深度解析，α = 1 | 0.08063 | 0.10979 | 21.56% | 277.16 | 318.59 |
| 粗深度解析，α = 1 | 0.08181 | 0.11098 | 22.06% | 277.02 | 318.48 |
| 粗深度解析 + 启发式 α | 0.10113 | 0.13488 | 22.06% | 282.00 | 324.21 |
| 粗深度解析 + SACF | 0.08387 | **0.10306** | 22.06% | 278.53 | 319.29 |
| FlowNet，α = 1 | 0.08122 | 0.11325 | 21.53% | 279.07 | 319.81 |
| FlowNet + SACF | 0.08351 | 0.10403 | 21.53% | 280.62 | 320.92 |

在粗深度解析光流下，学习式 SACF 的平均误差比启发式低 17.1%。与固定 α = 1 比较，平均误差上升 2.5%，P95 下降 7.1%。尾部收益主要出现在突发轨迹。`room` 的 P95 从 0.13639 降至 0.13032，`tree` 从 0.10694 降至 0.09777。全深度解析光流配合固定 α 得到最低平均误差 0.08063。

FlowNet 相对同样使用粗深度的解析光流，平均 HDR 误差从 0.08181 小幅降至 0.08122，P95 从 0.11098 升至 0.11325。填充前的空洞比例减少 0.53 个百分点，这个指标只反映筛选保留了更多采样。结合留出集整体及边缘 EPE 的上升，当前结果不足以证明学习光流改善了薄结构和遮挡边缘的位移估计。全分辨率深度生成的位移标签只覆盖可建立对应的区域。对新露出的区域，当前实现仍依靠历史拒绝、空洞填充及整帧刷新处理。上述结果限于两个静态留出场景、相机运动和 128×128 分辨率。
