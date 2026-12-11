# Blender 桥接：设计与验证

> 对应论文 4.2（场景桥接）、4.3（Direct 跟帧与 GBuffer 导出）、4.3.4（异步调度）
> 代码：`blender_bridge/`；工具：`tools/blender_bridge_worker.py`、`tools/build_bridge_h5.py`、
> `tools/benchmark_bridge_parity.py`
> 环境：**Blender 5.2.1 LTS**（本机 `C:\Program Files\Blender Foundation\Blender 5.2`，Python 3.13）

---

## 1. 架构

```
Blender 场景 (.blend 或由 scene JSON 重建)
        │  scene_exporter（bpy）
        ▼
  scene_export.npz ──(venv: build_bridge_h5.py)──▶ *.h5 ──▶ RenderFormer
        │
        │  gbuffer_exporter（Eevee pass，逐 pass 渲染）
        ▼
  gbuffer/{depth,normal,diffuse_color,direct,image}.npy
        │  compositor（numpy）
        ▼
  L = D + α·I  →  PNG / 回贴
```

- `scene_exporter.py`：Blender → 张量（triangles/vn/13 通道 texture/mask + c2w/fov）
- `gbuffer_exporter.py`：Eevee pass → numpy
- `compositor.py`：线性空间合成 + tonemap（不依赖 PIL）
- `async_runner.py`：复用 `hybrid/scheduler.LatestFrameWorker`，用 `bpy.app.timers` 回主线程
- `addon.py`：N-panel + 两个算子（导出场景 / 后台刷新）
- `blender_manifest.toml`：4.2+ 扩展打包

## 2. 四个实现决策（都是被环境逼出来的，写进论文"实现"节）

| 决策 | 原因 |
|---|---|
| 先写 `.npz` 再转 `.h5` | Blender 自带 Python **没有 h5py**；导出端只依赖 bpy + numpy |
| 每个 pass 单独渲染一次 | Blender 5.x **没有 `CompositorNodeComposite`**，最终图由 `scene.compositing_node_group` 的 `NodeGroupOutput` 决定，只能"接哪个 pass 就渲染哪个" |
| Z pass 里 `≥1e6` 的值清零 | 未命中几何的像素 Z 是 `1e10`，不清零会污染重投影与上采样 |
| 颜色空间：颜色属性 linear→sRGB | Blender 颜色属性是线性光，RF 训练数据是 sRGB 编码 0–1；不做转换整图会偏暗（实测 absL1 0.149 → 修好后 0.00043） |

## 3. 验证结果（cbox，`examples/cbox.json` 重建）

命令：

```bash
# 1) 生成 split OBJ（与 to_h5 同源）
python scene_processor/convert_scene.py examples/cbox.json \
    --mesh_path tmp/bridge_test/cbox/mesh.obj --output_h5_path tmp/c1_scenes/cbox.h5
# 2) Blender 内导出
blender -b --factory-startup --python tools/blender_bridge_worker.py -- \
    --scene_json examples/cbox.json --split_dir tmp/bridge_test/cbox/split \
    --out_npz tmp/bridge_test/cbox/scene_export.npz \
    --gbuffer_dir tmp/bridge_test/cbox/gbuffer --resolution 256 --samples 16
# 3) 转 h5 并比对
python tools/build_bridge_h5.py --npz tmp/bridge_test/cbox/scene_export.npz \
    --out tmp/c1_scenes/cbox_bridge.h5
python tools/benchmark_bridge_parity.py --ref tmp/c1_scenes/cbox.h5 \
    --bridge tmp/c1_scenes/cbox_bridge.h5 --render
```

结果：

| 项 | 参考（to_h5） | 桥接（Blender） | 结论 |
|---|---|---|---|
| 三角形数 | 5633 | 5633 | ✅ |
| 包围盒 | `[-0.5,-0.5,-0.5] .. [0.5,0.5,2.162]` | 同 | ✅ 逐位一致 |
| 相机 | c2w / fov 37.5 | c2w 最大差 **7.55e-8** / 37.5 | ✅ |
| specular / roughness / normal / irradiance | — | 比值 **1.000** | ✅ 13 通道中 10 个完全一致 |
| diffuse | 0.268 | 0.268 | ✅（修正颜色空间后） |
| **RF 渲染 PSNR** | — | **61.00 dB**（absL1 `4.3e-4`） | ✅ 肉眼不可分 |
| 法线逐元素差 | — | 0.54 | ⚠️ 三角形顺序不同（渲染无影响），不要做逐三角对齐 |

> 结论：桥接层在"几何 + 材质 + 相机"三个维度上与原 H5 管线等价（PSNR 61 dB），
> 差异只来自三角形顺序与浮点累积。

### 3.1 `.blend` 回读路径（已验证结构，渲染有已知差异）

```
blender -b --python tools/blender_bridge_worker.py -- --scene_json ... --save_blend tmp/cbox.blend
blender -b --python tools/blender_bridge_worker.py -- --blend tmp/cbox.blend --out_npz ...
```

- 结构一致：5633 三角形、包围盒一致、diffuse/spec/rough/normal 与参考一致；
- **渲染会变黑**：`.blend` 里只有 `light_0` 一个真正的自发光面（emissive=1），其余物体 emissive=0；
  而仓库 H5 的 `irradiance` 通道其实承担了**环境光/辐照度**语义（cbox 参考值 ≈0.48 全图）。
  这是"物理自发光"与"RF 的环境项约定"之间的语义差，不是 bug。

**推荐的两种用法**：

| 场景 | 用法 |
|---|---|
| 复现论文/与 `to_h5` 对齐 | `--scene_json`（材质取自 JSON，含 irradiance/ambient 语义）→ 已验证 61 dB |
| 真实美术工程（`.blend`） | 在 .blend 里给物体显式设置 Emission（或加一个环境项的面片），否则 RF 看到的是"全黑场景" |

后续可做的桥接增强：把 Blender 的灯光（点/面光）**烘焙成自发光面片**再导出，或给 RF 增加一个
`ambient` 通道；这两条都写进 §6 限制。


## 4. GBuffer 验证（受光场景）

场景：地面 + 立方体 + 面光，64²，`export_gbuffer` 输出：

| pass | 统计 | 说明 |
|---|---|---|
| `depth` | min 0 / max 6.91 / 54.7% 为 0 | 已清掉 1e10 背景 |
| `depth_ray` | 由 Z 换算视线距离 | 供重投影用 |
| `normal` | [-1,1]，均值 0.31 | 世界空间法线 |
| `diffuse_color` | 均值 0.53 | 反照率 |
| `direct` | max 3.44，均值 1.02 | = Diffuse Direct + Glossy Direct |
| `image` | max 2.02 | Eevee 合成结果 |
| `indirect` | `max(image - direct, 0)` | Eevee 关闭 GI 时为 0（见限制） |

合成图 `L = D + α·I` 已能正确显示受光立方体与阴影（`tmp/bridge_test/gbuf_lit/composite.png`）。

## 5. 使用方式

**A. headless（推荐，可脚本化）**：见 §3 命令。`--gbuffer_dir` 可选。

**B. 插件**：
```
Blender → Preferences → Add-ons → Install… → 选 blender_bridge/addon.py（或打包 zip）
View3D → 侧栏 CacheFormer 面板
  [导出场景] 写 scene_export.npz + gbuffer/
  [刷新间接光] 后台跑 RF（最新帧优先，不阻塞视口），结果写 gbuffer/neural.npy
```
已在 5.2.1 内验证 `register()` 成功（`bpy.types.Scene.cacheformer` 存在）。

## 6. 限制（答辩前必须知道）

1. **没有逐帧视口回贴**：首版只做"导出 + 后台算一帧"，把结果写回 `.npy`/PNG；
   真正的"每帧把 I 贴回视口"需要 GPU 纹理回写（`bpy.data.images` 绑定 + 合成器贴图），是下一步。
2. **Eevee 关闭 GI 时 indirect 恒为 0**：`indirect = image − direct` 需要 Eevee 的
   raytracing/GI 打开，或者直接用 RF 的间接光覆盖；论文里要写清"间接光来自神经腿，不是 Eevee"。
3. **同一进程内 PyTorch 与 Blender 抢显存**：插件默认 `device=cpu`；要用 GPU 建议子进程 + socket。
4. **没有 motion vector pass**：Blender 有 `use_pass_vector`（已探测到），但首版未接；
   接上后可直接给 4.5 的光流做监督/初值。
5. **三角形顺序与 to_h5 不同**：不影响渲染，但不要写"逐三角一致"这类断言。
6. **`.blend` 的灯光不会被 RF 看到**：RF 只吃三角形 + 13 通道 texture，Blender 的点光/面光
   必须烘焙成自发光面片，否则场景是黑的（见 §3.1）。

## 7. 与论文的对应

| 论文章节 | 本实现 |
|---|---|
| 4.2.1 场景导出 | `scene_exporter.gather_scene`（bpy 遍历 → 张量） |
| 4.2.2 坐标系对齐 | `camera_to_c2w_fov`（矩阵直取，−Z 前/+Y 上）+ OBJ 导入 `forward_axis=Y, up_axis=Z` |
| 4.2.3 材质映射 | `material_map`（Principled → 13 通道；颜色空间转换） |
| 4.3.1 Eevee GBuffer | `gbuffer_exporter`（6 个 pass + 2 个派生） |
| 4.3.2 分辨率对齐与合成 | `compositor.compose`（线性空间，`D + α⊙I`） |
| 4.3.3 tonemap 对齐 | `compositor.tonemap_reinhard / linear_to_srgb` |
| 4.3.4 异步调度 | `async_runner`（`LatestFrameWorker` + `bpy.app.timers`） |
