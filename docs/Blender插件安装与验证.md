# Blender 插件：安装、启用与验证

> 已在本机 **Blender 5.2.1 LTS** 上完成安装并启用（2026-11-28）。
> 安装包：`dist/cacheformer_gi_bridge.zip`（源码在 `blender_addon/cacheformer_gi_bridge/`）
> 装到：`C:\Users\aorb\AppData\Roaming\Blender Foundation\Blender\5.2\scripts\addons\cacheformer_gi_bridge`

---

## 1. 怎么用（3 步）

1. **打开 Blender** → 按 `N` 打开侧栏 → 找到 **CacheFormer** 标签页。
2. 第一次用：把 **导出目录** 设成任意有写权限的目录；**venv Python** 指向
   `<repo>\.venv\Scripts\python.exe`；**设备** 选 `cuda`（默认 `cpu` 会慢 10 倍）。
3. 点 **导出场景** → 再点 **刷新间接光**；完成后结果在
   `<导出目录>/gbuffer/neural.npy`（HDR，float32，HWC）和 `neural_preview.png`（tonemap 预览）。

界面上只有四个关键控件：档位、α、显示模式、导出目录 + 两个按钮。

## 2. 安装方式（换机器时照做）

**A. 图形界面**：Preferences → Add-ons → 右上角 `Install…` → 选 `dist/cacheformer_gi_bridge.zip` → 勾选启用。

**B. 命令行**（本机用这条）：

```powershell
$bl = "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
& $bl --background --python-expr @"
import bpy
bpy.ops.preferences.addon_install(filepath=r'D:\DevProject\ForkPro\cacheFormer\dist\cacheformer_gi_bridge.zip')
bpy.ops.preferences.addon_enable(module='cacheformer_gi_bridge')
bpy.ops.wm.save_userpref()
"@
```

> 写 `AppData` 需要文件系统权限；本机是通过一次性放行写入配置目录完成的。

## 3. 它到底装了什么（架构上要知道的一件事）

装进 Blender 的只是一个 **壳**（`__init__.py`，约 4 KB）。它做三件事：

1. 读插件偏好里的 **仓库路径**（默认 `D:\DevProject\ForkPro\cacheFormer`，可用环境变量 `CACHEFORMER_REPO` 覆盖）；
2. 把仓库加进 `sys.path`；
3. 委托仓库里的 `blender_bridge/addon.py` 注册面板与算子。

**为什么不在插件里直接跑推理**：Blender 5.2 自带 Python 3.13 **没有 torch、也没有 h5py**（实测
`import torch` → ModuleNotFoundError）。所以"刷新间接光"按钮实际做的是：

```
Blender 主线程 ──spawn──▶ <repo>/.venv/Scripts/python.exe tools/run_rf_from_npz.py
                              （加载 RF、跑一次、写 neural.npy）
       ◀──timer 轮询进程退出──  读回 npy、更新面板统计
```

这样既不卡 UI，也不会有"Blender 里的 torch 版本不对"的问题；代价是首次要 30 s 左右加载权重。

## 4. 验证（本机已跑过，结果如下）

| 验证 | 命令 | 结果 |
|---|---|---|
| 插件已启用 | `& $bl --background --python-expr "import bpy;print('cacheformer_gi_bridge' in bpy.context.preferences.addons)"` | `True` |
| 面板注册 | 同上，`print('VIEW3D_PT_cacheformer' in dir(bpy.types))` | `True` |
| 场景属性 | 同上，`print(hasattr(bpy.types.Scene,'cacheformer'))` | `True` |
| 导出算子 | 建一个立方体场景 → `bpy.ops.cacheformer.export_scene()` | `{'FINISHED'}`，写出 `scene_export.npz` + `gbuffer/*.npy` |
| 刷新算子（子进程） | 同上 → `bpy.ops.cacheformer.refresh_indirect()` | 子进程返回 `{"shape":[256,256,3],"mean":0.2718,"max":1.486,"ms":28111}` |
| 与参考一致 | 对比 `tmp/addon_cbox/scene_export.npz` 的 irradiance | 均值 **0.4846**、最大 **5000**（与 `to_h5` 的 cbox 一致） |

cbox 场景通过插件跑出的 `neural.npy` 均值 **0.2718**，与参考管线（`cbox.h5` 直接跑 RF）的
均值 **0.2718** 完全一致 → 插件链路端到端正确。

## 5. 已知限制（用之前先知道）

1. **Blender 里没有 torch**：必须靠子进程；面板里 `venv Python` 路径错就会在 Info 里报错。
2. **CPU + fp16 会全黑**：`run_rf_from_npz.py` 已强制 CPU 用 fp32，但很慢（45 s/帧）。
3. **`.blend` 灯光 RF 看不见**：RF 只吃三角形 + irradiance 通道，点光/面光要烘焙成自发光面片，
   否则渲染是黑的（cbox 之所以亮，是因为 `light_0` 本身是 emissive=5000 的三角面）。
4. **没有逐帧回贴**：目前是"导出 → 后台算一帧 → 写 npy/PNG"，结果不会自动贴回视口；
   要把 `neural.npy` 作为图像贴到相机前的全屏面片才能实时看 `D + α·I`（下一步 M1）。
5. **依赖仓库路径**：插件从仓库加载 `blender_bridge/` 与 `renderformer/`，移动仓库要在插件偏好里改路径。

## 5.1 常见错误：CUDA out of memory（`refresh.log` 里 `Tried to allocate 3.52 GiB`）

**根因**：插件原先用 `scene.render.resolution_x` 当 RF 的推理分辨率。默认工程是 **2560×1440**，
于是 RF 被要求在 2560² 上解码，DPT 上采样单次就要 3.5 GiB，8 GB 卡直接 OOM
（`torch.OutOfMemoryError`，日志里同时出现 7.15 GiB allocated）。

**已修**（2026-11-28）：

| 修复点 | 内容 |
|---|---|
| 新属性 `RF 分辨率` | 面板新增，默认 **256**，范围 64–512；不再跟随场景渲染分辨率 |
| 导出与 GBuffer | 都用 `RF 分辨率`（原来 2560 的 GBuffer 是 6×59 MB，现在是 6×1 MB） |
| 子进程防护 | `run_rf_from_npz.py` 把 >512 的请求自动降到 512，并在 OOM 时依次回退 256 / 128 |
| 诊断 | 若场景 `irradiance` 全 0，日志直接提示"没有自发光面，输出会接近全黑" |

**你现在要做的**：重启 Blender → 面板把 **RF 分辨率** 设成 256（或 512）→ 重新点「导出场景」+「刷新间接光」。
注意：默认工程的**单个立方体没有自发光面**，即使不再 OOM，RF 也会输出近黑图——要么加一块
Emission 面片（强度 1e2~1e3），要么直接用 `cbox` 这类带灯面的场景。

## 5.2 画面全黑 / 一片平灰（不是 bug，是场景不在 RF 的输入域里）

实测一份"默认立方体"工程（12 个三角形、无自发光）：

| 检查 | 结果 |
|---|---|
| 写入 | 成功（`refresh.log` 有 `RESULT`，`neural.npy` 已生成） |
| 导出 irradiance | 补光后 500~5000（数值正常） |
| Eevee 自己的 `image.npy` | mean 0.044、max 0.051 —— **整幅几乎是同一个灰值**（补光面片占满视野） |
| RF 输出 | mean ≈ 0、max 0.001 —— 近黑 |

原因有三层，逐层叠加：

1. **RF 只认自发光三角形**：默认立方体没有发光面 → 场景在 RF 眼里没有光源（面板新增「添加补光面片」可补）；
2. **尺度与三角形数量远超训练域**：RF 是在"单位球尺度、数千三角形"的场景上训练的；
   12 个三角形 + 一块大平板，属于分布外输入，输出自然接近 0；
3. **取景**：补光面片如果占满画面，Eevee 的 `image` 就是一片平灰，合成后也看不到结构。

**验证用的正确场景**：打开 `tmp/bridge_test/cbox/cbox_bridge.blend`（5633 三角形、灯面 emissive=5000、
相机 2.6R），点「导出场景」+「刷新间接光」，实测 `neural.npy` **mean 0.2718**，与离线管线完全一致。

面板为真实场景新增了三个辅助算子（对 mesh-rich 的场景有效）：

| 按钮 | 作用 |
|---|---|
| 添加补光面片 | 按包围盒加一块朝下的发光顶板（强度可调） |
| 归一化场景 | 把整个场景（含相机）等比缩放到单位球，中心归原点 |
| 自动取景（RF 相机） | 按包围球摆相机：距离 2.6R、看向中心、fov 37.5° |


## 5.3 常见错误：`PermissionError: [Errno 13] Permission denied` 写 `neural.npy`

**现象**：RF 渲染成功，但最后 `np.save` 失败：
```
PermissionError: [Errno 13] Permission denied: 'D:\\FFOutput\\ccout\\gbuffer\\neural.npy'
```

**诊断结论**（2026-11-28 实测该目录）：目录 ACL 正常（`Authenticated Users: Modify`）、文件不存在，
而**同一目录下 Blender 自己写的 `gbuffer/*.npy` 都成功**，只有子进程 `python.exe` 写不进去。
这种"同目录、不同进程"的不对称，典型原因是 **杀毒软件 / Windows「受控文件夹访问」拦了 python.exe**，
其次是文件被别的程序占用。

**已修（三层防护）**：

| 层 | 做法 |
|---|---|
| 子进程预检 | 开渲前先写一个 `.cf_write_probe`；不可写就**立刻**改写到 `%TEMP%\cacheformer\` 并在日志里说明 |
| 原子保存 | 先写 `neural.npy.tmp` 再 `os.replace`；失败重试 3 次，仍失败则写成 `neural_<时间戳>.npy` |
| 插件侧 | 起子进程前先在 `out_dir` 做写探针（不可写就直接报错，不再白等 30 秒）；轮询同时识别 `neural_*.npy` |

**你可以这样解决**：

1. **最快**：把「导出目录」换到仓库内或文档目录（例如 `D:\DevProject\ForkPro\cacheFormer\tmp\cf_out`），重试；
2. **保留原目录**：Windows 安全中心 → 病毒和威胁防护 → 勒索软件防护 → 受控文件夹访问 →
   「允许应用」加入 `<repo>\.venv\Scripts\python.exe`（必要时也加 `blender.exe`）；
3. **确认没被占用**：别用图片查看器/另一个 Blender 打开 `neural.npy`；
4. 若看到 `neural_<时间戳>.npy`，说明是被占用后自动改名，用那个文件即可。



## 6. 卸载

Preferences → Add-ons → 搜 `CacheFormer` → 取消勾选 → 右侧 `Remove`。
或命令行：`bpy.ops.preferences.addon_remove(module='cacheformer_gi_bridge')`。
