# Unity 扩展性与最小原型设计（4.6 素材）

> 对应论文 4.6。**当前没有任何 Unity 工程/C# 代码**，本文档是设计 + 可行性验证记录，
> 不要写成"已实现"。可执行的验证工具：`tools/export_vd_onnx.py`。

---

## 1. 为什么只做"最小原型 + 设计"

| 项 | Blender（第四章主线） | Unity（本节） |
|---|---|---|
| 语言 | Python（`bpy`）与推理同语言 | C#，需要跨语言边界 |
| 集成点 | 插件 + modal timer | 自定义 SRP Pass + 计算着色器/Native Plugin |
| 工作量 | 数周 | 数量级更大（渲染管线、线程、显存管理） |
| 结论 | 首期核心交付 | 只做 4.6 的"可迁移性讨论" |

## 2. 可迁移的最小闭环

```
引擎每帧：Eevee/URP 光栅出 Direct + GBuffer(depth/normal/albedo/roughness)
                        │
                        ▼
            间接光来源（三选一，按工程成本排序）
            A. 离线烘焙的 I（静态场景）           —— 零运行时成本
            B. ONNX 跑 VD（本节的可行性目标）      —— 每 N 帧一次
            C. 回读 CPU 用 Python sidecar 跑 RF     —— 最慢但最快落地
                        │
                        ▼
            合成 L = D + α⊙I（线性空间），交给引擎 tonemap
```

## 3. VD 导出的可行性边界（已实测的部分）

`tools/export_vd_onnx.py` 做的事：

1. **形状固定**：`seq_vi [1,L,D]`、`mask_p [1,L]`、`rays_o [1,1,3]`、`rays_d [1,1,H,W,3]`、
   `tri_vpos [1,1,T,9]`、`mask [1,T]`；`L = T + num_register_tokens`。
2. **包装类**：`VDExport` 只包 `decode_view_dependent`，不碰 VI 编码（VI 可离线烘焙成常量张量）。
3. **环境依赖**：`onnx` / `onnxruntime` 需要额外安装；本仓库离线环境当前**没有**这两个包，
   因此这次只验证了"形状 + 包装类 + 导出调用"三层，**没有真正落盘 .onnx**。

已知风险（写论文时要如实列出）：

| 风险 | 说明 | 缓解 |
|---|---|---|
| 动态形状 | 分辨率或三角数一变就得重新导出 | 固定 256²/512² 两档，各导一份 |
| bool mask | ONNX 对 bool 输入支持因后端而异 | 导出时把 mask 转 float 并 `>0.5` 还原 |
| 自定义注意力 | RoPE + padding mask 若含非标准算子 | 导出失败即记录为"边界"，改用 TorchScript |
| fp16 | 引擎端多为 fp16，数值差异需校准 | 导出 fp32，引擎侧量化并在 Cornell 上对齐 PSNR |

## 4. 最小原型（设计，未实现）

1. **侧车（sidecar）方案**：Unity 里 C# 通过本地 socket 发相机/场景指纹，Python 进程返回 I_buffer（PNG/EXR 或裸 float 数组）。优点：不用导出模型；缺点：延迟高、需要进程管理。
2. **ONNX Runtime 方案**：C# 里 `Microsoft.ML.OnnxRuntime` 加载 VD，输入张量由 C# 组装（`rays_o/rays_d` 用相机矩阵算，`tri_vpos` 用 ComputeBuffer）。优点：无跨语言；缺点：张量组装与 GPU/CPU 拷贝是主要开销。
3. **Barracuda 方案**：Unity 官方推理库，但对动态 shape 与 Transformer 算子支持较弱，优先级低于 ONNX Runtime。

**推荐**：先做方案 1（一周内能出截图），再评估方案 2。

## 5. 跨引擎共性问题（4.6 的"讨论"部分骨架）

| 问题 | Blender | Unity | 共性结论 |
|---|---|---|---|
| 坐标系 | −Z 前 / +Y 上 | 左手系 / Y 上 / Z 前 | 必须在桥接层显式转换并单测 |
| GBuffer | Eevee pass | URP `_CameraDepthTexture` + 自定义 pass | 分辨率与线性空间要对齐 |
| 异步 | modal timer | Coroutine/Job + 主线程合成 | 都需要"最新帧优先、可丢帧"的调度内核（见 `hybrid/scheduler.py`） |
| 显存 | 与 PyTorch 争 | 与引擎纹理争 | VI 特征放 CPU、I_buffer 用 R8G8B8A8 半精度 |
| Tonemap | Filmic/AgX | ACES | 合成必须在线性空间，tonemap 后融合会崩 |

## 6. 交付物

- ✅ `tools/export_vd_onnx.py`（形状检查 + 导出包装 + 失败诊断）
- ✅ 本文档（设计 + 可行性边界）
- ✗ Unity 工程、C# 脚本、数值对齐截图（本阶段不做）
