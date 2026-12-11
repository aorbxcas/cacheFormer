# CacheFormer 与 Blender/游戏引擎集成工程计划

> 对应学位论文第四章方向 C：原型系统与扩展应用
> 目标：不局限于设想，做出可运行、可演示、可评测的 Blender 编辑器集成原型

---

## 0. 选型结论

| 目标 | 是否首期做 | 理由 |
|------|-----------|------|
| **Blender 插件（bpy）** | ✅ 首期核心交付 | 同语言（Python）；已有 to_blend.py 与官方 Extension 生态；编辑器预览形态与 engine_domain_perf_directions.md 的产品假设一致；硕士周期内可完成 |
| **Unity 插件** | ⚠️ 仅做最小原型或设计文档 | 需 C# 渲染管线集成、ONNX/TorchScript 导出、跨语言 sidecar；工程量 5–10 倍；论文里作为"未来工作"或附录设计即可 |
| **Unreal Engine 插件** | ❌ 不做 | 同 Unity 量级，无项目基础 |

**产品形态**：Blender 编辑器中的"CacheFormer GI"面板，用户在视口里漫游/调材质时：
- Direct 由 Blender Eevee 实时光栅（毫秒级）
- 间接光由 CacheFormer 在后台异步刷新 I_buffer
- 合成 L = L_direct + α·I_buffer，回写到视口

---

## 1. 总体架构

```
┌─────────────────────────────────────────────────┐
│  Blender UI (bpy Panel)                         │
│  - α 滑条、刷新档位、Direct/I/合成显示开关        │
└──────────────┬──────────────────────────────────┘
              │ modal timer (非阻塞)
┌─────────────▼──────────────────────────────────┐
│  Bridge Layer (新增 cacheformer/blender_bridge/)│
│  - scene_to_h5(): Blender scene → H5 tensors    │
│  - gbuffer_exporter(): Eevee → Albedo/Depth/NN   │
│  - compositor(): L_direct + α·I_buffer → frame    │
└─────────────┬──────────────────────────────────┘
              │
┌─────────────▼──────────────────────────────────┐
│  CacheFormer Core (已有，复用)                  │
│  - VI fingerprint cache (renderformer/cache/)   │
│  - L3 scheduler (转角/指纹/跳过预算)             │
│  - L1 reprojection (renderformer/c1/reproject)   │
│  - Runtime Direct (hybrid/runtime_direct/)      │
└─────────────────────────────────────────────────┘
```

---

## 2. 分阶段里程碑

### M0：桥接层最小闭环（约 1–2 周）
**目标**：在 Blender 里点一个按钮，能跑出 RF 结果。

- [ ] 新增 `blender_bridge/scene_exporter.py`：遍历 Blender 对象 → triangles/texture/vn 张量（复用 `scene_processor/to_h5.py`）
- [ ] 处理相机：Blender camera c2w/fov → RF 输入格式（注意 Blender 坐标系：-Z 看向、+Y 向上）
- [ ] 材质映射：principled BSDF 的 diffuse/specular/roughness/emissive → RF texture patch
- [ ] 验证脚本：Blender 内置 Python console 调用，输出单帧 EXR
- **交付**：`blender -b --python run_single_frame.py` 能出图
- **论文对应**：第四章 4.2 节"Blender 场景桥接"

### M1：Direct 跟帧与 GBuffer 导出（约 1–2 周）
**目标**：Direct 每帧由 Eevee 出，I_buffer 先用占位。

- [ ] 用 Blender Eevee 或 OpenGL 视口直接渲染 Albedo/Depth/Normal/Shadow pass
- [ ] 新增 `gbuffer_exporter.py`：把 GBuffer 存为 GPU tensor（对齐 RF 分辨率 256²/512²）
- [ ] 合成器 `compositor.py`：`L = L_direct + α·I_buffer`，I_buffer 首帧用 RF 结果、之后暂用上一帧
- [ ] α 默认 1.0，提供 bpy 属性滑条
- **交付**：视口里移动相机，Direct 实时更新，间接稍滞后
- **论文对应**：4.3 节"Direct 跟帧通路与 GBuffer"

### M2：I_buffer 异步刷新与 L3 调度（约 2–3 周）
**目标**：后台跑 RF，不卡 UI；按转角/指纹决定何时刷新。

- [ ] Blender modal timer 机制：每 N 帧触发一次 RF 推理（不阻塞视口）
- [ ] 接入 `renderformer/cache/vi_cache.py`：场景静态时 VI 命中、只跑 VD
- [ ] 接入 L3 决策：相机 Δθ > θ_hard 或指纹变化 → 强制刷新；否则 defer
- [ ] 交互档 vs 质量档：拖拽/旋转时 Direct-only，松手后补全间接
- [ ] VI 特征缓存放 CPU（项目已支持迁移），避免每帧重复占显存
- **交付**：漫游时跟手，静止时间接收敛到 RF 质量
- **论文对应**：4.4 节"异步间接缓冲与 L3 调度"

### M3：L1 时域 warp 与 UI 面板（约 2 周）
**目标**：跳 VD 的帧用上一帧间接重投影，减少 RF 调用。

- [ ] 接入 `renderformer/c1/reproject.py`：用 Blender 相机矩阵 + 深度做逆双线性 warp
- [ ] 空洞填充：邻域扩散或小半径盒滤波
- [ ] Blender N-panel 完整 UI：
  - α 滑条
  - 刷新档位（交互/平衡/质量）
  - 显示模式开关：Direct / Indirect / 合成 / RF 原始
  - 手动刷新按钮
  - 帧率与命中计数显示
- **交付**：可演示插件 .zip，用户能在 Blender Preferences 安装
- **论文对应**：4.5 节"时域重投影与交互面板"

### M4：评测与 Demo 录制（约 1–2 周）
**目标**：有数据、有视频、有失败案例。

- [ ] 录 3 段视口视频：Cornell 盒漫游、材质动画、大转动失败案例
- [ ] 测三组指标：
  - 纯 RF 每帧同步 vs CacheFormer 集成后的视口 FPS
  - absL1（和 M0 的 RF 锚点比）
  - VI 命中率（场景静 vs 动）
- [ ] 失败案例：大转动 warp 撕裂、动态材质导致指纹失效
- [ ] 附录：和 Eevee/EEVEE+SSAO、Cycles 离线的定性对比截图
- **交付**：论文第四章实验小节 + demo 视频
- **论文对应**：4.6 节"集成评测与失败案例"

### M5（可选，仅当时间充裕）：Unity 最小原型
**目标**：证明可迁移性，不追求完整。

- [ ] 把 RF VD 导出为 ONNX 或 TorchScript
- [ ] 写一个 Unity C# MonoBehaviour：每帧从相机 GBuffer 抓 depth/albedo，通过 Python sidecar（子进程）或 Unity Barracuda / ONNX Runtime 跑推理
- [ ] 只跑 Direct + I_buffer 叠加，不做完整 L3/warp
- **交付**：一张截图 + 一段设计文档
- **论文对应**：附录"游戏引擎集成扩展性讨论"

---

## 3. 工作量与时间估计

| 阶段 | 周数 | 累计 |
|------|------|------|
| M0 桥接闭环 | 1–2 | 2 |
| M1 Direct+GBuffer | 1–2 | 4 |
| M2 异步+L3 | 2–3 | 7 |
| M3 warp+UI | 2 | 9 |
| M4 评测+demo | 1–2 | 11 |
| M5 Unreal（可选） | 2–3 | 14 |

**建议节奏**：M0–M2 必须完成（这是"真集成"的底线）；M3–M4 是论文主体；M5 看时间。

---

## 4. 关键技术风险与对策

| 风险 | 影响 | 对策 |
|------|------|------|
| Blender 坐标系和 RF 不一致 | 图错位 | 复用 README 已说明的 Blender 约定（-Z 看向、+Y 向上）；先在 Cornell 盒上对齐验证 |
| Eevee GBuffer 分辨率/格式和 RF 不匹配 | 合成错位 | 统一到 RF 输入分辨率（256²/512²），合成后再 upscale 到视口 |
| Python 推理阻塞 Blender UI | 插件卡死 | 用 modal timer 分片；或子进程跑推理、通过 socket/文件传张量 |
| 显存不足（Blender + PyTorch 同时占） | OOM | VI 特征缓存放 CPU；fp16；测试机显存 ≥8GB（项目 README 要求） |
| 动态材质导致 VI 缓存全 miss | 加速比消失 | 这是已知边界；在论文里如实报告，交互档退回 Direct-only |
| 大转动 warp 撕裂 | 观感差 | L3 硬刷新阈值收紧；失败案例作为论文卖点而非 bug |

---

## 5. 非目标（首期不做）

- 不做 60 FPS @1080p（VD@256 才 5–15 FPS，物理上达不到）
- 不替代 Eevee/Cycles，只做间接光补充
- 不支持透明/SSS/体积光
- 不做 Unity 完整插件（仅 M5 最小原型或设计文档）
- 不训练新模型（继续冻结 RF 权重）

---

## 6. 与论文章节的对应

| 论文章节 | 内容来源 |
|----------|----------|
| 4.1 问题提出：为何要进编辑器 | engine_domain_perf_directions.md §0–§1 |
| 4.2 Blender 场景桥接 | M0 代码 |
| 4.3 Direct 跟帧与 GBuffer | M1 代码 |
| 4.4 异步间接缓冲与 L3 | M2 代码 + L3 公式(8) |
| 4.5 时域重投影与 UI | M3 代码 + L1 公式(9) |
| 4.6 集成评测与失败案例 | M4 数据与视频 |
| 附录：游戏引擎扩展性 | M5 设计文档 |
