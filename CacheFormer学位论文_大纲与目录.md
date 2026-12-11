# 学位论文大纲（5 章版，以飞书 PDF 为准）

> 本文件替换旧的 6 章版大纲。基准是 `基于语义分离与时域复用的神经全局光照渲染加速方法研究 - 飞书云文档.pdf`（3 页目录）。
> 状态标记：✅ 素材齐 ｜ ◐ 需补测/重写 ｜ ✗ 缺（无代码/无数据）

---

## 题目

- 中文：**基于语义分离与时域复用的神经全局光照渲染加速方法研究**
- 英文：*Accelerating Neural Global Illumination via Semantic Separation and Temporal Reuse*
- 学科：计算机科学与技术 ｜ 方向：神经渲染 / 实时全局光照

## 摘要要点（300 字内，按新数据改）

1. 问题：交互式 GI 成本高；RenderFormer 从三角 token 预测整图 HDR，直接光与间接光纠缠，导致"复用"无从下手。
2. 方法一：冻结 RF，建立 DI 软件合同 `L = D + αI`，把可缓存的间接光与必须跟帧的直接光拆开。
3. 方法二：以整场景指纹为键的 VI 缓存 + 刷新门控 + 全分辨率深度重投影 + C1 残差头，形成时域复用栈。
4. 方法三：Blender 集成原型（Direct 跟帧、间接异步），并以逐像素置信度场与遮挡感知 warp 改进大运动鲁棒性。
5. 结果：**35 用例 / 5 场景 / 256²**，稳态加速 **2.06×**（旧口径 1.74×，差异来自 warmup 剥离，见 `docs/指标与计时协议.md`），absL1 ≤ 0.033 全部过闸门。

---

# 第一章 绪论

| 小节 | 状态 | 素材 | 待补 |
|---|:--:|---|---|
| 1.1 研究背景与意义 | ◐ | ICASSP 稿 §I；`docs/engine_domain_perf_directions.md` | 中文成文；GI 成本的量化引用；"编辑器预览"场景定义 |
| 1.2.1 实时全局光照与光分量分离方法 | ◐ | `refs.bib`、`docs/scheme4_paper_reading_guide.md` | 路径追踪/LPV/VCT/探针/DDGI/ReSTIR/NRC 梳理 + 对比表；补"光分量分离"脉络 |
| 1.2.2 神经渲染与 Transformer 渲染先验 | ◐ | RenderFormer 精读 | NeRF/3DGS 分支；Transformer 渲染谱系；注意力成本分析 |
| 1.2.3 时域复用与帧间缓存技术 | ✗ | 仅 TAA/SVGF 提及 | SVGF/ReSTIR-temporal/NeRFBuff/ReFrame 对比；"缓存粒度必须与 VI 键一致"的文献支撑 |
| 1.3 研究内容 | ✗ | — | 按**两个创新点**重写（见第四章），与 3.x / 4.x 一一对应 |
| 1.4 章节安排 | ✗ | 旧 6 章版 | 改为 5 章 |

> 写作提醒：1.3 不要再写"三个创新点"。原 I2（GBuffer 条件化间接头）已从 PDF 大纲移除，
> 若最终决定保留，必须挪进 3.5 并同步改本节、摘要与讲稿。

---

# 第二章 理论和技术基础

| 小节 | 状态 | 素材 | 待补 |
|---|:--:|---|---|
| 2.1 神经全局光照渲染任务形式化定义 | ◐ | `L=D+αI`、absL1 定义 | 符号表；输入张量 `T=(T_tri,T_tex,T_n,M)` 与相机 `C`；Reuse / Replace_D 形式定义；表 2-1 |
| 2.2 RenderFormer 架构基础 | ✅ | `renderformer/models/*` + 原论文 | 成文：VI 12 层自注意力、VD、RoPE、HDR patch；补"逐帧成本分解"图 |
| 2.3 语义分离 | ✗ | 新章节 | 定义"语义分离"= 物理分量（direct/indirect）× 计算角色（可缓存/须跟帧）；给不变量与失效条件 |
| 2.4 时域复用与误差度量基础 | ◐ | `c1/reproject.py`、`utils/metrics.py` | absL1 为何在线性域；闸门 0.08 的标定；逆双线性采样；前后向一致性原理（为 4.5 铺垫） |
| 2.5 本章小结 | ✗ | — | 写 |

---

# 第三章 语义直接-间接分离与时域复用方法设计

| 小节 | 状态 | 素材 | 待补 |
|---|:--:|---|---|
| 3.1 问题提出 | ✅ | 三角级缓存 0 命中的负结果：`output/cache_compare_cbox`（rel_l2 0.977–0.985、PSNR 12.2–13.2 dB）、`output/h5_cmp`（PSNR 28.36→13.98 dB） | 写成图 3-1（命中率 vs 缓存粒度） |
| 3.2 DI 软件合同与 Hybrid 合成 | ✅ | `hybrid/decompose.py`、`confidence.py`、`runtime_direct/` | α 不变量的实验证明（α 不改调度/缓存键）；分解误差上界 |
| 3.3 VI 指纹缓存 | ◐ | `cache/vi_cache.py`、`benchmark_vi_cache.py` | 命中率-场景变化曲线；LRU 容量敏感性；指纹计算开销 |
| 3.4 分层时域栈 | ◐ | 代码实为 **L0 调度 + L1 重投影**，无 L2/L3 分层 | **建议改名**为"刷新门控 + 全分辨率重投影 + 跳过预算"，用真实代码命名（决策见 §待拍板） |
| 3.5 C1 残差间接头 | ◐ | `c1/residual_head.py`、`checkpoints/c1_cycles/` | 数据 24+12 样本（仅 cbox），val 2–5 样本，`indirect_rel_l1=1.40`，且相对分解基线无增益 → 需扩数据重训（本次未做） |
| 3.6 实验 | ◐ | 35 用例表（`out/compare_multi_dynamic_vs_cf/RESCORE.md`）、`tools/ablation_matrix.py`、`benchmark_phase_breakdown.py`、`benchmark_full_rf.py` | 跑消融矩阵、时间分解、完整 RF 基线；room/tree 大运动边界（H5 已建） |
| 3.7 本章小结 | ✗ | — | 写 |

> 建议把原"复杂度分析"作为 3.6 的第一小节保留：`T_full / T_vd / T_warp` 成本模型是"冻结 RF 仍有价值"的理论依据，且不花算力。

---

# 第四章 Blender 集成原型与改进

| 小节 | 状态 | 素材 | 待补 |
|---|:--:|---|---|
| 4.1 问题提出与 Blender 集成目标 | ✅ | `CacheFormer_Blender集成工程计划.md` §0–§1 | 成文；为什么是 Blender 而不是 UE/WebGL |
| 4.2 Blender 场景桥接层 | ◐ | `blender_bridge/scene_exporter.py`、`material_map.py`（已实现并用 cbox 验证：RF 渲染 PSNR 61 dB） | 4.2.1 场景导出（.blend → tensor）✅；4.2.2 坐标系对齐 ✅（c2w 差 7.55e-8）；4.2.3 材质映射 ✅（13 通道，颜色空间已修） |
| 4.3 Direct 跟帧与 GBuffer 导出 | ◐ | `gbuffer_exporter.py`、`compositor.py`、`async_runner.py` | 4.3.1 Eevee GBuffer ✅（6 pass + 2 派生）；4.3.2 合成 ✅（线性空间 `D+α⊙I`）；4.3.3 tonemap ✅（Reinhard/sRGB）；4.3.4 异步与面板 ✅（内核 + N-panel，逐帧回贴未做） |
| 4.4 SACF（空间自适应置信度场） | ◐ | `hybrid/sacf.py`、`sacf_data.py`、`tools/sacf_*.py` | 4.4.1 问题（baseline 要改成"启发式 α"而非全局标量）；4.4.2 网络（476K 参数，已实现）；4.4.3 监督（四项损失，已实现）→ **待训练与实测** |
| 4.5 光流遮挡感知 Warp | ◐ | I3a 已实现：`c1/depth_warp.py` + `warp_mode`；I3b 骨架 `flow_warp.py` | 4.5.1 问题（根因是解析平面深度导致遮挡判据被关掉）；4.5.2 方法（真实深度 + 前后向一致性 + push-pull）；学习光流待训练 |
| 4.6 Unity 扩展性讨论 | ✗ | 无 | ONNX 导出脚本（`tools/export_vd_onnx.py`）+ 设计文档 + 一页共性问题表 |
| 4.7 实验 | ✗ | 仅设计文档 `docs/集成评测方案_无插件版.md` | 插件落地后按协议执行；现阶段可用 phase_breakdown 估算 |
| 4.8 本章小结 | ✗ | — | 写 |

---

# 第五章 总结与展望

> 旧版把这三节编号写成 6.1/6.2/6.3，与"第五章"冲突，**必须改为 5.x**。

| 小节 | 状态 | 说明 |
|---|:--:|---|
| 5.1 工作总结 | ✗ | 三条：DI 合同 + 时域复用；Blender 原型；两个创新点 |
| 5.2 局限性分析 | ◐ | 素材已有：图像域 C1 依赖整图 N、平面深度 warp 脆弱、动态几何使 VI 变冷、离 60 FPS 很远 |
| 5.3 未来工作展望 | ◐ | 素材已有：特征级间接头、运动向量深度、更强遮挡、Unity 完整插件、影视级资产 |

---

## 与旧版（6 章）的差异清单

| 项 | 旧版 | 新版（PDF） |
|---|---|---|
| 章节数 | 6 | 5 |
| 实验位置 | 独立第五章 | 拆到 3.6（方法级）与 4.7（集成级） |
| 创新点 | 3 个（SACF / GBuffer 头 / 光流 warp） | 2 个（SACF / 光流 warp） |
| 异步调度与 UI | 独立 4.7 | 并入 4.3（建议 4.3.4） |
| 复杂度分析 | 3.6 | 未列（建议加回 3.6 首小节） |
| 总结章编号 | 第六章 6.1–6.3 | 第五章，应为 5.1–5.3 |

## 待拍板

1. **创新点 2 个还是 3 个？**（GBuffer 条件化间接头是否保留）
2. **3.4 是否改名？**（推荐按真实实现命名）
3. **room/tree 失败案例是否重测？**（场景 H5 已可构建，见 `tools/build_scene_h5.py`）
