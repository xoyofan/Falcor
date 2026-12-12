# Falcor 神经渲染研究规划（NIRC / Neural Path Guiding / Neural Control Variates）

> 分支：`plan/render-pipeline-improvements`
> 日期：2026-12-12
> 关联规划：[渲染管线提升规划](./render-pipeline-improvements.md)

## 0. 结论摘要

1. **事实更正**：NIRC 的官方 C++ 实现 `IVD_NIRC` 基于 **Falcor 4.4 + CUDA 11.x（VS2019/v142）**，不是 Falcor 7.0。基于 Falcor 7.0 的是 `NIRCPython`，它是 Python/PyTorch 参考实现，不是实时 C++ 渲染 pass。
2. **代码比预期更完整**：`IVD_NIRC` 仓库除 NIRC 外，还包含 `NNPathGuiding`、`DummyNeuralNetworkCV`、`MGPTInterimCV` 等实验代码。Neural Path Guiding 和 Control Variates 不一定需要从零实现，第一步应是**盘点与复现**，而不是直接重写。
3. **硬件现实**：本机只检测到 **1 张 RTX 2060 SUPER 8GB（Turing, sm_75）**，没有 Quadro RTX 6000。文中提到的双卡分工暂不成立；若 6000 在另一台机器上，需要单独设计远程/两机流程。
4. **推荐路线**：先在独立目录完整复现 `IVD_NIRC`（Falcor 4.4），建立可运行的 NIRC 基线和源码认知；再决定是否将算法**重写/移植**到当前 Falcor 9.0。**不要把 Falcor 4.4 的代码直接合并进 9.0**。
5. **许可风险**：`IVD_NIRC` 代码为 **GPLv3**；当前 Falcor 9 为 BSD-3。若未来要分发或商用，直接复制 4.4 代码会带来 copyleft 影响。研究内部使用可以，产品化需评估重写或许可。

## 1. 事实核对

| 项目 | 真实基线 | 语言/依赖 | 内容 | 许可 |
|---|---|---|---|---|
| **IVD_NIRC** | Falcor **4.4** | C++ / CUDA / 自带 tiny-cuda-nn | 论文的实时 C++ 实现；主 pass 为 `DummyNeuralNetwork` | GPLv3 |
| **NIRCPython** | Falcor **7.0** | Python / PyTorch / tiny-cuda-nn Python 绑定 / Zunis | 论文算法的 Python 参考实现；`scripts/ours` | BSD-3 |
| **当前仓库** | Falcor **9.0** (`759aad03`) | C++ / Slang / D3D12 | 已编译的生产渲染管线 | BSD-3 |

需要纠正的说法：

- ❌ “NIRC 官方 C++ 实现基于 Falcor 7.0” → ✅ C++ 版基于 **Falcor 4.4**；7.0 版是 Python 实现。
- ❌ “Guiding / CV 需要新建” → ✅ `IVD_NIRC` 已有 `NNPathGuiding`、`DummyNeuralNetworkCV`、`MGPTInterimCV` 等实验代码（完整度待验证）。
- ❌ “RTX 2060 6GB + Quadro RTX 6000” → ✅ 本机仅 **RTX 2060 SUPER 8GB**；Quadro 未检测到。
- ❌ “可直接在 Falcor 中实现” → ✅ 4.4 的 `RtProgram` / `ParameterBlock` / `GpuFence` 等 API 与 9.0 差异很大，移植属于重写级别。

## 2. 本机环境与差距

| 项 | 现状 | 对计划的影响 |
|---|---|---|
| GPU | RTX 2060 SUPER 8GB (sm_75) | 可跑 NIRC 小配置；训练/高分辨率受限；论文 3080 数据不可直接套用 |
| Quadro RTX 6000 | 未检测到 | 双卡方案暂不可用，需确认是否在另一台机器 |
| CUDA | 12.6、13.1（默认 13.1） | 主项目用 13.1；NIRC 沙箱优先试 12.6，失败再侧装 11.8 |
| VS | VS2022 Community；已装 v142 / v143 工具集 | Falcor 4.4 需要 v142，已具备 |
| Windows SDK | 10.0.19041.0 已安装 | 满足 Falcor 4.4 要求 |
| 磁盘 | F: 332GB / D: 1.3TB 可用 | 足够放下 4.4 依赖、构建和场景 |
| 当前 Falcor 依赖缓存 | `D:\packman-repo`（Falcor 9 版本） | 不能直接用于 Falcor 4.4，需要独立旧版缓存 |

### CUDA 版本选择（本机实测）

最小 sm_75 内核分别用 v12.6 与 v13.1 编译，并在 RTX 2060 SUPER 上运行成功：

```
CUDA 12.6: device=NVIDIA GeForce RTX 2060 SUPER cc=7.5 result=42
CUDA 13.1: device=NVIDIA GeForce RTX 2060 SUPER cc=7.5 result=42
```

结论：

| 用途 | 选择 | 理由 |
|---|---|---|
| Falcor 9 生产构建 | **CUDA 13.1** | 默认 PATH，已成功构建；sm_75 仍受支持 |
| IVD_NIRC（Falcor 4.4） | **先试 CUDA 12.6** | 本机已装，旧代码兼容性优于 13.1 |
| 仅当 12.6 编译失败 | CUDA 11.8 侧装 | 项目官方要求，最后手段 |

### Falcor 4.4 依赖（来自 `Falcor/Source/Falcor/dependencies.xml`）

| 包 | 版本 | 备注 |
|---|---|---|
| falcor_dependencies | `6adad071-windows-x86_64` | 与当前缓存不同 |
| falcor_media | `f9ee5206` | 旧媒体包 |
| vulkansdk | `1.1.82.1` | 旧 Vulkan SDK |
| slang | `0.19.2` | 非常旧，从 GitHub release 下载 |
| python | `3.6.7` | 旧包管理器自带 |
| nanovdb | `pnanovdb-90289150` | |
| dxcompiler | `1.5.2010` | |
| NVAPI | R440/R470 | 需手动下载并放入 `.packman/nvapi` |
| OptiX | 7.3（可选） | 只影响 OptiX Denoiser |

> 旧版 Packman 使用 CloudFront（`d4i3qtqj3r0z5.cloudfront.net`），与 Falcor 9 的 GitHub 下载路径不同，可能更稳定。需要独立 `PM_PACKAGES_ROOT`，避免污染 `D:\packman-repo`。

### Falcor 7.0（NIRCPython）依赖

大部分可从现有 `D:\packman-repo` 复用（如 `falcor_dependencies f80dd590`、`nvtt`、`nv-usd`、`agility-sdk`、`dxcompiler`、`dlss`），但还需要：

- `cmake 3.22.1+nv1-windows-x86_64`
- `slang 2023.5.0`
- `falcor_media 9365c893`

该路线仅作算法参考，不作为主开发线。

## 3. IVD_NIRC 源码地图

### 3.1 主要 Render Pass

| 目录 | 作用 | 是否在 `Falcor.sln` 中 |
|---|---|---|
| `DummyNeuralNetwork/` | **NIRC 主实现**，Two-Level MC | ✅ |
| `NNPathGuiding/` | 神经路径引导（实验） | ✅ |
| `DummyNeuralNetworkCV/` | 神经控制变量（实验） | ❌ |
| `MGPTInterimCV/` | Control Variates 的 Interim 实现 | ✅ |
| `PathGuidingNN/` | 另一版 guiding 实现 | ❌ |

### 3.2 关键文件

| 文件 | 大小 | 作用 |
|---|---|---|
| `DummyNeuralNetwork.cpp` | 88 KB | Pass 主体、缓冲管理、训练/推理调度、UI、fence |
| `DummyNeuralNetwork.h` | 11 KB | 类定义；继承 Falcor 4.4 `PathTracer` |
| `NNLaplacian.cpp` | 60 KB | 神经网络封装、训练、Laplacian pyramid |
| `NNLaplacian.h` | 13 KB | 模型接口 |
| `PathTracer.rt.slang` | 80 KB | 修改过的路径追踪器，含 NIRC 采样与残差逻辑 |
| `PathTracer.slang` / `OldPath.slang` | 21 KB / 59 KB | 路径追踪核心/旧版本 |
| `assembler.cs.slang` | 3 KB | 训练样本组装 |
| `buffToTex*.slang` | 2–4 KB | GPU 缓冲转纹理/调试显示 |
| `combine.cs.slang` | 2 KB | 缓存估计 + 残差估计合并 |
| `envMapRequest.cs.slang` | 2.5 KB | 环境贴图采样请求 |
| `gatherOurEstimations.cs.slang` | 2 KB | 收集网络估计 |
| `network_config_nirc*.json` | 1–2 KB | 网络结构/训练超参 |
| `mgpt_flip.py` | 10 KB | Mogwai 场景与 Render Graph 脚本 |
| `tiny-cuda-nn/src/fully_fused_mlp.cu` | 80 KB | 改造过的 tiny-cuda-nn MLP |

### 3.3 与 Falcor 4.4 的耦合点

- 继承 `Falcor::PathTracer`（`RenderPasses/Shared/PathTracer/PathTracer.h`）。
- 使用旧 API：`Falcor::RtProgram`、`RtProgramVars`、`ParameterBlock`、`GpuFence`、`Gui::Widgets`。
- 资源类型为 `Texture::SharedPtr` / `Buffer::SharedPtr`（9.0 已改为 `ref<...>` + GFX 抽象）。
- 通过 `loadRenderPassLibrary('DummyNeuralNetwork.dll')` 加载插件。
- 构建为 VS 动态库项目，非 CMake。

### 3.4 已知构建/运行问题（需要在 Phase 0 修复）

1. `DummyNeuralNetwork.vcxproj` 导入 **CUDA 11.8** props，但 `CudaToolkitCustomDir` 使用 `$(CUDA_PATH_V11_3)`，命名不一致。
2. Debug 配置使用 `compute_86,sm_86`，**无法在 sm_75 的 2060 SUPER 上运行**；Debug 需改为 `compute_75,sm_75`，或只用 Release。
3. Include 路径引用 `$(SolutionDir)..\cub`，仓库中不存在该目录；需确认 tiny-cuda-nn 的 cub 依赖位置或移除。
4. 旧版 Packman/Python 3.6.7 在现代 Windows 上可能需要额外兼容处理。
5. 需要手动放置 NVAPI（R440/R470），并在 `FalcorConfig.h` 中启用 `_ENABLE_NVAPI`。
6. `mgpt_flip.py` 加载了多个 DLL（`MGPTforNRC.dll`、`MGPTInterim.dll` 等），需确认项目中是否都已生成，否则需要精简脚本。

## 4. 总体策略

```text
Falcor 9.0 生产管线（当前仓库，保持稳定）
        ▲
        │  Phase 4：必要时重写/移植 NIRC pass
        │
IVD_NIRC / Falcor 4.4（独立研究沙箱）
        │  Phase 0–2：构建、复现、盘点、基准
        │
        └── NIRCPython / Falcor 7.0（可选，算法对照）
```

### 原则

1. **先复现，后移植**：没有在 4.4 上跑通并量化之前，不谈 9.0 集成。
2. **目录隔离**：4.4 沙箱放在 `F:\project\research\IVD_NIRC`，不要与 `F:\project\Falcor` 混用。
3. **依赖隔离**：Falcor 4.4 使用独立 `PM_PACKAGES_ROOT`（例如 `D:\packman-repo-falcor44`）。
4. **一次只改一个变量**：NIRC、Guiding、CV 分开实验，不混合调参。
5. **无偏性优先**：对比时关闭 Denoiser，使用高 spp 参考图；否则会把降噪收益误认为方差降低。
6. **许可隔离**：GPLv3 代码只放在 4.4 沙箱；9.0 的实现应基于论文与接口重写，避免直接复制。

## 5. 分阶段计划

### Phase 0 — 环境与首次运行（2–4 天）

任务：

- 优先用现有 **CUDA 12.6** 编译 IVD_NIRC（已实测 12.6/13.1 均支持 2060 的 sm_75）；仅当旧代码无法编译时再侧装 CUDA 11.8。
- 克隆 `Mishok43/IVD_NIRC` 到独立目录，启用 Git LFS（仓库对 `.exr/.png/.jpeg` 使用 LFS）。
- 设置独立旧版 Packman 缓存，运行 Falcor 4.4 的依赖引导。
- 下载 NVAPI R470，放入 `Falcor/Source/Externals/.packman/nvapi`，启用 `_ENABLE_NVAPI 1`。
- 用 VS2022 + v142 编译 `Falcor.sln` Release x64；修正 CUDA 11.8 / `compute_75` / cub 路径问题。
- 运行 `Mogwai.exe` + `mgpt_flip.py` + Cornell Box。

交付物：

- `docs/research/environment-falcor44.md`：版本、路径、补丁、构建命令。
- 首张 NIRC 渲染图 + 日志。

验收：

- 无 CUDA/NVAPI 错误，Mogwai 能持续训练并输出图像。
- 记录首次运行耗时、显存占用、GPU 利用率。

### Phase 1 — 源码盘点与可构建矩阵（3–5 天）

任务：

- 运行并验证 `DummyNeuralNetwork`、`NNPathGuiding`、`MGPTInterimCV` 三个已入解决方案的 pass。
- 单独评估 `DummyNeuralNetworkCV`、`PathGuidingNN`（未入解决方案）的可编译性与完整性。
- 标注每个 pass 的入口、数据流、网络结构、训练循环、fence/double-buffer 机制。
- 统计代码量、依赖 API、移植工作量。
- 记录所有硬编码参数、实验开关、未完成代码（TODO/debug artifact）。

交付物：

- `docs/research/ivd-nirc-source-map.md`：文件 → 功能 → 4.4 API → 9.0 对应项。
- 可构建矩阵（pass × 状态 × 缺失依赖）。

验收：

- 每个 pass 都有“可运行 / 可编译不可运行 / 不可编译”的明确结论。
- 能画出 NIRC 的推理与训练数据流图。

### Phase 2 — 基线复现与量化（1–2 周）

任务：

- 建立基线：Falcor 4.4 PathTracer，固定分辨率、spp、相机、种子。
- NIRC 开/关对比；Two-Level MC 参数扫描（缓存样本数、残差样本数、网络更新频率）。
- 场景：Cornell Box（仓库自带）→ Sponza → Bistro（需准备资产）。
- 指标：相同时间下的 MSE、相同 MSE 下的时间、单样本/单次推理成本、训练成本、显存、残差采样比例。
- 无偏性检验：关闭 Denoiser，比较长时间参考图；统计置信区间。
- 记录 2060 SUPER 上的真实性能，不引用 3080 数据。

交付物：

- 基准报告（表格 + 曲线 + 图像对比）。
- 可重复运行的脚本与配置。

验收：

- 复现论文趋势（NIRC 在同时间下优于基线），或明确说明差异原因。
- 给出 2060 SUPER 上的性能边界（分辨率/网络规模/显存）。

### Phase 3 — 移植决策（3–5 天）

决策矩阵：

| 方案 | 优点 | 缺点 | 建议 |
|---|---|---|---|
| 留在 Falcor 4.4 | 改动最小，最快复现 | 技术栈老旧，无法用于生产 | 仅研究基线 |
| 移植到 Falcor 7.0 | 与 NIRCPython 对照方便 | 仍是旧版；额外构建/移植成本 | 可选中间步 |
| 重写到 Falcor 9.0 | 与当前生产管线统一 | 工作量大，API 差异大 | **推荐最终目标** |
| 只做 Python 原型 | 迭代快 | 无法测量真实 GPU 性能 | 仅算法验证 |

建议：

- **主目标：Phase 4 在 Falcor 9.0 中实现原生 NIRC pass**。
- 以 4.4 代码为行为参考，但按 9.0 的 `RenderPass` / `ref<T>` / GFX / Slang 接口重写，避免 GPL 代码直接复制。
- 若目标是尽快发论文/复现，可停在 Phase 2，不进行 9.0 移植。

### Phase 4 — Falcor 9.0 原生 NIRC（3–4 周）

任务：

- 新建 `Source/RenderPasses/NeuralIncidentRadianceCache/`（或独立插件工程）。
- 实现：
  - NIRC 网络（tiny-cuda-nn 或自研 fused MLP）。
  - 缓存积分 + 残差积分的 Two-Level MC。
  - 训练样本收集、模型双缓冲、GPU fence、异步训练。
  - 与 `PathTracer` 的 VBuffer / 材质 / 光源采样对接。
- 先在 Cornell Box 上对齐 4.4 的输出与统计特性，再扩展到 Sponza/Bistro。

验收：

- 与 4.4 基线在固定种子/分辨率下视觉与统计一致（允许实现差异）。
- 9.0 版本在同时间 MSE 上不劣于 4.4 版本。
- 提供开关：NIRC on/off、缓存/残差样本数、训练频率。

### Phase 5 — Neural Path Guiding（2–3 周）

任务：

- 以 `NNPathGuiding` / `PathGuidingNN` 为参考，梳理方向 PDF、混合采样、MIS 适配。
- 在 9.0 中实现独立 guiding 网络与方向采样；先与 BSDF 采样按 α 混合（α=0.25/0.5/0.75 对比）。
- 保留原有 BSDF/Light MIS；重新推导所有 PDF 权重。
- 与 NIRC 分开训练、分开评估；后续再尝试共享编码 + 双输出头。

验收：

- 方向 PDF 归一化正确；无偏性检验通过。
- 在相同时间下 MSE 低于仅 NIRC。

### Phase 6 — Neural Control Variates（2–3 周）

任务：

- 以 `DummyNeuralNetworkCV` / `MGPTInterimCV` 为参考，梳理 CV 估计器与残差结构。
- 实现独立 CV 估计，验证与 NIRC 的组合方式。
- 进行无偏性测试与方差分解。

验收：

- 加入 CV 后，在相同时间下进一步降低 MSE，且无系统偏差。
- 给出 NIRC / Guiding / CV 三者组合的消融表。

### Phase 7 — 工程化与基准（2 周）

任务：

- CUDA Graphs、FP16/Tensor Core 推理、模型参数双缓冲、异步流。
- 自动 benchmark（固定场景、分辨率、spp、种子、重复次数）。
- EXR/HDR 输出；可选多 GPU 调度（若有第二台机器）。
- 文档、脚本、可复现实验清单。

验收：

- 一键生成基准报告；结果可重复。
- 训练/推理开销有明确 profiling。

### 总工期估算

| 阶段 | 工期 |
|---|---|
| Phase 0–1 | 1–1.5 周 |
| Phase 2 | 1–2 周 |
| Phase 3 | 0.5–1 周 |
| Phase 4 | 3–4 周 |
| Phase 5 | 2–3 周 |
| Phase 6 | 2–3 周 |
| Phase 7 | 2 周 |
| **合计** | **12–16 周**（不含 30% 缓冲） |

> 仅复现论文（Phase 0–2）约 **3–4 周**；这是建议先完成的最小目标。

## 6. 实验矩阵与指标

| 编号 | 配置 | 目的 |
|---|---|---|
| A | PathTracer 基线 | 参考 |
| B | + NIRC | 缓存收益 |
| C | + Guiding | 采样收益 |
| D | + CV | 方差收益 |
| E | NIRC + Guiding | 组合收益 |
| F | NIRC + Guiding + CV | 最终方案 |

指标：

1. 相同 MSE 下的渲染时间。
2. 相同渲染时间下的 MSE。
3. 单条路径平均成本。
4. 单次网络推理成本。
5. 训练成本 / 收敛速度。
6. 残差采样比例。
7. 显存占用。
8. 无偏性统计检验（关闭 Denoiser，高 spp 参考）。

## 7. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 只有 2060 SUPER 8GB | 训练慢、分辨率受限 | 小网络/低分辨率起步；限制 hash grid；必要时远程用更强 GPU |
| 没有 Quadro RTX 6000 | 双卡分工不可行 | 先做单卡；确认设备位置后再设计多机流程 |
| CUDA 11.8 与现有 13.1 冲突 | 构建失败 | 侧装，独立环境变量；项目级指定 CUDA 版本 |
| Falcor 4.4 旧依赖/旧 Packman | 下载或构建失败 | 独立缓存；必要时手动下载包；保留完整日志 |
| NVAPI 缺失 | PathTracer 无法运行 | 手动下载 R470，放入 `.packman/nvapi` |
| Debug 使用 sm_86 | 2060 无法运行 | 改为 sm_75，或只用 Release |
| `cub` 路径缺失 | 编译失败 | 检查 tiny-cuda-nn 依赖，修正 include |
| 研究代码质量 | 调试成本高 | 先跑通再重构；保留原始分支 |
| GPLv3 许可 | 产品化/分发受限 | 4.4 沙箱隔离；9.0 重写；必要时咨询许可 |
| API 迁移工作量大 | 工期超预期 | 先完成 Phase 2 再承诺 Phase 4；按 pass 增量移植 |
| 训练不稳定 | 结果不可复现 | 固定种子、记录完整配置、多次重复 |

## 8. 里程碑

| 里程碑 | 内容 | 验收 |
|---|---|---|
| M0 | 环境就绪 | Falcor 4.4 + NIRC 首次运行成功 |
| M1 | 源码地图 | 所有 pass 状态明确，数据流图完成 |
| M2 | 基线复现 | 2060 SUPER 上的性能/MSE 报告 |
| M3 | 移植方案 | 4.4 → 9.0 API 映射与工作量评估 |
| M4 | 9.0 NIRC | 与 4.4 统计一致，性能不劣化 |
| M5 | Guiding | 无偏，同时间 MSE 改善 |
| M6 | CV | 无偏，进一步改善 |
| M7 | 最终基准 | 可复现的消融与报告 |

## 9. 待确认

1. **Quadro RTX 6000 在哪台机器上？** 是否可远程使用？
2. **GPLv3 是否可接受？** 仅内部研究，还是未来要产品化/开源？
3. **目标优先级**：复现论文、发论文、学位课题，还是产品功能？
4. **时间预算**：是否按 12–16 周规划？
5. **场景资产**：Sponza/Bistro 是否已有？是否接受下载数 GB 资产？
6. **是否需要 Falcor 7.0 沙箱**，还是直接从 4.4 到 9.0？

## 10. 立即可执行（待确认后）

1. 用 CUDA 12.6 尝试编译 IVD_NIRC；失败再安装 CUDA 11.8（侧装，约 3 GB 下载）。
2. 克隆 `IVD_NIRC` 到 `F:\project\research\IVD_NIRC`（含 LFS）。
3. 运行 Falcor 4.4 依赖引导（独立缓存）。
4. 放置 NVAPI R470，编译 `Falcor.sln` Release x64。
5. 跑通 Cornell Box，产出首张 NIRC 图与性能日志。
6. 开始 Phase 1 源码盘点。

## 11. 现在不建议做的事

- ❌ 不要把 `DummyNeuralNetwork`（4.4）直接复制进 Falcor 9.0。
- ❌ 不要第一天就重写 tiny-cuda-nn kernel 或 Tensor Core 推理。
- ❌ 不要用 RTX 3080/4080 的论文数据推算 2060 SUPER/Quadro RTX 6000 的性能。
- ❌ 不要在开启 Denoiser 的情况下比较“神经网络是否降低了方差”。
- ❌ 不要同时改 NIRC、Guiding、CV 三个变量。
