# NIRC 基准测试记录（RTX 2060 SUPER / CUDA 12.6）

> 日期：2026-12-12
> 沙箱：`F:\project\research\IVD_NIRC`（Falcor 4.4 + CUDA 12.6，GPLv3 研究代码）
> 主仓库：`F:\project\Falcor`（本文件所在仓库，仅做记录）

## 1. 测试环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 2060 SUPER，8 GB，sm_75 |
| 驱动 | 610.88 |
| CUDA | 12.6（本机另有 13.1，未用于本沙箱） |
| 框架 | Falcor 4.4（IVD_NIRC），ReleaseD3D12 |
| 编译器 | VS2022 v143 工具集 |
| 分辨率 | 640 x 360 |
| 场景 | Arcade（`F:\project\Falcor\media\Arcade\Arcade.pyscene`） |
| 预热 / 测量帧数 | 32 / 128 |
| 时钟 | 暂停，逐帧手动推进 |

## 2. 总体结果

| 配置 | 墙钟耗时 | FPS | 备注 |
|---|---|---|---|
| **NIRC**（VBufferRT + DummyNeuralNetwork + ToneMapper） | **11.419 ms/帧** | **87.6** | 测量结束时 `training_epoch=160`，`training_error=0.1374` |
| **MinimalPathTracer**（GBufferRT + MPT + ToneMapper） | **0.565 ms/帧** | **1768.6** | 基线对照，未做质量对齐 |

> 注意：两者不是等质量对比。NIRC 每帧做缓存推理 + 训练 + 残差路径追踪；MPT 只有一个简单的 1 spp 路径追踪器。该表用于量级参考，不用于结论“快多少倍”。

## 3. 各阶段 GPU 耗时（profiler 平均值，毫秒）

### NIRC

| 阶段 | ms | 占比（相对 DummyNeuralNetwork 10.172 ms） |
|---|---|---|
| `/onFrameRender` | 10.723 | - |
| `RenderGraphExe::execute()` | 10.291 | - |
| `DummyNeuralNetwork`（整个 pass） | **10.172** | 100% |
| └ 光线追踪 - Predicting | 2.457 | 24.2% |
| └ 光线追踪 - Training | 0.148 | 1.5% |
| └ Merge estimated radiance and predicted | 0.024 | 0.2% |
| └ Merge predicted CV for all bounces | 0.020 | 0.2% |
| └ 神经网络计算（未命名事件/ CUDA 推理与训练） | **≈ 7.52**（推导值） | ≈ 73.9% |
| `VBufferRT` | 0.088 | - |
| `AccumulateFrontBuffer` | 0.019 | - |
| `ToneMappingPass` | 0.012 | - |
| `renderUI` | 0.017 | - |

推导：`10.172 - 2.457 - 0.148 - 0.024 - 0.020 ≈ 7.52 ms`。

### MinimalPathTracer

| 阶段 | ms |
|---|---|
| `/onFrameRender` | 0.485 |
| `RenderGraphExe::execute()` | 0.399 |
| └ `GBufferRT`（含 raytraceScene） | 0.243 |
| └ `MinimalPathTracer`（含 raytraceScene） | 0.142 |
| `ToneMappingPass` | 0.014 |
| `renderUI` | 0.017 |

## 4. 观察

1. **NIRC 的主要开销在神经网络计算**：D3D12 profiler 只能看到光线追踪和合并阶段，约 7.5 ms（≈74%）落在未单独命名的 CUDA 推理/训练内核上。
2. 光线追踪只占 NIRC pass 的约 26%；优化网络推理（FP16、Tensor Core、批处理、双缓冲）比优化光线追踪更有收益。
3. VBufferRT 只有 0.088 ms，说明场景求交不是瓶颈。
4. `training_epoch` 按每帧 +1 增长（32 预热 + 128 测量 = 160），在线训练确实在运行。
5. MPT 基线极快（0.565 ms），但每帧只有 1 spp 且无缓存/训练；NIRC 用更多算力换取收敛速度，需要后续用相同 MSE 比较才有意义。

## 5. 复现

沙箱脚本：

- `F:\project\research\IVD_NIRC\bench.py`：构建 NIRC 或 MPT 图，预热、测量、抓取 profiler，输出 JSON/TXT。
- `F:\project\research\IVD_NIRC\summarize_bench.py`：汇总 JSON 中的 gpuTime 平均值。
- 仓库副本：`tools/bench/bench.py`、`tools/bench/summarize_bench.py`。

运行：

```bat
cd F:\project\research\IVD_NIRC\Falcor\Bin\x64\Release
set BENCH_MODE=nirc
Mogwai.exe --silent --script F:\project\research\IVD_NIRC\bench.py --logfile ... --width 640 --height 360
set BENCH_MODE=mpt
Mogwai.exe --silent --script F:\project\research\IVD_NIRC\bench.py --logfile ... --width 640 --height 360
```

输出：

- `F:\project\research\IVD_NIRC\output\bench_nirc.json` / `.txt`
- `F:\project\research\IVD_NIRC\output\bench_mpt.json` / `.txt`

## 6. 局限与下一步

- [ ] 两者未做等质量对比：需要固定参考图，计算相同时间下的 MSE / 相同 MSE 下的时间。
- [ ] NIRC 的神经网络阶段没有细分事件：可给 `NNLaplacian` 的推理/反向传播加 profiler 标记。
- [ ] 分辨率 / spp / 网络规模扫描尚未进行。
- [ ] Denoiser 必须关闭后再比较方差，避免把降噪收益当成积分方差降低。
- [ ] 可在 CUDA 13.1 下重复同一基准，验证“本机两版本均可用”的性能差异。
