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

## 6. 分辨率扫描（NIRC vs MinimalPathTracer）

同一场景、同一图配置，仅改变分辨率；预热 32 帧、测量 128 帧。640x360 与 1280x720/1920x1080 为多次重复的中位数/稳定值（320x180 为单次）。

### NIRC

| 分辨率 | ms/帧 | FPS | 备注 |
|---|---|---|---|
| 320x180 | 11.256 | 88.8 | 单次；固定开销主导 |
| 640x360 | **11.05** | 90.5 | 3 次重复：11.045 / 11.063 / 11.054 |
| 1280x720 | **23.63** | 42.3 | 2 次重复：23.520 / 23.743 |
| 1920x1080 | **40.99** | 24.4 | 2 次重复：41.045 / 40.925；8 GB 显存未 OOM |

### MinimalPathTracer（基线）

| 分辨率 | ms/帧 | FPS |
|---|---|---|
| 320x180 | 0.399 | 2507 |
| 640x360 | 0.552 | 1813 |
| 1280x720 | 1.142 | 875 |

### 观察

1. **低分辨率下是固定开销主导**：320x180 与 640x360 都是约 11 ms，说明网络推理/训练的成本与分辨率关系不大（瓶颈在固定的网络与训练步），提高分辨率几乎“免费”直到像素量追上固定成本。
2. **高分辨率开始线性扩展**：720p 约 23.6 ms，1080p 约 41 ms，接近像素数比例。
3. **1080p 在 8 GB 上可运行**，未出现显存不足。
4. **同分辨率下 NIRC 约为 MPT 的 20–28 倍耗时**（非等质量对比；NIRC 含缓存推理、在线训练和残差采样）。
5. **测量波动必须重复**：扫描中曾出现 640x360 = 24.5 ms 的异常值，而三次重复均为 11.05 ms。建议所有基准至少重复 3 次取中位数。

## 7. 收敛/质量对比（320x180）

参考图：同一 NIRC pass 在 `IsNRCEnable=False` 下渲染 512 帧并逐帧平均（512 spp），作为该配置的收敛参考。指标对 tone-mapped 8-bit PNG 计算。

| 配置 | PSNR (dB) | MSE |
|---|---|---|
| 纯路径追踪基线，64 帧平均 | **34.646** | 22.31 |
| NIRC 单帧（第 64 帧） | 17.126 | 1260.31 |
| NIRC 单帧（第 128 帧） | 17.052 | 1281.87 |
| **NIRC，64 帧平均** | **35.013** | **20.50** |

观察：

1. **NIRC 单帧噪声很大**（约 17 dB），不适合作为单帧交付结果。
2. **NIRC 64 帧平均略优于纯路径追踪 64 帧平均**（35.01 vs 34.65 dB），说明缓存估计虽然单帧方差高，但长期平均是有竞争力的。
3. 亮度均值几乎一致（参考 70.08，NIRC 各阶段 69.9–70.4），不是曝光偏差，而是噪声/方差。
4. 参考图本身仍含噪声，PSNR 只用于相对比较。

### 成本对比（640x360，同一 pass）

| 配置 | 墙钟 ms/帧 | pass GPU ms |
|---|---|---|
| `IsNRCEnable=True` | 11.304 | 10.284 |
| `IsNRCEnable=False` | 12.154 | 10.911 |

**重要发现**：关闭 `IsNRCEnable` 并没有降低耗时，光线追踪子阶段（Predicting 2.4 ms、Training 0.15 ms）也几乎不变。该开关只影响最终组合/展示，不能作为“无神经网络”的成本基线。

另外验证了“低分辨率受 vsync 限制”的假设：**该假设不成立**。一个只含 VBufferRT + ToneMapper 的空图在 640x360 下为 **0.398 ms/帧（2509.6 fps）**，远高于 90 Hz；而 Falcor 的 `DeviceDesc::enableVsync` 默认就是 `false`。因此 320x180 与 640x360 的约 11 ms 是 NIRC pass 的真实成本，不是垂直同步上限。

## 8. 神经网络阶段细分计时

`NNLaplacian::fit()` 与 `NNLaplacian::predict()` 中已有的 `cudaEventRecord/ElapsedTime` 计时已启用，并改为写入 Falcor 日志（`logInfo`）。

### 阻塞与解决

- 直接定义 `PROFILER` 会污染 tiny-cuda-nn 的 NVRTC 编译；
- 运行时 tcnn 的 JIT 编译报 `NVRTC error: identifier "__half" is undefined`（`relative_l2_luminance_kernel.h`）；
- 尝试强制 fp32 会破坏 `fully_fused_mlp.cu` 的显式半精度实例化；改用 `sm_75` 也未解决；
- **最终解法**：通过环境变量给 NVRTC 预包含真实的 `cuda_fp16.h`（8.3 短路径以避开空格）：

```bat
set JITIFY_OPTIONS=--pre-include=C:\PROGRA~1\NVIDIA~2\CUDA\v12.6\include\cuda_fp16.h
```

### 结果（640x360，Arcade，4 预热 + 16 测量）

cudaEvent 计时，单位 ms：

| 阶段 | 调用次数 | 首次（JIT 预热） | 稳态均值 | 稳态中位数 |
|---|---|---|---|---|
| Neural Fit（训练/反向） | 21 | 222.17 | **6.93** | 5.88 |
| Neural Inference（推理） | 21 | 22.52 | **2.15** | 1.88 |
| 合计 | | | **9.07** | 8.30 |

交叉验证：光线追踪（Predicting 2.46 + Training 0.15 = 2.61 ms）+ 神经网络 9.07 ms ≈ 11.7 ms，与墙钟 11.3 ms 基本吻合（计时点的 `cudaEventSynchronize` 会轻微改变重叠，±10% 以内）。

结论：**约 9 ms（约 80%）的网络开销中，训练/反向传播约 6.9 ms、推理约 2.2 ms**。优化优先级应是训练（更小的网络、更低的更新频率、FP16/Tensor Core）而不是光线追踪。

## 9. 神经网络计时随分辨率的变化

启用 NN 计时后重跑（4 预热 + 16 或 32 测量帧；稳态值排除首帧 JIT 预热）：

| 分辨率 | fit 均值 | inference 均值 | 合计 | 样本 |
|---|---|---|---|---|
| 320x180 | 5.86 | 1.08 | **6.94** | 16 帧 |
| 640x360 | 7.83 | 1.82 | **9.66** | 36 帧 |
| 1280x720 | 8.00 | 4.58 | **12.58** | 36 帧 |

趋势：**推理耗时随分辨率明显增长**（1.08 → 1.82 → 4.58 ms，按像素近似线性），**训练耗时基本平坦**（5.9 → 7.8 → 8.0 ms，受固定训练批次影响）。

注意：首轮 640x360 扫描曾得到 fit 21.07 / inference 4.59 ms 的异常值，重复 36 帧后为 7.83 / 1.82 ms；单次结果不可靠。

## 10. 网络规模与画质/耗时权衡

把主网络从 `n_neurons=64, n_hidden_layers=4` 减为 `n_hidden_layers=2`（`n_neurons=32` 被 FullyFusedMLP 拒绝），在 320x180 下跑 64 帧并平均，与 512 帧参考图比较：

| 配置 | PSNR (dB) | MSE | training_error（64 帧） | fit ms | inference ms |
|---|---|---|---|---|---|
| 原始 64x4 层 | **35.013** | 20.50 | 0.137 | 5.86 | 1.08 |
| 缩减 64x2 层 | **34.482** | 23.17 | 0.371 | 7.23 | 0.99 |

结论：

- 减少一半隐藏层后画质下降 **0.53 dB**，训练误差从 0.137 升至 0.371；
- **fit/inference 耗时没有改善**（7.23 / 0.99 vs 5.86 / 1.08，均在噪声范围内），说明该网络的成本更多来自固定开销/内存访问，而不是层数本身；
- 因此“缩小网络”不是有效的加速手段；更值得尝试的是降低训练更新频率或使用 Tensor Core/FP16。

## 11. 训练更新频率减半

在 `DummyNeuralNetwork.cpp` 的 `model->fit` 处加入隔帧训练开关（环境变量 `FALCOR_HALF_TRAIN`），320x180、64 帧、两次重复：

| 配置 | fit/帧 | inference/帧 | PSNR (dB) | training_error（64 帧） |
|---|---|---|---|---|
| 原始（每帧训练） | 5.95 / 8.17（均值 7.06） | 0.73 / 1.28 | 34.380 / 34.808（均值 34.59） | 0.239 |
| 半频训练（隔帧） | 3.82 / 4.09（均值 3.96） | 1.67 / 1.14 | 34.523 / 34.208（均值 34.37） | 0.347 |

结论：

- 训练耗时下降约 **44%**（7.06 → 3.96 ms/帧），inference 不变（差异为噪声）；
- PSNR 平均下降 **0.22 dB**，在单次运行的波动范围（±0.4 dB）内，**没有显著画质损失**；
- 瞬时训练误差更高（0.239 → 0.347），但 64 帧平均后的图像质量基本相同；
- 因此“隔帧训练”是当前硬件上性价比最高的加速选项，比缩小网络更有效（后者画质 -0.53 dB 且无提速）。

## 12. 训练间隔扫描（寻找画质拐点）

`FALCOR_TRAIN_INTERVAL=N` 控制每 N 帧训练一次（`FALCOR_HALF_TRAIN` 等价于 N=2）。320x180、64 帧：

| 间隔 | fit/帧 | inference/帧 | PSNR (dB) | MSE |
|---|---|---|---|---|
| 1（每帧） | 5.68 | 0.68 | **34.764** | 21.71 |
| 2 | 2.72 | 0.81 | **33.610** | 28.32 |
| 3 | 1.94 | 0.93 | **32.589** | 34.51 |
| 4 | 1.78 | 0.96 | **32.554** | 36.12 |

间隔 3 为两次重复的中位数（PSNR 33.141 / 32.037，fit/frame 2.06 / 1.81）。

结合上一节间隔 2 的两次重复（34.523 / 34.208，均值 34.37）与间隔 1 的两次重复（34.380 / 34.808，均值 34.59）：

- 间隔 2：fit 成本约降 50%，PSNR 平均损失约 **0.4–0.5 dB**；
- 间隔 4：fit 成本约降 70%，PSNR 损失约 **2.2 dB**，开始明显劣化；
- **拐点在间隔 2**：小幅画质损失换取一半训练成本；间隔 4 不划算。

结合重复测量（间隔 2 与 4 各 3 次）：

| 间隔 | fit/帧（中位数） | PSNR 各次 | PSNR 中位数 |
|---|---|---|---|
| 2 | **3.37** | 34.538 / 34.885 / 34.672 | **34.672** |
| 4 | **1.45** | 31.201 / 32.515 / 34.461 | **32.515** |

- 间隔 4 相对间隔 2：fit 再省 **1.92 ms/帧**，但 PSNR 中位数低 **2.16 dB**，且三次结果跨度达 3.3 dB（31.2–34.5），训练明显不稳定；
- 间隔 2 的 PSNR（34.67）与间隔 1（约 34.6）在噪声范围内相同，而 fit 成本约为其一半；
- **结论：拐点确认在间隔 2，间隔 4 不可取。**

### 更高分辨率验证（640x360）

参考图：同配置 `IsNRCEnable=False` 渲染 256 帧平均。每种间隔重复 3 次：

| 间隔 | PSNR 三次 | PSNR 中位数 | fit/帧中位数（范围） |
|---|---|---|---|
| 1 | 35.864 / 35.857 / 35.805 | **35.857** | 25.15（7.71–34.73） |
| 2 | 35.379 / 35.384 / 35.468 | **35.384** | 13.27（2.96–13.65） |

- PSNR 损失 **0.473 dB**，与 320x180 下的约 0.45 dB 一致；
- fit 成本中位数约减半（25.15 → 13.27 ms），但 640x360 下单次计时波动很大（可能受后台 GPU 负载/温度影响），只能视为近似；
- **拐点在 640x360 下同样成立：间隔 2 以约一半训练成本换取约 0.5 dB 的画质损失。**

### FP16 组合

检查 `tiny-cuda-nn/common.h`：`network_precision_t` 默认已经是 `__half`，即当前网络推理/训练已经在使用 FP16 精度。尝试强制 fp32 会导致 `fully_fused_mlp.cu` 的显式半精度实例化编译失败，因此没有可独立切换的“FP16 开关”可做 A/B 对比。若要进一步提速，需要 Tensor Core/FP8 等更深的网络内核改造，而不是简单配置。

## 13. Nsight Systems 交叉验证

用 Nsight Systems 2025.5.2 对 16 帧 NIRC 采集 CUDA kernel：

```bat
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none -o nirc_profile -- Mogwai.exe --silent --script bench.py ...
nsys stats --report cuda_gpu_kern_sum --format table nirc_profile.nsys-rep
```

### 内核汇总

- 26 个不同内核，CUDA kernel 总时间 **59.41 ms / 16 帧 = 3.71 ms/帧**
- 按类别：训练相关 **43.0 ms（72.4%）**、推理/混合 **9.59 ms（16.1%）**、其他 **6.82 ms（11.5%）**

Top 内核：

| 内核 | 总时间 ms | 次数 | 占比 |
|---|---|---|---|
| `adam_step<__half>` | 24.27 | 68 | 40.8% |
| `ema_step_half_precision<__half>` | 15.55 | 68 | 26.2% |
| `cutlass GemmSplitKParallel` | 4.16 | 340 | 7.0% |
| `tcnn::kernel_grid<__half>` | 3.39 | 85 | 5.7% |
| `tcnn::kernel_mlp_fused`（前向） | 2.81 | 15 | 4.7% |
| `tcnn::kernel_grid_backward` | 1.66 | 68 | 2.8% |
| `tcnn::kernel_mlp_fused`（反向） | 1.16 | 68 | 2.0% |
| `relative_l2_luminance_loss_lod<__half>` | 0.23 | 68 | 0.4% |

### 与 cudaEvent 的对比

| 指标 | cudaEvent | Nsight |
|---|---|---|
| 训练占比 | 6.93 / 9.07 ≈ **76%** | 43.0 / 59.4 ≈ **72%** |
| 推理占比 | 2.15 / 9.07 ≈ 24% | 9.59 / 59.4 ≈ 16% |
| 每帧合计 | **9.07 ms** | **3.71 ms** |

结论：

- 两种方法都表明**训练（adam + EMA 更新）是最大开销**，约占 72–76%，推理次之；排序与比例一致。
- 绝对值不同：Nsight 只统计 kernel 执行时间（3.71 ms/帧），cudaEvent 窗口还包含流同步与等待间隙（9.07 ms/帧），墙钟还包括 D3D12 光线追踪（约 2.6 ms）和 CPU 开销。
- 若要继续优化，应优先减少训练频率或优化 `adam_step` / `ema_step` 两个内核。

### 训练间隔对主导内核的影响

同样 16 帧、320x180，分别采集 `FALCOR_TRAIN_INTERVAL=1` 与 `=2`：

| 间隔 | kernel 总计 | `adam_step` | `ema_step` | adam+ema |
|---|---|---|---|---|
| 1 | 59.41 ms | 24.27 ms（68 次） | 15.55 ms（68 次） | **39.82 ms** |
| 2 | 35.19 ms | 12.98 ms（36 次） | 8.28 ms（36 次） | **21.26 ms** |
| 3 | 25.74 ms | 8.66 ms（24 次） | 5.55 ms（24 次） | **14.21 ms** |

- `adam_step` 从 24.27 降到 12.98（间隔 2）、8.66 ms（间隔 3）；`ema_step` 从 15.55 降到 8.28、5.55 ms；
- kernel 总时间从 59.41 降到 35.19（间隔 2）、25.74 ms（间隔 3）；
- 与画质测量结合：间隔 2 损失约 0.5 dB；间隔 3 约 32.59 dB、间隔 4 约 32.55 dB，两者画质几乎相同，但间隔 3 的成本更高（fit 1.94 vs 1.45 ms/帧），因此**间隔 3 被间隔 4 支配、没有使用价值**。

**决定**：默认采用间隔 2；不再继续降低训练频率。下一步若要提速，应针对 `adam_step`/`ema_step` 本身（例如减少优化器更新步数、只更新部分参数、或更激进的低精度/融合内核）。

## 14. 优化器/EMA 更新间隔

在 `Trainer::optimizer_step` 加入 `FALCOR_OPT_INTERVAL=N` 开关：训练前向/反向照常每帧执行，但优化器（Adam）与 EMA 更新每 N 次训练步才执行一次。

### Nsight 内核汇总（16 帧，320x180）

两次背靠背采集（第一次采集受 GPU 时钟/负载影响，数据不可比，已丢弃）：

| 配置 | kernel 总计 | adam 次数 / 总时间 / 中位 | ema 次数 / 总时间 / 中位 |
|---|---|---|---|
| 基线（每步更新） | 51.38 ms | 68 / 20.12 ms / 295.4 µs | 68 / 13.14 ms / 192.5 µs |
| `FALCOR_OPT_INTERVAL=2` | 33.07 ms | 34 / 10.06 ms / 295.6 µs | 34 / 6.58 ms / 193.1 µs |

- 调用次数精确减半（68 → 34）；
- 单次调用耗时中位数不变（adam 295.4 → 295.6 µs，ema 192.5 → 193.1 µs）；
- adam+ema 总时间恰好减半（33.26 → 16.64 ms），kernel 总时间减少约 1.14 ms/帧。

### 画质（320x180，64 帧平均）

| 配置 | PSNR 两次 | PSNR 中位 |
|---|---|---|
| 基线（间隔 1） | 34.764 | ~34.6–34.76 |
| 训练间隔 2（TRAIN=2） | 34.538 / 34.885 / 34.672 | 34.672 |
| **OPT=2** | 34.872 / 34.438 | **34.655** |
| **OPT=3** | 34.199 / 29.010 / 33.507 | **33.507** |

OPT=3 的 Nsight 数据（同会话 base 对照）：adam 23 次 / 8.30 ms / 中位 360.5 µs，ema 23 次 / 5.31 ms / 中位 230.8 µs；单次中位与基线一致，次数约为 1/3，总时间约为 1/3。该会话的 base 采集本身偏慢（adam 中位 510.9 µs），故只比较次数与单次中位。

结论：

- 优化器/EMA 更新减半后，**64 帧平均 PSNR 与基线在噪声范围内相同（约 34.65 dB）**；
- OPT=3 时 PSNR 中位降到 33.507 dB，且三次跨度达 5.2 dB（29.0–34.2），**明显不稳定**；
- **OPT 的拐点同样是 2**，与训练间隔的结论一致；
- 与“训练间隔 2”相比，优化器间隔 2 保留了每帧的前向/反向（梯度更新更及时），同时节省了约 1.1 ms/帧的 kernel 时间；
- fit/帧的墙钟测量噪声较大（29.15 / 5.57 ms），以 Nsight 的内核时间为准；
- 这是一个可行的加速选项，可与训练间隔组合进一步实验（例如 OPT=2 + TRAIN=2）。

## 15. OPT=2 + TRAIN=2 组合

同一会话背靠背采集 4 个配置（16 帧，320x180）：

| 配置 | kernel 总计 | adam：次数 / 总时间 / 中位 | ema：次数 / 总时间 / 中位 |
|---|---|---|---|
| base | 60.21 ms | 68 / 24.65 ms / 360.9 µs | 68 / 15.76 ms / 230.8 µs |
| OPT=2 | 75.05 ms | 34 / 22.13 ms / 360.7 µs | 34 / 22.36 ms / 230.7 µs |
| TRAIN=2 | 73.99 ms | 36 / 25.46 ms / 686.9 µs | 36 / 21.90 ms / 404.2 µs |
| **OPT=2 + TRAIN=2** | **24.10 ms** | 18 / 6.36 ms / 360.7 µs | 18 / 4.06 ms / 230.1 µs |

说明：

- 本会话中 OPT=2 / TRAIN=2 的 kernel 总计被时钟/负载抬高，不能直接用总计比较；**次数与单次中位数**更可靠。
- OPT=2：次数减半、单次不变 → 总时间减半。
- TRAIN=2：次数减半但单次中位时间约翻倍（adam 686.9 µs），总时间基本不变；推测是跳帧后每次训练的数据量更大。
- 组合：次数降���约 1/4（18 次），单次中位与基线相同，kernel 总计约为基线的 40%。

### 画质（320x180，64 帧平均，3 次）

| 组合 | PSNR 三次 | PSNR 中位 | fit/帧 |
|---|---|---|---|
| OPT=2 + TRAIN=2 | 31.116 / 32.397 / 34.195 | **32.397 dB** | 2.22 / 2.21 / 3.06 ms |

与单独配置对比：

| 配置 | PSNR 中位 | 相对组合的优势 |
|---|---|---|
| OPT=2 | 34.655 | +2.26 dB |
| TRAIN=2 | 34.672 | +2.28 dB |
| **OPT=2 + TRAIN=2** | **32.397** | - |

结论：

- 两者**在成本上可以叠加**：优化器/EMA 启动次数降到约 1/4，kernel 总时间约为基线的 40%；
- 但**画质劣化是超线性的**：单独任一项约 -0.5 dB 或更少，组合却约 -2.3 dB，且三次结果跨度达 3.1 dB（31.1–34.2），稳定性差；
- 因此**不推荐组合使用**；`OPT=2` 单独使用是当前最佳的质量/成本点。

## 16. EMA 单独降频（内核级优化）

在 `EmaOptimizer::step` 中加入 `FALCOR_EMA_INTERVAL=N`：Adam 仍每步更新，只降低 EMA 内核的调用频率。

### Nsight 内核汇总（同会话背靠背，16 帧，320x180）

| 配置 | kernel 总计 | adam：次数 / 总时间 / 中位 | ema：次数 / 总时间 / 中位 |
|---|---|---|---|
| base | 60.13 ms | 68 / 24.54 ms / 360.7 µs | 68 / 15.70 ms / 230.8 µs |
| **EMA=2** | **51.62 ms** | 68 / 24.26 ms / 360.4 µs | **34 / 7.77 ms / 230.7 µs** |

- EMA 调用次数减半（68 → 34），单次中位不变，EMA 总时间减半（15.70 → 7.77 ms）；
- Adam 完全不受影响（68 次，总时间不变）；
- kernel 总计下降 **14.2%**（60.13 → 51.62 ms）。

### 画质（320x180，64 帧平均，3 次）

| 配置 | PSNR 三次 | PSNR 中位 | fit/帧中位 |
|---|---|---|---|
| **EMA=2** | 32.824 / 34.447 / 34.416 | **34.416 dB** | 6.37 ms |

结论：

- EMA 单独降频是一个**可行的内核级优化**：EMA 时间减半、Adam 保持每步更新；
- PSNR 中位 34.416 dB，与 OPT=2（34.655）和基线（约 34.6–34.76）相差在噪声范围内（约 -0.2 dB）；
- 相比 OPT=2，它保留了 Adam 的更新频率但总节省更少（14% vs 约 35%）；
- 适合“希望保留 Adam 更新、但想省掉一半 EMA”的场景；若目标是最大加速且可接受约 0.5 dB 损失，OPT=2 仍是更好的选择。

### 640x360 验证

同会话背靠背 Nsight（16 帧）：

| 配置 | kernel 总计 | adam：次数 / 总时间 | ema：次数 / 总时间 |
|---|---|---|---|
| base | 161.24 ms | 68 / 53.01 ms | 68 / 32.73 ms |
| **EMA=2** | **81.77 ms** | 68 / 28.48 ms | **34 / 6.66 ms** |

注：两次采集之间仍有 GPU 时钟差异（Adam 间隔未变但总时间不同），因此以**调用次数**为准：EMA 68 → 34，Adam 保持 68。

画质（64 帧平均，3 次）：

| 配置 | PSNR 三次 | PSNR 中位 |
|---|---|---|
| 基线（640x360，间隔 1） | 35.864 / 35.857 / 35.805 | 35.857 dB |
| 训练间隔 2（640x360） | 35.379 / 35.384 / 35.468 | 35.384 dB |
| **EMA=2（640x360）** | 35.613 / 35.412 / 35.316 | **35.412 dB** |

- EMA=2 相对基线损失 **0.445 dB**，与 320x180 下约 0.2–0.35 dB 的量级一致；
- 与训练间隔 2（35.384 dB）几乎相同，但 EMA=2 保留了每帧的 Adam 更新；
- 三次结果跨度仅 0.3 dB，比 TRAIN/OPT 高间隔时稳定得多。

## 17. 融合 adam_step / ema_step 的可行性评估

### 现状

- `EmaOptimizer` 持有 `std::unique_ptr<Optimizer<T>> m_nested`（类型擦除），只能调用 `m_nested->step(...)`，**拿不到 Adam 内部的状态**（一阶/二阶矩、超参数）。
- `adam_step` 内核更新 `weights` 与 Adam 的矩，`ema_step_*` 随后再读写一遍 `weights` 并更新 `m_weights_ema`。两个内核串行依赖（EMA 使用 Adam 更新后的权重）。
- 单次内核耗时（320x180）：adam ≈ 360.7 µs，ema ≈ 230.8 µs（EMA 约占两者之和的 39%）。

### 可选融合方案与代价

| 方案 | 做法 | 代价 | 风险 |
|---|---|---|---|
| A. 下转型 | `EmaOptimizer` 识别并访问 `AdamOptimizer` 的私有状态 | 中 | 破坏优化器解耦，任何 Adam 内部改动都会影响 EMA |
| B. 后处理钩子 | 在 `Optimizer` 接口中增加“权重更新后、返回前”的回调，由 Adam 内核顺带执行 EMA | 高 | 需要改所有优化器与内核签名 |
| C. Trainer 级合并 | 把 EMA 参数传入 Adam step | 高 | 破坏分层，难以维护 |

### 预期收益

融合最多省去一次对 `weights` 的全局读写和一次内核启动。乐观估计只能减少 EMA 内核的 30–50%，即 320x180 下约 **0.07–0.12 ms/帧**；而已经实现的间隔优化可节省 **0.5–1.1 ms/帧**，且无需改内核结构。

### 结论

- **当前架构下不值得融合**：收益小于已有的间隔方案，工作量与回归风险却高得多。
- “减少 Adam 更新步数”已经由 `FALCOR_OPT_INTERVAL` 覆盖（它同时跳过 Adam 与 EMA）；不存在有意义的“只跳过 Adam、保留 EMA”的间隔，因为 EMA 依赖 Adam 更新后的权重。
- 若未来要榨取最后一点性能，优先顺序应是：先做 B 方案（接口级钩子）并配套正确性测试，而不是 A/C。

## 18. OPT=2 + EMA=2 组合

同会话背靠背 Nsight（16 帧，320x180）：

| 配置 | kernel 总计 | adam：次数 / 总时间 | ema：次数 / 总时间 |
|---|---|---|---|
| base | 119.03 ms | 68 / 47.37 ms | 68 / 36.87 ms |
| **OPT=2 + EMA=2** | **74.85 ms** | 34 / 26.85 ms | **17 / 13.47 ms** |

- Adam 启动次数减半（OPT=2）；EMA 进一步减到 1/4（EMA 只在执行优化器步的帧上再隔一次）。
- 该会话 base 采集同样偏慢，单次耗时不可直接比较，以次数为准。

### 画质（320x180，64 帧平均，3 次）

| 配置 | PSNR 三次 | PSNR 中位 |
|---|---|---|
| OPT=2 | - | 34.655 |
| EMA=2 | - | 34.416 |
| **OPT=2 + EMA=2** | 31.637 / 29.837 / 34.573 | **31.637 dB** |

### 结论

- 成本上可以叠加：Adam 1/2、EMA 1/4；
- 但画质下降约 **2.8–3.0 dB**，且三次跨度达 4.7 dB（最差 29.8 dB），稳定性差；
- 与 OPT+TRAIN 组合的结论一致：**多项降频叠加会超线性劣化，不推荐组合使用**；
- 单独使用 OPT=2 仍是质量/成本最佳点，EMA=2 是保留 Adam 时的折中。

## 19. 推荐配置与剩余路线

### 当前推荐（基于实测）

| 场景 | 配置 | 依据 |
|---|---|---|
| 默认研究运行 | `FALCOR_OPT_INTERVAL=2` | PSNR 34.655 dB（320）/ 不劣于基线，Adam+EMA kernel 时间约减半 |
| 需要保留每步 Adam 更新 | `FALCOR_EMA_INTERVAL=2` | PSNR 34.416 dB（320）、35.412 dB（640），EMA 内核减半 |
| 不建议 | OPT+TRAIN / OPT+EMA 叠加 | 分别约 32.4 / 31.6 dB，超线性劣化且不稳定 |

`bench.py` 与 `nirc_min.py` 已把 `FALCOR_OPT_INTERVAL=2` 设为默认（shell 中显式设置仍可覆盖）。

### 剩余路线

1. **Phase 4（进行中）**：Falcor 9 NIRC pass 已建立
   `Source/RenderPasses/NeuralIncidentRadianceCache`，实现 Level-1 缓存 MLP、残差组合、
   真实路径追踪残差输入（`truth`）以及输出层在线训练（双缓冲权重、训练间隔、无原子共享内存归约）。
   RTX 2060 实测（16 预热 + 128 测量）：无训练 320x180 **0.208 ms/帧**、1280x720 **0.412 ms/帧**；
   每 2 帧训练一次：仅输出层 **0.222 / 0.772 ms/帧**，完整两层反向传播 **0.287 / 1.358 ms/帧**
   （加入残差样本预算后复测 **0.258 / 1.288 ms/帧**，属运行噪声）。
   `PathTracer.color -> NIRC.truth` 的真实残差图已在 Arcade 场景上跑通 8 帧。
   已实现可配置的路径追踪残差样本预算（时间累积，rgb 求和 + alpha 计数，可重置）：
   真实残差图下预算 1 与 4 均约 **39.5 ms/帧**（由 PathTracer 本身支配，预算额外开销可忽略）。
   **画质曲线**（320x180，第 63 帧，参考图为 256 帧平均）：预算 1 = **13.08 dB**、
   4 = **15.85 dB**、16 = **17.60 dB**，随预算单调提升。
   注意：第 32/64 帧正好是所有预算的重置点，此时各预算都退化为 1 个样本
   （调试计数确认 prev=16 后会清零），因此之前观察到的“逐像素相同”是测量帧选择问题，
   而不是累积失效。
   隐藏层训练已实现；路径追踪采样预算已实现并验证。
   学习率扫描（320x180，第 63 帧，预算 16，cache-vs-truth PSNR）：
   **1e-4 = 20.01 dB、1e-3 = 20.55 dB、1e-2 = 19.18 dB**，默认 1e-3 最优。
2. **Phase 5（进行中）**：在 `NNPathGuiding` 基础上复现神经路径引导。
3. **Phase 6（未做）**：Neural Control Variates。
4. **工程项（未做）**：融合 adam/ema（评估为低收益，见第 17 节）、更多场景与分辨率验证。

## 20. Phase 5 进展：神经路径引导

### 已完成

- 编译 `NNPathGuiding.dll`；
- 补全 `PathGuiding.vcxproj` 中缺失的 `NNPathGuiding.rt.slang` / `NNPathGuiding.slang` 并部署；
- 修正引导图：`NNPathGuiding` 只接受 `vbuffer`（继承自 PathTracer），仓库自带的 `DummyTracer.py` 使用了不存在的 `posW/normW/...` 输入；
- 定位并修复网络配置读取失败：`NetworkWithInputEncoding` 硬性要求 `encoding` 为 Composite（读取 `encoding_json["nested"]`），因此把 `Identity` 包成 `Composite`；
- 发现**多份配置副本**：运行时优先读取 `Shaders\RenderPasses\NNPathGuiding\network_config.json`，只改 `Bin\x64\RenderPasses\...` 不生效。

### 当前状态：可运行

修复后 pass 能创建并渲染 64 帧（320x180，Arcade），输出：

```
guiding_64.ToneMappingPass.dst.64.png  (102,666 bytes, RGB mean 21.3, max 255)
```

继续修复的问题：

1. **`posW` 输入未声明**：`execute()` 第 162 行直接读取 `renderData["posW"]`，但基类没有该输入，导致空指针访问（0xC0000005）。已在 `NNPathGuiding::reflect()` 中补上 `addInput("posW")`，并连接 `GBufferRT.posW`。
2. **`generateShadowRay` 参数不匹配**：`NNPathGuiding.slang` 按旧版签名调用（9 个参数），当前 `PathTracerHelpers.slang` 需要 14 个。已补上 `dirTriangleHit / OutLe / misWeight / Thp / realValid` 局部变量。
3. 网络配置必须是 `Composite` 编码（`NetworkWithInputEncoding` 读取 `encoding_json["nested"]`）。
4. 配置有多份副本，运行时优先读取 `Shaders\RenderPasses\NNPathGuiding\network_config.json`，需保持同步。
5. NVRTC 需要预先包含 `cuda_fp16.h`（`JITIFY_OPTIONS`，见第 8 节）。

### 量化基准（320x180，Arcade）

参考图：引导关闭时 512 帧平均。计时为 32 预热 + 128 测量。

| 配置 | ms/帧 | FPS | PSNR vs 参考 |
|---|---|---|---|
| 引导关闭 | 1.015 | 985.4 | 36.404 dB（64 帧平均） |
| 引导开启 | 1.090 | 917.8 | 31.450 dB（64 帧）、32.981 dB（256 帧） |

- 引导带来约 **+7.4%** 的每帧开销；
- 当前实现下引导**没有提升收敛**，反而显著降低 PSNR；增加帧数能从 31.45 提升到 32.98 dB，但仍低于关闭引导的 36.40 dB；
- 1024 帧长训练的滑动窗口 PSNR 为：1–64 帧 31.452 dB、193–256 帧 31.031 dB、449–512 帧 31.062 dB、961–1024 帧 30.993 dB，**没有随训练提升，反而略微下降**，说明不是训练不足，而是引导分布本身有偏或采样/权重实现有误；
- 可能原因：vMF 采样/权重尚未完全正确、网络训练不足或引导分布有偏。需要与作者的实验配置对齐后才能判断引导本身的收益。

### 限制

- 单次测量，未做重复；8-bit tone-mapped PNG 上计算 PSNR。
- 尚未测量引导与 NIRC 组合的收益。

### 代码级发现（为何引导无效）

- 反向 vMF 变换是启用的：`common_device.h` 的 `vmf_transfer_output`（对 mu/kappa/A 分别求导）；
- 但**前向 vMF 变换被禁用**：`fully_fused_mlp.cu` 中 `apply_vmf` 位于 `if(false)` 块内，`common_device.h` 的 `case Activation::VMF` 也被注释；
- 因此网络输出的是原始 5 维值，却被直接当作 `(mu, kappa, A)` 使用；`A` 可能为 0 或负数，而 `vMFSample.slang` 的 `sample_GuidingDistribution` 用 `A` 作为混合权重并执行 `while (u.x*totalA >= acc)`，当 `totalA <= 0` 时可能越界读取；
- 1024 帧滑动窗口 PSNR 不升反降（31.45 → 31.03 → 31.06 → 30.99 dB），与“参数无效/有偏”一致，而不是训练不足。

结论：路径引导在当前仓库代码下是**确定的负结果**，需要作者修复前向 vMF 参数化后才能重新评估。

## 21. Neural Control Variates（评估）

尝试编译 `DummyNeuralNetworkCV`（未包含在 `Falcor.sln` 中），结论是**目前无法直接构建**：

| 问题 | 证据 | 影响 |
|---|---|---|
| 缺失 tcnn 源文件 | `cutlass_mlp.cu`、`cutlass_resnet.cu` 在 `tiny-cuda-nn/src` 中不存在 | 工程直接报 MSB3721 |
| 缺少 `CUDA_INC_DIR` 定义 | `jitify_wrapper.h(93): identifier "CUDA_INC_DIR" is undefined` | 需在 vcxproj 中补充 |
| `training_step` API 漂移 | `NNLaplacianCV.cpp(156)`：传入 `GPUMatrix X` 且缺少 `bGraph` 参数；当前签名要求 `NeuralInputData<T>` | 需重写调用 |
| `inference` API 漂移 | `NNLaplacianCV.cpp(182)`：传入 `GPUMatrix* AddData`；当前签名要求 `FusedOutputData` | 需确认原语义 |

已完成：从 vcxproj 移除两个不存在的源文件条目，并推断 `FusedOutputData` 语义。

### FusedOutputData 语义（当前 tcnn）

| 字段 | 类型 | 用途 |
|---|---|---|
| `arr0` | `char*`（内核中视为 `float3*`） | thp（throughput） |
| `arr1` | `char*`（`uint32_t*`） | mapping |
| `arr2` | `float*` | 最终输出（在 `inference` 中被覆盖为 `output.data()`） |

### 为什么 CV 不能只改调用

`NNLaplacianCV.cpp` 传入的 `AddData` 来自 `OutputTransformData`：

```
struct OutputTransformData {
    float3 normal; float3 incidentDir; float3 viewDir;
    float roughness; float pdf;
    float3 diffuseAlbedoInvPi; float3 specAlbedo;
    float specFactor; float only_cv;
};
```

即每元素 19 个 float 的“输出激活附加数据”。当前 `FusedOutputData` 只有 3 个字段，没有承载该缓冲区的入口。因此移植 CV 需要**扩展 fused-output 接口及对应内核**，而不只是调整函数参数。

### 建议

- 暂缓 CV，优先做 Falcor 9 的 NIRC 移植或对齐引导配置；
- 若继续 CV，需要先设计一个向后兼容的附加输出字段，并同步修改 `fully_fused_mlp.cu` 的融合输出路径与 `NNLaplacianCV`。

## 22. 局限与下一步

- [ ] 两者未做等质量对比：需要固定参考图，计算相同时间下的 MSE / 相同 MSE 下的时间。
- [ ] NIRC 的神经网络阶段没有细分事件：可给 `NNLaplacian` 的推理/反向传播加 profiler 标记。
- [ ] 分辨率 / spp / 网络规模扫描尚未进行。
- [ ] Denoiser 必须关闭后再比较方差，避免把降噪收益当成积分方差降低。
- [ ] 可在 CUDA 13.1 下重复同一基准，验证“本机两版本均可用”的性能差异。
## 23. update 内核 lane 数优化尝试（负结果）
把 update 内核从 256 线程 / 4 lane 改为 512 线程 / 8 lane：
| 分辨率 | 4 lane | 8 lane | 变化 |
|---|---|---|---|
| 320x180 | 0.258 ms | 0.278 ms | +7.7% |
| 1280x720 | 1.288 ms | 1.245 ms | -3.4% |
两个分辨率方向相反、幅度均在运行噪声内，没有一致收益；已回退到 4 lane 版本。
vMF 采样/PDF 验证（tools/bench/vmf_normalization_test.py）：kappa=0.5/5/50 的 KS=0.00088/0.00185/0.00107，数值积分 pdf=1.000000。结论：vMF 采样与 PDF 正确，引导问题不在该数学实现。
vMF forward transform attempt: enabling apply_vmf in fully_fused_mlp.cu left the 64-frame guiding PSNR unchanged at 31.450 dB. The fused-output kernel (kernel_mlp_fused with FUSED_OUTPUT=true) writes thp/output directly, so the transform must be moved inside its last-layer shading path - a substantial tcnn change with low expected payoff.
Inspection of threadblock_last_layer_forward: the fused path has an SH-specific transform block but no VMF equivalent; raw VMF output is stored to shared memory and later consumed for thp/output without transformation. Adding the VMF transform requires redesigning that fused output path (author-level tcnn work).
CV pipeline progress: DummyNeuralNetworkCV.dll (21.7 MB) and MGPTInterimCV.dll (225 KB) now build; the CV graph runs up to network creation. Remaining blocker: FullyFusedMLP reports 'Input has incorrect width: 24!=64' with the Grid encoding (encoding width must match the fused MLP).
CV network config follow-up: matching the Grid encoding width to 64 moves past the width check but the FullyFusedMLP then fails with 'Matrices A and B can not be multiplied together' - the 27-output SH configuration does not match this tcnn version's weight layout. The CV model config needs to be re-authored for the current tcnn.
CV config attempt: setting dims.output_transform to 19 did not change the 'Matrices A and B can not be multiplied together' error. The dimension contract between the CV shaders and tiny-cuda-nn must be derived from the code instead of guessed.
CV first output: after simplifying the model to 3 outputs with no SH activation, cv_graph.py runs end-to-end (exit 0) and produces cv_test.ToneMapper.dst.8.png (320x180, mean 9.14, std 24.31, max 245). The CV pipeline now renders; training quality and benchmarking are still pending.
CV black-output debug: at frame 63 the CV colorOutput is still black (mean 0) and remains black with learning_rate=0, so it is not training divergence - the CV output path zeroes out over frames (likely MGPT/CV buffer lifecycle or ping-pong). Deeper investigation of the CV buffer scheduling is required.
CV probes: combine writing estimated-only gives mean 7.856 (non-black); combine writing -predicted gives mean 0; the original combined output is black. The predicted buffer is inconsistent across runs, so the CV output is unreliable - likely a race between prediction merge and combine, or the network output is not populated correctly.
CV constant-write probe: with a fixed 0.5 written to gPredictedRadianceMerged the CV output mean is 214.5 vs raw 7.856, proving the prediction merge runs before combine. The black output is caused by the accumulated network prediction cancelling the estimated radiance (large negative correction from an untrained/mis-scaled network), not by a missing merge. Shader restored.
CV log-space probe: combine = estimated * exp(clamp(predicted, -4, 4)) gives mean 0.124 and 20.14 dB vs raw, still unusable; the accumulated prediction is strongly negative. The intended CV output parameterization remains unknown without the original paper or author config. Combine shader restored.
CV stabilized relative-correction probe (est * (1 + clamp(corr/(|est|+eps), -0.9, 0.9))): output is usable but PSNR against the 1024-frame reference is 10.803 dB vs 11.242 dB for the raw input - no improvement. Combine shader restored. The CV correction does not yet reduce error.
