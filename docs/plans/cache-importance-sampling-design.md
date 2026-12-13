# 缓存重要性采样：跨 pass 重构设计

> 前置：vMF 采样器已验证（chi2=70.70，dof=63），提交 dcd0b560。
> 目标：让缓存分布参与路径方向采样，真正降低残差方差。

## 1. 估计器

当前 `output = cache + (truth - cache)`，缓存不参与采样。目标：

```
p(x) = a * p_cache(x) + (1-a) * p_bsdf(x)
I = E_p[ f(x) / p(x) ]
```

残差用 `f(y) - g(y)` 估计；MIS 权重需在 BSDF、光源、缓存三者间重新推导。

## 2. 路线

| 路线 | 做法 | 评价 |
|---|---|---|
| A | 修改 PathTracer，接受外部引导 PDF | 改动生产代码、易回归 |
| B | NIRC 内自建 RT program | 隔离在插件内，但需重写 scheduler/材质系统 |

> 实施时的新发现：PathTracer 的 `rayGen` 只是 `gScheduler.run(pixel)`，路径循环与材质求值都在 `PathTracer.slang` 的 scheduler 中。路线 B 需要重写整套 scheduler 与材质系统；路线 A 可复用，只需在散射处注入引导分布并调整 MIS。**因此改为推荐 A。**

## 3. 阶段

1. **vMF 采样器**（已完成，dcd0b560）。
2. **缓存输出 vMF 参数**：网络头改为 5 维 `mu(3), kappa, A`，显式前向变换 `mu=normalize`、`kappa=max(.,0)^2`、`A=max(.,0)^2`，用 vMF loss 训练。
3. **NIRC RT program**：主光线、缓存/BSDF 混合采样、NEE + MIS、吞吐量、俄罗斯轮盘。
4. **两层组合与训练**：残差组合、样本收集、双缓冲、训练间隔。
5. **基准**：与纯 PathTracer 同时间比较 MSE/PSNR，记录到 offline-speedups.md。

## 4. 文件映射

| 文件 | 改动 |
|---|---|
| NIRCCache.cs.slang | 5 维 vMF 输出、前向变换、vMF loss 梯度 |
| NIRCSample.cs.slang | 已实现，复用为采样函数 |
| NIRCTrace.rt.slang（新增） | 路径追踪 + 缓存采样 + NEE + MIS |
| NeuralIncidentRadianceCache.cpp/.h | RT program、场景/VBuffer 输入、训练缓冲 |
| CMakeLists.txt | 新增 RT 着色器 |

## 5. 风险

- MIS 权重错误会引入偏差（需高 spp 无偏性测试）。
- vMF 参数化训练不稳定（4.4 经验）。
- 自建追踪器性能可能不如生产 PathTracer。
- 8 GB 显存下 720p + 训练缓冲的内存预算。

## 6. 验收

1. 高 spp 下与 PathTracer 参考无偏；
2. 同时间预算 MSE 低于纯 PathTracer；
3. 优于当前无重要性采样的 NIRC；
4. 基准全部记录。

## 7. 下一步

顺序修正：vMF loss 需要每个路径顶点的方向样本，因此必须先实现 RT program 收集样本，再训练 vMF 头。

Phase 3（先）：NIRC RT program 收集方向样本。
Phase 2（后）：`NIRCCache.cs.slang` 输出 5 维 vMF 参数、显式前向变换、vMF loss 训练。
## 8. Progress: vMF sampler validated (chi2=70.70, dof=63, dcd0b560); RayQuery visibility path (59aa0dd2); route A implemented via FALCOR_PT_GUIDING in PathTracer (vMF mixture around the reflection direction, kappa=10, alpha=0.5, MIS-correct pdf). 320x180, 64-frame average vs a 256-frame unguided reference: unguided 32.317 dB, guided 31.527 dB (procedural guide slightly worse by 0.79 dB). The neural cache is not plugged in yet.
Adaptive alpha from material roughness: guided 64-frame PSNR 31.838 dB (fixed alpha 31.527 dB, unguided 32.317 dB).
Cache-derived vMF guide (mu from the cache output, kappa from luminance): visibility fraction 0.2071 vs 0.0143 for the fixed reflection lobe at 1024x768; guiding pdf nonzero on 99.3% of pixels.
Cross-pass guide plumbing implemented: NIRC exports guideParams (mu.xyz, kappa) and PathTracer has an optional guideParams input used in the scatter mixture. A temporal delay pass is still needed to break the NIRC->PathTracer cycle before benchmarking.
Structural finding: route A cannot express the feedback loop. The render graph is a DAG, so even with a delay pass the edges PathTracer -> NIRC -> Delay -> PathTracer form a cycle and are rejected. The cycle-free design is a single pass containing both the path tracer and the cache (as the 4.4 DummyNeuralNetwork subclassed PathTracer). This supersedes routes A and B.
PathTracer.dll exports no PathTracer class symbols (dumpbin /exports showed only plugin registration). A separate NIRC plugin therefore cannot subclass PathTracer. Options: (a) explicitly export the PathTracer class (C++ ABI across DLLs, risky); (b) build the PathTracer sources as a static library linked by both plugins; (c) keep this research in the 4.4 sandbox. A decision is needed before the single-pass refactor.
Build option (b) implemented: PathTracerCore static library (5.6 MB) built from PathTracer.cpp/.h; the PathTracer plugin now only compiles shaders plus plugin registration (PATH_TRACER_PLUGIN) and links PathTracerCore. PathTracer.dll rebuilt (696 KB). Next: refactor NeuralIncidentRadianceCache to subclass PathTracer.
Subclassing across plugins is not supported: FALCOR_PLUGIN_CLASS generates a final plugin identity in PathTracer, so NeuralIncidentRadianceCache cannot be a separately registered pass that subclasses it. The single-pass design must merge the cache into the PathTracer plugin as a helper/member of PathTracer (one registered pass). The attempted subclass was reverted and the tree builds again.
Fixed binding location: guideParams and the NIRC sample buffers were bound in resolveReSTIRPTPass, which returns early unless ReSTIR PT is enabled. Moved to tracePass. Counter readback now verified: 6,190,547 samples over 64 frames (~96.7k per frame).
Same-time PSNR at 320x180, 64 frames vs a 256-frame unguided reference: unguided 32.317 dB; procedural adaptive guide 31.838 dB; neural-cache trained guide 31.745 dB. The full loop now runs end-to-end but does not yet beat the unguided baseline at this training budget.
Final benchmark vs a 1024-frame reference: 256 frames unguided 38.355 dB vs guided+trained 37.659 dB (-0.70); 64 frames 32.317 vs 31.745 (-0.57). The cache guide does not reduce variance yet.
Cache LR tuning: 3e-3 gives 31.577 dB at 64 frames (worse than 1e-3's 31.745 dB, still below the 32.317 dB unguided baseline).
Strict MIS balance weighting: 30.202 dB at 64 frames (worse than the heuristic alpha at 31.745 dB and the unguided 32.317 dB baseline).
Hidden-layer aligned guide: 29.528 dB at 64 frames (worse). All cache-guided variants remain below the 32.317 dB unguided baseline.
vMF head validation: gradient check matches finite differences; on a synthetic target (mu = normalize(x[:3]+0.5), kappa=20) 3000 SGD steps give 3.59 deg mean angular error and kappa 18.78. The head can learn a directional target, so the end-to-end lack of improvement is not a head-capacity or gradient bug.
Guide-vs-sample diagnostic: mean dot = 0 (inconclusive; likely a readback or head-evaluation issue in the diagnostic itself, since the shader-side mixture does produce different images).
With LR decay 0.99 the guide-vs-sample dot stays positive over 255 frames (0.127 / 0.129 / 0.072) instead of going negative (-0.10), but the alignment remains weak (cos <= 0.34).
NEE/MIS benchmark (guided+training, 64 frames vs 256-frame reference): NEE on 31.745 dB, NEE off 13.749 dB. NEE/MIS is essential and working within the guiding mixture; the guided sampler still trails the 32.317 dB unguided baseline.
Using the real scene bounds for position normalization (instead of fixed +/-100): guide-vs-sample mean dot at frame 64 is 0.158. Previous runs: 0.255 (fixed bounds), 0.127-0.342 (with LR decay). The change is within run variance and does not clearly improve alignment.
FALCOR_NIRC_EPOCHS=4: guide-vs-sample dot improves to 0.467 (from 0.158 at EPOCHS=1) but the guided 64-frame PSNR drops to 29.579 dB (vs 31.745 at EPOCHS=1 and 32.317 unguided). Better average alignment did not translate into lower variance.
Balance-heuristic MIS: guide-vs-sample dot 0.506 (best alignment) but 64-frame PSNR 27.900 dB (worst). Across variants, higher guide alignment correlates with lower PSNR, indicating the cache guide is a poor proposal for the integrand; the best guided result (31.745 dB) uses the smallest guide weight.
Alpha sweep (EPOCHS=1, 64 frames vs 256-frame reference): alpha 0.05 = 32.011, 0.10 = 31.955, 0.20 = 31.780, 0.50 = 30.876 dB (unguided 32.317). No alpha beats the unguided baseline.
