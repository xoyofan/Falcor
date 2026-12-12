# Falcor 渲染流程提升规划

> 分支：`plan/render-pipeline-improvements`
> 基线：Falcor 9.0（`759aad03`，master）
> 日期：2026-12-12

## 1. 背景与现状

本仓库已完成 Windows Release 编译（VS2022 / CUDA 13.1 / D3D12 / Vulkan / NRD / DLSS / RTXDI / USD），并有一套可用的原型出图流程：

- `render.bat`：拖放模型或双击运行，调用 `Mogwai.exe --headless`，完成后打开最新 PNG。
- `render_scene.py`：加载 `scripts/PathTracer.py`，`1280x720`、`64 spp` 累积渲染，捕获 `ToneMapper.dst` 输出。
- 依赖通过 Packman 缓存（`D:\packman-repo`）复用，无需重复下载。

当前局限：

1. 参数写死在 bat 中，无法按任务切换分辨率、采样数、渲染器。
2. 相机、灯光、环境贴图不可控；裸模型只能依赖 Falcor 默认自动取景。
3. 只有 PNG，无 EXR / 多通道输出；无降噪预设。
4. 单模型单视角，缺少批量任务、断点续跑、结果元数据。
5. 原型文件散落在仓库根目录，未纳入版本管理；`renders/` 也未忽略。
6. 缺少渲染冒烟测试，改动脚本后只能人工验证。

## 2. 目标与非目标

### 目标

1. **可配置**：命令行或 JSON 配置驱动，不再改 bat。
2. **质量分层**：`preview` / `standard` / `final` 三档预设，支持 NRD 降噪与 EXR。
3. **构图可控**：支持指定相机、FOV、自动取景开关、HDRI/环境光。
4. **批处理与可复现**：多模型、多视角、固定随机种子、输出元数据与失败重试。
5. **工程化**：脚本归位、渲染冒烟测试、文档、分支/PR 流程。

### 非目标（本阶段）

- 不修改上游 render pass 的 C++ 实现（先用 Python/脚本层解决）。
- 不把模型、HDRI、渲染结果提交进仓库。
- 不开发新的 GUI 功能；仍以 headless 出图为主。

## 3. 方案设计

### 3.1 入口与参数

将 bat 变薄，参数解析交给 Python 启动器（复用 Packman Python），避免 bat 的参数解析和编码问题：

```text
render.bat <model-or-scene> [options]
  --width N            默认 1280
  --height N           默认 720
  --spp N              默认 64
  --preset preview|standard|final
  --renderer pathtracer|nrd|forward
  --camera "px,py,pz;tx,ty,tz;fovY"
  --env <hdri-path>
  --out <dir>
  --exr                输出 EXR（默认 PNG）
  --no-open            不自动打开图片
  --jobs <manifest>    批处理模式
```

- `render.bat` 只负责定位 `Mogwai.exe`、转发参数、错误提示。
- 新增 `render.py`：解析参数/配置、生成运行时配置、启动 Mogwai、校验产物、打开图片。
- `render_scene.py` 改为读取一份 JSON 运行时配置，减少环境变量数量。

### 3.2 渲染脚本职责

- 按配置加载渲染图（`PathTracer.py` / `PathTracerNRD.py` / 自定义图）。
- 通过 `getPass` / `updatePass` 调整 pass 参数：
  - `PathTracer.samplesPerPixel`
  - `AccumulatePass.enabled` / `precisionMode`
  - `ToneMapper` 曝光与色调映射
- 加载场景；仅在显式指定时覆盖相机。
- 按配置累积 N 帧后 `m.frameCapture.capture()`。
- 输出后写入 JSON 元数据：渲染器、spp、分辨率、相机、git commit、耗时。

### 3.3 质量预设

| 预设 | 渲染器 | 采样 | 分辨率 | 输出 | 用途 |
|---|---|---|---|---|---|
| preview | PathTracer | 16–32 spp | 1280×720 | PNG | 快速看构图/材质 |
| standard | PathTracerNRD | 64 spp + 降噪 | 1920×1080 | PNG | 日常出图 |
| final | PathTracer 或 NRD | 256–1024 spp | 2560×1440 | EXR + PNG | 最终交付 |

> RTX 2060 SUPER（8 GB）建议 `final` 保持 1440p 以内；更高分辨率拆块或换卡。

### 3.4 相机与构图

- 默认：保持 Falcor 自动取景（`Scene::resetCamera`）。
- 可选项：
  - 命令行/JSON 指定 `position`、`target`、`up`、`fovY`。
  - 使用 `.pyscene` 内已有相机（优先级最高）。
  - 批量 turntable：围绕目标点按角度生成多视角任务。
- 需要先确认脚本 API 中 `m.scene.camera` 的可用性与可写属性；不足则补 C++ 绑定。

### 3.5 批处理与可复现

- 任务清单（JSON）示例：

```json
{
  "preset": "standard",
  "jobs": [
    { "model": "D:/assets/a.fbx", "views": 8 },
    { "model": "D:/assets/b.usd", "camera": "0,1,3;0,0,0;45" }
  ]
}
```

- 输出结构：

```text
renders/<job>/<preset>/<view>/
  image.png
  meta.json
  mogwai.log
```

- 断点续跑：已存在 `meta.json` 且状态为 success 的任务默认跳过，`--force` 重跑。
- 固定 `seed` 与 `m.clock`，保证同配置输出稳定。

### 3.6 性能与缓存

- 场景缓存：`--use-cache` / `--rebuild-cache`（注意缓存失效条件）。
- Shader 缓存：指定稳定的 `--shadercache` 目录，减少重复编译。
- 渲染耗时基准：记录每个预设的单图耗时，作为回归指标。
- 并行：默认串行（显存优先）；后续可加“同时最多 N 个 Mogwai 进程”。

## 4. 阶段计划

### Phase 0 — 基线（已完成）

- Release 编译通过，原型 `render.bat` + `render_scene.py` 可出图并打开。
- 验收：Arcade 场景 1280×720 / 64 spp 输出正常。

### Phase 1 — 参数化渲染器（0.5–1 天）

- 新增 `tools/render/render.py`，bat 改为薄封装。
- 支持 `--width/--height/--spp/--preset/--renderer/--exr/--no-open/--out`。
- 运行时配置 JSON；输出目录与日志规范化。
- `.gitignore` 增加 `renders/`。

验收：

- 不带参数双击 = 当前默认行为。
- 拖放模型、带空格/中文路径可用。
- `--no-open` 下成功返回 0；参数错误/加载失败返回非 0。

### Phase 2 — 质量预设与降噪（约 1 天）

- 接入 `PathTracerNRD.py`，验证 RTX 2060 上 NRD 可用性。
- 三档预设、ToneMapper 曝光参数、EXR 输出。
- HDRI/环境光配置（通过 pyscene 生成或环境贴图 pass）。
- 产出一张对比表：预设 × 耗时 × 主观质量。

验收：

- `standard` 在 64 spp 下明显优于未降噪版本。
- EXR 可用 Photoshop/Nuke 正常打开。

### Phase 3 — 相机与批处理（1–2 天）

- 相机覆盖、自动取景开关、turntable 多视角。
- 任务清单、断点续跑、元数据、失败继续/快速失败。
- 批量渲染 10 个视角无人值守完成。

验收：

- 单条命令完成多模型多视角，输出结构一致。
- 中断后重跑只补缺失任务。

### Phase 4 — 工程化与回归（约 1 天）

- 冒烟测试：固定小场景 + 低分辨率 + 低 spp，校验 PNG 尺寸/非空/耗时上限。
- 文档：`tools/render/README.md`（用法、预设、排错）。
- 分支/PR 流程：功能分支 → 自测 → PR 到 fork 的 master。
- 视需要再评估 C++ 层改动（自定义 pass、更多相机绑定）。

## 5. 目标目录结构

```text
tools/render/
  render.bat            # 薄封装/拖放入口
  render.py             # 参数解析、任务调度、启动 Mogwai
  render_scene.py       # Mogwai 内部脚本
  presets.json          # 质量预设
  jobs.example.json     # 批处理示例
  README.md
```

> 当前原型在仓库根目录；Phase 1 迁移并保留根目录 bat 作为快捷方式（或直接移动）。

## 6. 风险与对策

| 风险 | 对策 |
|---|---|
| NRD/DLSS 在 2060 上的兼容性 | Phase 2 先做最小验证，失败则回退 PathTracer + 高 spp |
| 8 GB 显存不足 | 预设限制分辨率；提供分块/降分辨率选项 |
| 场景缓存导致结果不一致 | 默认关闭缓存；需要时显式开启并在 meta 中记录 |
| 长时间渲染阻塞 | 超时、日志、可中断；批处理串行 |
| 上游更新导致脚本 API 变化 | 固定 upstream 基线；冒烟测试尽早发现 |
| 路径编码问题（中文/空格） | 全链路使用绝对路径与 JSON；bat 保持 ASCII |

## 7. 待确认

1. 主要用途是资产预览、最终出图，还是批量数据集生产？
2. 是否需要 EXR/多通道（法线、深度、albedo）？
3. 是否需要多视角 turntable 或指定机位列表？
4. 是否接受 Python 层为主，必要时再改 C++？
5. 之前的 ChatGPT 分享链接当前无法访问（返回 `shared_conversation_inaccessible`）；如能粘贴内容，可据此调整优先级与细节。

## 8. 立即可做的下一步

1. 落地 Phase 1：`tools/render/render.py` + 参数化 bat。
2. 用 Arcade 场景做回归基线，记录 preview/standard 耗时。
3. 再决定 Phase 2 的降噪与 EXR 优先级。

## 9. 相关规划

- [Falcor 神经渲染研究规划（NIRC / Path Guiding / CV）](./neural-rendering-research.md)：独立的研究沙箱与技术路线，与本文件的出图管线规划分开推进。
