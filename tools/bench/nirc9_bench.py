import json
import os
import time

from falcor import *

OUT = r"F:\project\Falcor\nirc9_bench_results.json"
WARMUP = int(os.environ.get("BENCH_WARMUP", "16"))
FRAMES = int(os.environ.get("BENCH_FRAMES", "128"))


def render_graph_NIRC9():
    g = RenderGraph("NIRC9")
    nirc = createPass("NeuralIncidentRadianceCache", {"enabled": True, "trainInterval": 2})
    g.addPass(nirc, "NIRC")
    tonemap = createPass("ToneMapper", {"autoExposure": False, "exposureCompensation": 0.0})
    g.addPass(tonemap, "ToneMapper")
    g.addEdge("NIRC.color", "ToneMapper.src")
    g.markOutput("ToneMapper.dst")
    return g


graph = render_graph_NIRC9()
m.addGraph(graph)
m.clock.pause()

for i in range(WARMUP):
    m.clock.frame = i + 1
    m.renderFrame()

profiled = True
try:
    m.profiler.enabled = True
    m.profiler.startCapture()
except Exception:
    profiled = False

t0 = time.perf_counter()
for i in range(FRAMES):
    m.clock.frame = WARMUP + i + 1
    m.renderFrame()
elapsed = time.perf_counter() - t0

capture = {}
if profiled:
    try:
        capture = m.profiler.endCapture()
        m.profiler.enabled = False
    except Exception:
        capture = {}

result = {
    "warmup": WARMUP,
    "frames": FRAMES,
    "measured_s": elapsed,
    "ms_per_frame": 1000.0 * elapsed / FRAMES,
    "fps": FRAMES / elapsed,
}

# Keep only the NIRC pass GPU time (if the profiler is available).
try:
    events = capture.get("events", {})
    for name, ev in events.items():
        if "NeuralIncidentRadianceCache" in name and name.endswith("/gpuTime"):
            result["nirc_gpu_ms"] = ev.get("stats", {}).get("mean")
            break
except Exception:
    pass

with open(OUT, "w") as fh:
    json.dump(result, fh, indent=1)
print(json.dumps(result))
exit()
