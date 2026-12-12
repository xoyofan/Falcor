import json
import os
import time

from falcor import *

budget = int(os.environ.get("NIRC_RESIDUAL_SAMPLES", "1"))
warmup = int(os.environ.get("BENCH_WARMUP", "8"))
frames = int(os.environ.get("BENCH_FRAMES", "64"))


def render_graph():
    g = RenderGraph("NIRCTruth")
    vbuffer = createPass("VBufferRT", {})
    g.addPass(vbuffer, "VBufferRT")
    path_tracer = createPass("PathTracer", {})
    g.addPass(path_tracer, "PathTracer")
    nirc = createPass(
        "NeuralIncidentRadianceCache",
        {"enabled": True, "trainInterval": 2, "residualSamples": budget},
    )
    g.addPass(nirc, "NIRC")
    tonemap = createPass("ToneMapper", {"autoExposure": False, "exposureCompensation": 1.0})
    g.addPass(tonemap, "ToneMapper")
    g.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer")
    g.addEdge("PathTracer.color", "NIRC.truth")
    g.addEdge("NIRC.color", "ToneMapper.src")
    g.markOutput("ToneMapper.dst")
    return g


m.addGraph(render_graph())
m.loadScene(r"F:\project\Falcor\media\Arcade\Arcade.pyscene")
m.clock.pause()
for i in range(warmup):
    m.clock.frame = i + 1
    m.renderFrame()
t0 = time.perf_counter()
for i in range(frames):
    m.clock.frame = warmup + i + 1
    m.renderFrame()
elapsed = time.perf_counter() - t0

result = {
    "residualSamples": budget,
    "warmup": warmup,
    "frames": frames,
    "ms_per_frame": 1000.0 * elapsed / frames,
    "fps": frames / elapsed,
}
with open(rf"F:\project\Falcor\nirc9_truth_bench_budget{budget}.json", "w") as fh:
    json.dump(result, fh, indent=1)
print(json.dumps(result))
exit()
