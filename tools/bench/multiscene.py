import json
import os
import time

from falcor import *

scene = os.environ.get("BENCH_SCENE", r"F:\project\Falcor\media\Arcade\Arcade.pyscene")
tag = os.environ.get("BENCH_TAG", "scene")
frames = int(os.environ.get("BENCH_FRAMES", "16"))
outdir = r"F:\project\Falcor\nirc9_scene_captures"
os.makedirs(outdir, exist_ok=True)


def graph():
    g = RenderGraph("MultiScene")
    vb = createPass("VBufferRT", {})
    g.addPass(vb, "VBufferRT")
    pt = createPass("PathTracer", {})
    g.addPass(pt, "PathTracer")
    nirc = createPass("NeuralIncidentRadianceCache", {"enabled": True, "trainInterval": 2})
    g.addPass(nirc, "NIRC")
    tm = createPass("ToneMapper", {"autoExposure": False, "exposureCompensation": 1.0})
    g.addPass(tm, "ToneMapper")
    g.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer")
    g.addEdge("PathTracer.color", "NIRC.truth")
    g.addEdge("NIRC.color", "ToneMapper.src")
    g.markOutput("ToneMapper.dst")
    return g


m.addGraph(graph())
m.loadScene(scene)
m.clock.pause()
m.frameCapture.outputDir = outdir
m.frameCapture.baseFilename = "scene_" + tag

# Warmup: the first frame triggers shader compilation/JIT.
m.renderFrame()

t0 = time.perf_counter()
for i in range(frames):
    m.clock.frame = i + 2
    m.renderFrame()
elapsed = time.perf_counter() - t0

m.frameCapture.capture()

result = {"scene": scene, "tag": tag, "frames": frames, "ms_per_frame": 1000.0 * elapsed / frames}
with open(os.path.join(outdir, tag + ".json"), "w") as fh:
    json.dump(result, fh, indent=1)
print(json.dumps(result))
exit()
