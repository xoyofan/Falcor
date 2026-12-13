import os

from falcor import *

budget = int(os.environ.get("NIRC_RESIDUAL_SAMPLES", "1"))
learning_rate = float(os.environ.get("NIRC_LEARNING_RATE", "0.001"))
frames = int(os.environ.get("BENCH_FRAMES", "64"))
tag = os.environ.get("BENCH_TAG", "")
capture_all = os.environ.get("BENCH_CAPTURE_ALL", "0") == "1"
outdir = os.environ.get("BENCH_OUTDIR", r"F:\project\Falcor\nirc9_truth_captures")
os.makedirs(outdir, exist_ok=True)


def render_graph():
    g = RenderGraph("NIRCTruth")
    vbuffer = createPass("VBufferRT", {})
    g.addPass(vbuffer, "VBufferRT")
    path_tracer = createPass("PathTracer", {"useNEE": os.environ.get("BENCH_NEE", "1") == "1"})
    g.addPass(path_tracer, "PathTracer")
    nirc = createPass(
        "NeuralIncidentRadianceCache",
        {"enabled": True, "trainInterval": 2, "residualSamples": budget, "learningRate": learning_rate},
    )
    g.addPass(nirc, "NIRC")
    tonemap = createPass("ToneMapper", {"autoExposure": False, "exposureCompensation": 1.0})
    g.addPass(tonemap, "ToneMapper")
    g.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer")
    g.addEdge("PathTracer.color", "NIRC.truth")
    g.addEdge("NIRC.color", "ToneMapper.src")
    g.markOutput("ToneMapper.dst")
    if os.environ.get("BENCH_DEBUG_COUNT", "0") == "1":
        g.markOutput("NIRC.debugCount")
    if os.environ.get("BENCH_DEBUG_CACHE", "0") == "1":
        g.markOutput("NIRC.cacheVis")
        g.markOutput("NIRC.truthVis")
    return g


m.addGraph(render_graph())
m.loadScene(r"F:\project\Falcor\media\Arcade\Arcade.pyscene")
m.clock.pause()
m.frameCapture.outputDir = outdir
m.frameCapture.baseFilename = "truth_b%d%s" % (budget, tag)
if capture_all:
    m.frameCapture.addFrames(m.activeGraph, list(range(1, frames + 1)))

for i in range(frames):
    m.clock.frame = i + 1
    m.renderFrame()

if not capture_all:
    m.frameCapture.capture()
exit()
