import os

from falcor import *

tag = os.environ.get("BENCH_TAG", "_1024_rough")
frames = int(os.environ.get("BENCH_FRAMES", "63"))
outdir = r"F:\project\Falcor\nirc9_truth_captures"
os.makedirs(outdir, exist_ok=True)


def graph():
    g = RenderGraph("Roughness")
    vb = createPass("VBufferRT", {})
    g.addPass(vb, "VBufferRT")
    pt = createPass("PathTracer", {})
    g.addPass(pt, "PathTracer")
    gb = createPass("GBufferRT", {})
    g.addPass(gb, "GBufferRT")
    nirc = createPass("NeuralIncidentRadianceCache", {"enabled": True, "trainInterval": 2, "residualSamples": int(os.environ.get("NIRC_RESIDUAL_SAMPLES", "16")), "learningRate": float(os.environ.get("NIRC_LEARNING_RATE", "0.001"))})
    g.addPass(nirc, "NIRC")
    tm = createPass("ToneMapper", {"autoExposure": False, "exposureCompensation": 1.0})
    g.addPass(tm, "ToneMapper")
    g.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer")
    g.addEdge("PathTracer.color", "NIRC.truth")
    g.addEdge("GBufferRT.specRough", "NIRC.roughness")
    g.addEdge("GBufferRT.normW", "NIRC.normalW")
    g.addEdge("GBufferRT.viewW", "NIRC.viewW")
    g.addEdge("GBufferRT.posW", "NIRC.posW")
    g.addEdge("VBufferRT.vbuffer", "NIRC.vbuffer")
    g.addEdge("NIRC.color", "ToneMapper.src")
    g.markOutput("ToneMapper.dst")
    g.markOutput("NIRC.cacheVis")
    g.markOutput("NIRC.truthVis")
    g.markOutput("NIRC.visOut")
    return g


m.addGraph(graph())
m.loadScene(r"F:\project\Falcor\media\Arcade\Arcade.pyscene")
m.clock.pause()
m.frameCapture.outputDir = outdir
m.frameCapture.baseFilename = "rough" + tag
for i in range(frames):
    m.clock.frame = i + 1
    m.renderFrame()
m.frameCapture.capture()
exit()
