from falcor import *


def render_graph_NIRCTruth():
    g = RenderGraph("NIRCTruth")
    vbuffer = createPass("VBufferRT", {})
    g.addPass(vbuffer, "VBufferRT")
    path_tracer = createPass("PathTracer", {})
    g.addPass(path_tracer, "PathTracer")
    nirc = createPass("NeuralIncidentRadianceCache", {"enabled": True, "trainInterval": 2, "residualSamples": 4})
    g.addPass(nirc, "NIRC")
    tonemap = createPass("ToneMapper", {"autoExposure": False, "exposureCompensation": 1.0})
    g.addPass(tonemap, "ToneMapper")

    g.addEdge("VBufferRT.vbuffer", "PathTracer.vbuffer")
    g.addEdge("PathTracer.color", "NIRC.truth")
    g.addEdge("NIRC.color", "ToneMapper.src")
    g.markOutput("ToneMapper.dst")
    return g


m.addGraph(render_graph_NIRCTruth())
m.loadScene(r"F:\project\Falcor\media\Arcade\Arcade.pyscene")
m.clock.pause()
for i in range(8):
    m.clock.frame = i + 1
    m.renderFrame()
print("truth path rendered 8 frames")
exit()
