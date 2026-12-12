from falcor import *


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
for i in range(4):
    m.clock.frame = i + 1
    m.renderFrame()
print("NIRC9 skeleton rendered 4 frames")
exit()
