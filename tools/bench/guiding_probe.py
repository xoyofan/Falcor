import os

from falcor import *

os.environ.setdefault(
    "JITIFY_OPTIONS",
    r"--pre-include=C:\PROGRA~1\NVIDIA~2\CUDA\v12.6\include\cuda_fp16.h",
)


def render_graph_Guiding():
    g = RenderGraph("Guiding")
    loadRenderPassLibrary("AccumulatePass.dll")
    loadRenderPassLibrary("GBuffer.dll")
    loadRenderPassLibrary("ToneMapper.dll")
    loadRenderPassLibrary("NNPathGuiding.dll")
    loadRenderPassLibrary("ImageUIPresenter.dll")
    AccumulatePass = createPass("AccumulatePass", {"enabled": False})
    g.addPass(AccumulatePass, "AccumulatePass")
    ToneMappingPass = createPass("ToneMapper", {"autoExposure": False, "exposureCompensation": 1.0})
    g.addPass(ToneMappingPass, "ToneMappingPass")
    GBufferRT = createPass("GBufferRT", {"forceCullMode": False, "cull": CullMode.CullBack, "samplePattern": SamplePattern.Stratified, "sampleCount": 16})
    g.addPass(GBufferRT, "GBufferRT")
    NNPathGuiding = createPass('NNPathGuiding', {})
    g.addPass(NNPathGuiding, "NNPathGuiding")
    g.addEdge("GBufferRT.vbuffer", "NNPathGuiding.vbuffer")
    g.addEdge("GBufferRT.posW", "NNPathGuiding.posW")
    g.addEdge("NNPathGuiding.color", "AccumulatePass.input")
    g.addEdge("AccumulatePass.output", "ToneMappingPass.src")
    g.markOutput("ToneMappingPass.dst")
    return g


GuidingGraph = render_graph_Guiding()
try:
    m.addGraph(GuidingGraph)
except NameError:
    None

m.loadScene(r"F:\project\Falcor\media\Arcade\Arcade.pyscene")
for i in range(2):
    m.renderFrame()
exit()
