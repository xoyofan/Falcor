import os

from falcor import *

# NVRTC needs the real cuda_fp16.h pre-included for tiny-cuda-nn's half types.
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
    NNPathGuiding = createPass("NNPathGuiding", {"params": PathTracerParams(useVBuffer=0, useNEE=0)})
    g.addPass(NNPathGuiding, "NNPathGuiding")
    g.addEdge("GBufferRT.vbuffer", "NNPathGuiding.vbuffer")
    g.addEdge("GBufferRT.posW", "NNPathGuiding.posW")
    g.addEdge("GBufferRT.normW", "NNPathGuiding.normalW")
    g.addEdge("GBufferRT.tangentW", "NNPathGuiding.tangentW")
    g.addEdge("GBufferRT.faceNormalW", "NNPathGuiding.faceNormalW")
    g.addEdge("GBufferRT.viewW", "NNPathGuiding.viewW")
    g.addEdge("GBufferRT.diffuseOpacity", "NNPathGuiding.mtlDiffOpacity")
    g.addEdge("GBufferRT.specRough", "NNPathGuiding.mtlSpecRough")
    g.addEdge("GBufferRT.emissive", "NNPathGuiding.mtlEmissive")
    g.addEdge("GBufferRT.matlExtra", "NNPathGuiding.mtlParams")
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
m.frameCapture.outputDir = r"F:\project\research\IVD_NIRC\output"
m.frameCapture.baseFilename = "guiding_64"
m.clock.pause()
for i in range(64):
    m.clock.frame = i + 1
    m.renderFrame()
m.frameCapture.capture()
exit()
