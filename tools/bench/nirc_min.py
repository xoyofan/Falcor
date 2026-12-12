import os

from falcor import *

# Recommended sandbox default: optimizer/EMA update every other training step.
os.environ.setdefault("FALCOR_OPT_INTERVAL", "2")

def render_graph_NIRC():
    g = RenderGraph('NIRC')
    loadRenderPassLibrary('AccumulatePass.dll')
    loadRenderPassLibrary('GBuffer.dll')
    loadRenderPassLibrary('ToneMapper.dll')
    loadRenderPassLibrary('DummyNeuralNetwork.dll')
    loadRenderPassLibrary('ImageUIPresenter.dll')

    VBufferRT = createPass('VBufferRT', {'samplePattern': SamplePattern(3), 'sampleCount': 16, 'useAlphaTest': True})
    g.addPass(VBufferRT, 'VBufferRT')

    DummyNeuralNetwork = createPass('DummyNeuralNetwork', {
        'params': PathTracerParams(
            samplesPerPixel=1, lightSamplesPerVertex=1, maxBounces=5, maxNonSpecularBounces=5,
            useVBuffer=1, useAlphaTest=1, adjustShadingNormals=0, forceAlphaOne=1,
            clampSamples=0, clampThreshold=10.0, specularRoughnessThreshold=0.25,
            useBRDFSampling=1, useNEE=1, useMIS=1, misHeuristic=1, misPowerExponent=2.0,
            useRussianRoulette=1, probabilityAbsorption=0.2, useFixedSeed=0,
            useNestedDielectrics=1, useLightsInDielectricVolumes=0, disableCaustics=0,
            rayFootprintMode=0, rayConeMode=2, rayFootprintUseRoughness=0),
        'sampleGenerator': 1,
        'emissiveSampler': EmissiveLightSamplerType(1),
    })
    g.addPass(DummyNeuralNetwork, 'DummyNeuralNetwork')

    ToneMappingPass = createPass('ToneMapper', {'autoExposure': False, 'exposureCompensation': 1.0})
    g.addPass(ToneMappingPass, 'ToneMappingPass')
    ToneMappingDebug = createPass('ToneMapper', {'autoExposure': False, 'exposureCompensation': 0.0})
    g.addPass(ToneMappingDebug, 'ToneMappingDebug')
    ToneMappingDebugGT = createPass('ToneMapper', {'autoExposure': False, 'exposureCompensation': 0.0})
    g.addPass(ToneMappingDebugGT, 'ToneMappingDebugGT')
    AccumulatePass = createPass('AccumulatePass', {'enabled': False})
    g.addPass(AccumulatePass, 'AccumulateFrontBuffer')
    ImageUIPresenter = createPass('ImageUIPresenter')
    g.addPass(ImageUIPresenter, 'ImageUIPresenter')

    g.addEdge('VBufferRT.vbuffer', 'DummyNeuralNetwork.vbuffer')
    g.addEdge('DummyNeuralNetwork.colorOutputFinal', 'AccumulateFrontBuffer.input')
    g.addEdge('AccumulateFrontBuffer.output', 'ToneMappingPass.src')
    g.addEdge('ToneMappingPass.dst', 'ImageUIPresenter.src')
    g.addEdge('DummyNeuralNetwork.colorOutputDebug', 'ToneMappingDebug.src')
    g.addEdge('DummyNeuralNetwork.colorOutputDebugGT', 'ToneMappingDebugGT.src')
    g.markOutput('ToneMappingPass.dst')
    g.markOutput('ToneMappingDebug.dst')
    g.markOutput('ToneMappingDebugGT.dst')
    return g

NIRCGraph = render_graph_NIRC()
try: m.addGraph(NIRCGraph)
except NameError: None

m.loadScene(r'F:\project\Falcor\media\Arcade\Arcade.pyscene')
m.frameCapture.outputDir = r'F:\project\research\IVD_NIRC\output'
m.frameCapture.baseFilename = 'nirc_test'
for i in range(192):
    m.renderFrame()
m.frameCapture.capture()
p = m.activeGraph.getPass('DummyNeuralNetwork')
print('NIRC training_epoch =', p.training_epoch, 'training_error =', p.training_error)
with open(r'F:\project\research\IVD_NIRC\output\training_state.txt', 'w') as fh:
    fh.write('training_epoch=%s\ntraining_error=%s\n' % (p.training_epoch, p.training_error))
exit()
