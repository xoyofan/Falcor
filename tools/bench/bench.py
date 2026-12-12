import json
import os
import time

from falcor import *

mode = os.environ.get('BENCH_MODE', 'nirc')
outdir = os.environ.get('BENCH_OUTDIR', r'F:\project\research\IVD_NIRC\output')
scene_path = os.environ.get('BENCH_SCENE', r'F:\project\Falcor\media\Arcade\Arcade.pyscene')
warmup = int(os.environ.get('BENCH_WARMUP', '32'))
frames = int(os.environ.get('BENCH_FRAMES', '128'))
width = int(os.environ.get('BENCH_WIDTH', '640'))
height = int(os.environ.get('BENCH_HEIGHT', '360'))
os.makedirs(outdir, exist_ok=True)


def build_nirc():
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
    AccumulatePass = createPass('AccumulatePass', {'enabled': False})
    g.addPass(AccumulatePass, 'AccumulateFrontBuffer')
    ImageUIPresenter = createPass('ImageUIPresenter')
    g.addPass(ImageUIPresenter, 'ImageUIPresenter')

    g.addEdge('VBufferRT.vbuffer', 'DummyNeuralNetwork.vbuffer')
    g.addEdge('DummyNeuralNetwork.colorOutputFinal', 'AccumulateFrontBuffer.input')
    g.addEdge('AccumulateFrontBuffer.output', 'ToneMappingPass.src')
    g.addEdge('ToneMappingPass.dst', 'ImageUIPresenter.src')
    g.markOutput('ToneMappingPass.dst')
    return g


def build_mpt():
    g = RenderGraph('MPT')
    loadRenderPassLibrary('MinimalPathTracer.dll')
    loadRenderPassLibrary('GBuffer.dll')
    loadRenderPassLibrary('ToneMapper.dll')
    loadRenderPassLibrary('ImageUIPresenter.dll')

    GBufferRT = createPass('GBufferRT', {})
    g.addPass(GBufferRT, 'GBufferRT')
    MPT = createPass('MinimalPathTracer', {})
    g.addPass(MPT, 'MinimalPathTracer')
    ToneMappingPass = createPass('ToneMapper', {'autoExposure': False, 'exposureCompensation': 1.0})
    g.addPass(ToneMappingPass, 'ToneMappingPass')
    ImageUIPresenter = createPass('ImageUIPresenter')
    g.addPass(ImageUIPresenter, 'ImageUIPresenter')

    g.addEdge('GBufferRT.posW', 'MinimalPathTracer.posW')
    g.addEdge('GBufferRT.normW', 'MinimalPathTracer.normalW')
    g.addEdge('GBufferRT.tangentW', 'MinimalPathTracer.tangentW')
    g.addEdge('GBufferRT.faceNormalW', 'MinimalPathTracer.faceNormalW')
    g.addEdge('GBufferRT.viewW', 'MinimalPathTracer.viewW')
    g.addEdge('MinimalPathTracer.color', 'ToneMappingPass.src')
    g.addEdge('ToneMappingPass.dst', 'ImageUIPresenter.src')
    g.markOutput('ToneMappingPass.dst')
    return g


def to_plain(obj):
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return str(obj)


result = {
    'mode': mode,
    'scene': scene_path,
    'resolution': [width, height],
    'warmup_frames': warmup,
    'measured_frames': frames,
}

t0 = time.perf_counter()
graph = build_nirc() if mode == 'nirc' else build_mpt()
try:
    m.addGraph(graph)
except NameError:
    pass
result['graph_setup_s'] = time.perf_counter() - t0

t0 = time.perf_counter()
m.loadScene(scene_path)
result['scene_load_s'] = time.perf_counter() - t0

m.frameCapture.outputDir = outdir
m.frameCapture.baseFilename = 'bench_' + mode
m.clock.pause()

t0 = time.perf_counter()
for i in range(warmup):
    m.clock.frame = i + 1
    m.renderFrame()
result['warmup_s'] = time.perf_counter() - t0

m.profiler.enabled = True
m.profiler.startCapture()
t0 = time.perf_counter()
for i in range(frames):
    m.clock.frame = warmup + i + 1
    m.renderFrame()
measured = time.perf_counter() - t0
capture = m.profiler.endCapture()
m.profiler.enabled = False

result['measured_total_s'] = measured
result['ms_per_frame'] = 1000.0 * measured / frames
result['fps'] = frames / measured
result['profiler'] = to_plain(capture)

if mode == 'nirc':
    p = m.activeGraph.getPass('DummyNeuralNetwork')
    result['training_epoch'] = p.training_epoch
    result['training_error'] = p.training_error

m.frameCapture.capture()

outfile = os.path.join(outdir, 'bench_%s_%dx%d.json' % (mode, width, height))
with open(outfile, 'w') as fh:
    json.dump(result, fh, indent=1)

with open(os.path.join(outdir, 'bench_%s_%dx%d.txt' % (mode, width, height)), 'w') as fh:
    for k in ('mode', 'resolution', 'graph_setup_s', 'scene_load_s', 'warmup_s',
              'measured_total_s', 'ms_per_frame', 'fps', 'training_epoch', 'training_error'):
        if k in result:
            fh.write('%s = %s\n' % (k, result[k]))

exit()
