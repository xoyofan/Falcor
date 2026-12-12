import glob
import json
import os
import re

print(f"{'mode':<5} {'resolution':<10} {'ms/frame':>9} {'fps':>8} {'train_ms':>9} {'epoch':>6} {'error':>8}")
for path in sorted(glob.glob(r"F:\project\research\IVD_NIRC\output\bench_*_*x*.json")):
    with open(path) as f:
        d = json.load(f)
    name = os.path.basename(path)
    m = re.match(r"bench_(nirc|mpt)_(\d+)x(\d+)\.json", name)
    mode, w, h = m.group(1), int(m.group(2)), int(m.group(3))
    events = d['profiler']['events']
    def mean(ev):
        return (events.get(ev) or {}).get('stats', {}).get('mean', 0.0) or 0.0
    train_ms = mean('/onFrameRender/RenderGraphExe::execute()/DummyNeuralNetwork/MegakernelPathTracer::execute()_RayTrace - Training')
    epoch = d.get('training_epoch', '-')
    err = d.get('training_error', '-')
    err_s = f"{err:.4f}" if isinstance(err, float) else str(err)
    print(f"{mode:<5} {w}x{h:<7} {d['ms_per_frame']:9.3f} {d['fps']:8.1f} {train_ms:9.3f} {str(epoch):>6} {err_s:>8}")
