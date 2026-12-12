import json
import sys

for mode in ("nirc", "mpt"):
    path = rf"F:\project\research\IVD_NIRC\output\bench_{mode}.json"
    with open(path) as f:
        data = json.load(f)
    print(f"===== {mode} =====")
    print(f"wall: {data['ms_per_frame']:.3f} ms/frame  {data['fps']:.1f} fps  ({data['measured_frames']} frames)")
    if 'training_epoch' in data:
        print(f"training: epoch={data['training_epoch']} error={data['training_error']:.4f}")
    events = data['profiler']['events']
    rows = []
    for name, ev in events.items():
        if not name.endswith('/gpuTime'):
            continue
        stats = ev.get('stats') or {}
        mean = stats.get('mean')
        if mean is None:
            continue
        rows.append((float(mean), name[:-len('/gpuTime')]))
    rows.sort(reverse=True)
    print(f"{'mean ms':>8}  event")
    for mean, name in rows[:18]:
        print(f"{mean:8.3f}  {name}")
    print()
