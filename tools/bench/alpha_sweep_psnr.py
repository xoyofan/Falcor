import glob

import numpy as np
from PIL import Image

D = r"F:\project\Falcor\nirc9_truth_captures"
ref = np.mean(
    [
        np.asarray(Image.open(f).convert("RGB"), dtype=np.float32)
        for f in sorted(glob.glob(D + r"\truth_b1_ptg_ref.ToneMapper.dst.*.png"))
    ],
    axis=0,
)
for tag, a in (("_a05", 0.05), ("_a10", 0.1), ("_a20", 0.2), ("_a50", 0.5)):
    files = sorted(glob.glob(rf"{D}\truth_b1{tag}.ToneMapper.dst.*.png"))
    im = np.mean([np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) for f in files], axis=0)
    mse = float(np.mean((im - ref) ** 2))
    print(f"alpha={a:4.2f}  frames={len(files)}  PSNR {10 * np.log10(255 ** 2 / mse):7.3f} dB")
