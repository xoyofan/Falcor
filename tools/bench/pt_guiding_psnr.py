import glob

import numpy as np
from PIL import Image

D = r"F:\project\Falcor\nirc9_truth_captures"


def avg(pattern):
    files = sorted(glob.glob(pattern))
    return np.mean([np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) for f in files], axis=0), len(files)


ref, nref = avg(D + r"\truth_b1_ptg_ref.ToneMapper.dst.*.png")
print("reference frames:", nref)
for name, tag in (("unguided", "ptg_off"), ("guided", "ptg_on")):
    im, n = avg(rf"{D}\truth_b1_{tag}.ToneMapper.dst.*.png")
    mse = float(np.mean((im - ref) ** 2))
    print(f"{name:>8} {n:3d} frames: PSNR {10 * np.log10(255 ** 2 / mse):7.3f} dB  MSE {mse:7.2f}")
