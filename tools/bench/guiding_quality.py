import glob

import numpy as np
from PIL import Image

OUT = r"F:\project\research\IVD_NIRC\output"


def avg(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise RuntimeError("no files: " + pattern)
    return np.mean([np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) for f in files], axis=0), len(files)


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return float(10 * np.log10(255 ** 2 / mse)), mse


ref, nref = avg(OUT + r"\cap_guiding_nn1_320x180_512_refg.ToneMappingPass.dst.*.png")
print("reference: %d guiding-off frames averaged" % nref)
for name, pat in (
    ("guiding off, 64 frames", OUT + r"\cap_guiding_nn1_320x180_64_off64.ToneMappingPass.dst.*.png"),
    ("guiding on, 64 frames", OUT + r"\cap_guiding_nn1_320x180_64_on64.ToneMappingPass.dst.*.png"),
):
    im, n = avg(pat)
    p, mse = psnr(im, ref)
    print("%-24s n=%3d  PSNR %7.3f dB  MSE %7.2f" % (name, n, p, mse))
