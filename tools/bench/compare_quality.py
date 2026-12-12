import glob
import re

import numpy as np
from PIL import Image

OUT = r"F:\project\research\IVD_NIRC\output"


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def average(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise RuntimeError("no files for " + pattern)
    acc = None
    for f in files:
        im = load(f)
        acc = im if acc is None else acc + im
    return acc / len(files), len(files)


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return (10.0 * np.log10(255.0 * 255.0 / mse), mse) if mse > 0 else (float("inf"), 0.0)


ref, nref = average(OUT + r"\cap_nirc_nn0_320x180_512.ToneMappingPass.dst.*.png")
print("reference: %d frames averaged" % nref)

cases = []
pt64, n64 = average(OUT + r"\cap_nirc_nn0_320x180_64.ToneMappingPass.dst.*.png")
cases.append(("plain PT, 64 frames averaged", pt64))
cases.append(("NIRC, 64 frames", load(OUT + r"\cap_nirc_nn1_320x180_64.ToneMappingPass.dst.64.png")))
cases.append(("NIRC, 128 frames", load(OUT + r"\cap_nirc_nn1_320x180_128.ToneMappingPass.dst.128.png")))

lines = []
lines.append("reference = average of %d plain path tracing frames (320x180, Arcade)" % nref)
lines.append("%-32s %10s %10s" % ("case", "PSNR(dB)", "MSE"))
for name, im in cases:
    p, mse = psnr(im, ref)
    lines.append("%-32s %10.3f %10.2f" % (name, p, mse))

text = "\n".join(lines)
print(text)
with open(OUT + r"\quality_summary.txt", "w") as fh:
    fh.write(text + "\n")
