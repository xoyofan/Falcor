import numpy as np
from PIL import Image

D = r"F:\project\Falcor\nirc9_truth_captures"
for tag in ("opt1", "opt2", "ema2"):
    c = np.asarray(Image.open(rf"{D}\truth_b16_1024_{tag}.NIRC.cacheVis.63.png").convert("RGB"), dtype=np.float32)
    t = np.asarray(Image.open(rf"{D}\truth_b16_1024_{tag}.NIRC.truthVis.63.png").convert("RGB"), dtype=np.float32)
    mse = float(np.mean((c - t) ** 2))
    print(tag, "cache-vs-truth PSNR", round(float(10 * np.log10(255 ** 2 / mse)), 3), "dB")
