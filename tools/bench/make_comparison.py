import os

from PIL import Image, ImageDraw

D = r"F:\project\Falcor\nirc9_scene_captures"
names = ["Cornell", "Bunny", "Material", "Arcade"]
files = [f"scene_{n.lower()}_warm.ToneMapper.dst.65.png" for n in names]
ims = [Image.open(os.path.join(D, f)).convert("RGB") for f in files]
w, h = ims[0].size
c = Image.new("RGB", (w * len(ims), h + 18), (0, 0, 0))
d = ImageDraw.Draw(c)
for i, (n, im) in enumerate(zip(names, ims)):
    c.paste(im, (i * w, 18))
    d.text((i * w + 4, 3), n, fill=(255, 255, 255))
c.save(os.path.join(D, "comparison_320.png"))
print("saved")
