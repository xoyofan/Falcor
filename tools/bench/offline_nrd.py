import os

from falcor import *

exec(open(r"F:\project\Falcor\scripts\PathTracerNRD.py").read())

m.loadScene(r"F:\project\Falcor\media\Arcade\Arcade.pyscene")
m.resizeFrameBuffer(1920, 1080)
m.ui = False
m.frameCapture.outputDir = r"F:\project\Falcor\renders"
m.frameCapture.baseFilename = os.environ.get("NRD_BASENAME", "offline_nrd32")
m.clock.pause()
spp = int(os.environ.get("NRD_SPP", "32"))
for i in range(spp):
    m.clock.frame = i + 1
    m.renderFrame()
m.frameCapture.capture()
exit()
