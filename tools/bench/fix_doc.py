p = r"F:\project\Falcor\docs\plans\offline-speedups.md"
s = open(p, encoding="utf-8", errors="replace").read()
i = s.find("## 6.")
if i >= 0:
    s = s[:i].rstrip() + "\n"
section = """## 6. 暖机复测（覆盖第 5 节）

320x180、64 帧、预热一帧后：Cornell 0.867 ms；Bunny 2.712 ms；Material 1.681 ms；Arcade 4.462 ms；Arcade 1280x720 21.305 ms。

并排对比图：nirc9_scene_captures/comparison_320.png
"""
open(p, "w", encoding="utf-8").write(s + section)
print("fixed")
