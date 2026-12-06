"""Extract test.ipynb code cells into a script, with the TA paths cell pointed at the public test set."""
import json, sys
nb = json.load(open(sys.argv[1], encoding="utf-8"))
src = []
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    if 'Path("path_to_test_images")' in s:
        s = s.replace('Path("path_to_test_images")', 'Path(sys.argv[1])').replace('Path("model.pth")', 'Path(sys.argv[2])') \
             .replace('Path("submission.csv")', 'Path(sys.argv[3])')
        s = "import sys, time\n_T0 = time.time()\n" + s
    src.append(s)
src.append('print(f"total {time.time() - _T0:.0f}s")')
open(sys.argv[2], "w", encoding="utf-8").write("\n\n".join(src) + "\n")
