"""Compare two submission CSVs mask by mask (sizes from test.csv)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from aigc.rle import rle_to_mask
a, b = (pd.read_csv(f, dtype=str).fillna("").set_index("ID").Predicted for f in sys.argv[1:3])
sizes = pd.read_csv("../../data/student_package_webp/test.csv", dtype={"ID": str}).set_index("ID")
assert set(a.index) == set(b.index) == set(sizes.index), "ID sets differ"
diff, tot, s = 0, 0, []
for i, r in sizes.iterrows():
    p, g = rle_to_mask(a[i], r.height, r.width).astype(bool), rle_to_mask(b[i], r.height, r.width).astype(bool)
    diff += (p ^ g).sum(); tot += p.size
    tp = (p & g).sum(); s.append(0.7 * tp / max((p | g).sum(), 1) + 0.3 * tp / max(g.sum(), 1))
s = np.array(s)
print(f"{len(s)} images; pixels differing {diff / tot:.5%}; agreement score {s.mean():.5f}; min {s.min():.4f}; images < 0.99: {(s < .99).sum()}")
