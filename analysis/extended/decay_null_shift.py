"""Shift in the straight-line ratio R from adding decoupled weight decay (Appendix B.4).

For each run and horizon in item_7_11_weight_decay.csv, the decay displacement D is nearly orthogonal
to the Adam path (cosine below 0.02), so adding it to every step changes R from R to sqrt(R^2 + (D/s)^2),
where s = (Adam displacement) / R is the root sum of squared step norms. The same calculation for a
null at 4.35, with the drift taken orthogonal to the null's displacement, gives the shift the drift
would cause in the null. Run from the release root.
"""
import csv
import math

NULL_R = 4.35
ROWS = [("qwen3-0.6b", "1584"), ("qwen3-1.7b", "1600"), ("qwen3-4b", "1200")]

with open("paper/data/extended/item_7_11_weight_decay.csv") as f:
    table = {(r["model"], r["optimizer_steps"]): r for r in csv.DictReader(f)}

print("model       steps  R_adam  R_with_wd  shift  predicted  null_shift")
for key in ROWS:
    r = table[key]
    d = float(r["wd_only_displacement"])
    a = float(r["adam_only_displacement_exact"])
    R = float(r["R_adam_only"])
    s = a / R
    k = d / s
    predicted = math.sqrt(R * R + k * k)
    null_shift = math.sqrt(NULL_R ** 2 + k * k) - NULL_R
    print(f"{key[0]:11s} {key[1]:>5s}  {R:6.3f}  {float(r['R_with_wd']):9.3f}  {float(r['R_with_wd']) - R:5.3f}"
          f"  {predicted:9.3f}  {null_shift:10.3f}")
