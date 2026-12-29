"""Caption corrections to pipeline tables (FEEDBACK_2055): naming, units, and a wrong group size. Idempotent;
re-run after every sync from the server. Backs up each file to out/<name>.pipeline_backup.tex once."""
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(HERE, "..", "..", "figures", "0922_tables")
OUT = os.path.join(HERE, "..", "out")
FIXES = {
    "tab_gram_error.tex": [
        ("against the lm\\_head (eNTK) and last-block proxies", "against the LM-head and last-block proxies"),
        ("numbers for the lm\\_head and", "numbers for the LM head and"),
        ("\\emph{Absolute, $J^{\\mathrm{abs}}_{\\mathrm{Gram}} = \\|\\tilde C - C\\|_F$ over off-diagonal entries}",
         "\\emph{Absolute: Frobenius norm $\\|\\tilde C - C\\|_F$ of the off-diagonal error; divided by $\\sqrt{64 \\cdot 63}$ it is the root-mean-square $J_{\\mathrm{Gram}}$}")],
    "tab_noise_scale_trace.tex": [
        ("two adjacent disjoint windows of $L$ steps, $L = 8$--$64$, fitted as $1/\\cos = 1 + B/(512\\,L)$ (\\autoref{sec:app_noise_scale});",
         "two adjacent disjoint windows of $L$ training steps, $L = 8$--$64$, fitted as $1/\\cos = 1 + B/(512\\,L)$ with 512 prompts per training step (32 per optimizer step);")],
    "tab_baselines.tex": [
        ("All estimators have the same expected gradient up to scale.",
         "All estimators have the same expected gradient up to scale, except the min-variance baseline, whose weights include each rollout's own score norm, so it holds only approximately.")],
    "tab_reliability_budget.tex": [
        ("Training used 16 rollouts per prompt.", "The traced runs train with 16 rollouts per prompt; the probed checkpoints were trained with 8.")],
}
for name, reps in FIXES.items():
    p = os.path.join(T, name)
    s = open(p).read()
    bak = os.path.join(OUT, name.replace(".tex", ".pipeline_backup.tex"))
    if not os.path.exists(bak):
        shutil.copy2(p, bak)
    for old, new in reps:
        if new in s:
            continue
        assert s.count(old) == 1, (name, old[:60], s.count(old))
        s = s.replace(old, new)
    open(p, "w").write(s)
    print("patched", name)
