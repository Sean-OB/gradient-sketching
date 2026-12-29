"""Gradient noise scale B_simple of every traced RL run, in the raw and the Adam-preconditioned
gradient (analysis.trajectory.noise_scale).

    python -m figures.s2_noise_scale --data data/mini --out results

B_simple is in prompts: GRPO centers advantages within each prompt's group, so the prompt is the
sampling unit; b_simple_rollouts multiplies by the group size. A value is usable with at least three
window lengths, r2 >= 0.9, a positive slope and online sampling (replayed data is not an iid batch).
The Adam step `upd` is left out: momentum correlates consecutive steps.
"""
from analysis import trajectory as tj
from figures._s2 import load, parse
from gradgeom.plot import table

SPACES = {"g": "raw gradient", "g_v": "Adam-preconditioned gradient"}


def usable(r, info):
    why = [msg for bad, msg in ((len(r["per_L"]) < 3, "fewer than 3 window lengths"),
                                (r["r2"] < 0.9, "r2 < 0.9"), (r["b_simple"] <= 0, "slope <= 0"),
                                (info["sampling"] != "online", "not online"))
           if bad]
    return "ok" if not why else "not usable: " + ", ".join(why)


def main():
    data, out = parse(__doc__)
    rows = []
    for name, t in load(data).items():
        info = t.manifest.info
        if "prompts_per_step" not in info:
            continue
        B, n = info["prompts_per_step"] * info["steps_per_batch"], info["rollouts_per_prompt"]
        for s, space in SPACES.items():
            if s not in t.a:
                continue
            r = tj.noise_scale(t, s)
            if r is None:
                rows.append([name, space, B, n, "", "", "", "", "no window with a positive cosine"])
                continue
            per = " ".join(f"L{L}={v:.0f}" for L, v in r["per_L"].items())
            rows.append([name, space, B, n, round(r["b_simple"]), round(r["b_simple"] * n),
                         r["r2"], r["intercept"], f"{usable(r, info)}; per-L: {per}"])
    table(out / "s2_noise_scale", rows, ["run", "space", "batch_prompts", "group_size",
                                         "b_simple_prompts", "b_simple_rollouts", "r2", "intercept",
                                         "note"])


if __name__ == "__main__":
    main()
