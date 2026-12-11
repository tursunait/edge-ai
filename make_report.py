"""Turn results/results.json into results/summary.md and results/robustness.png."""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
R = json.load(open(out / "results.json"))
models = ["FP32", "INT8 (HTP v75)", "INT4 weights (HTP v75)"]
pct = lambda v: f"{100 * v:.1f}%"

lines = [f"Test set: {R['meta']['test_images']} images, {R['meta']['test_objects']} labeled objects. "
         f"Confidence threshold {R['meta']['conf']}, image size {R['meta']['img_size']}.\n"]

lines += ["### Clean and corrupted images (mAP50 / recall)\n",
          "| Condition | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
conds = list(dict.fromkeys(r["condition"] for r in R["corruptions"]))
get = {(r["condition"], r["model"]): r for r in R["corruptions"]}
for c in conds:
    lines.append(f"| {c} | " + " | ".join(
        f"{get[(c, m)]['mAP50']:.3f} / {pct(get[(c, m)]['recall'])}" for m in models) + " |")

lines += ["\n### Object removal (inpainted away)\n",
          "| Model | Still 'sees' the erased object | Images with zero detections |", "|---|---|---|"]
for r in R["object_removal"]:
    lines.append(f"| {r['model']} | {pct(r['residual_detection_rate'])} | {pct(r['fully_erased_image_rate'])} |")

lines += ["\n### Adversarial PGD 'vanishing' attack (recall after attack)\n",
          "| Epsilon | Crafted on | " + " | ".join(f"→ {m}" for m in models) + " |",
          "|---|---|" + "---|" * len(models)]
adv = {(r["epsilon"], r["attack_crafted_on"], r["evaluated_on"]): r for r in R["adversarial"]}
for eps in dict.fromkeys(r["epsilon"] for r in R["adversarial"]):
    for src in ("FP32", "INT8 (HTP v75)"):
        cells = []
        for m in models:
            v = pct(adv[(eps, src, m)]["recall"])
            cells.append(f"**{v}**" if m == src else v)
        lines.append(f"| {eps} | {src} | " + " | ".join(cells) + " |")
lines.append("\nBold = white-box (attack crafted on the same model). Others = transfer attacks.")
(out / "summary.md").write_text("\n".join(lines) + "\n")

# chart: recall under each condition, per precision
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
x = range(len(conds))
w = 0.27
for i, m in enumerate(models):
    ax[0].bar([j + (i - 1) * w for j in x], [get[(c, m)]["recall"] for c in conds], w, label=m)
ax[0].set_xticks(list(x)); ax[0].set_xticklabels([c.split(" (")[0] for c in conds], rotation=20, ha="right")
ax[0].set_ylabel("Recall @ IoU 0.5"); ax[0].set_title("Natural corruptions"); ax[0].legend(fontsize=8)
eps_list = list(dict.fromkeys(r["epsilon"] for r in R["adversarial"]))
for m, ls, mk in zip(models, ["-", "--", ":"], ["o", "s", "^"]):
    ax[1].plot(eps_list, [adv[(e, "FP32", m)]["recall"] for e in eps_list], ls=ls, marker=mk, lw=2, ms=8, label=f"FP32-crafted → {m}")
clean = {m: get[("clean", m)]["recall"] for m in models}
ax[1].set_xlabel("PGD epsilon (L∞)"); ax[1].set_ylabel("Recall @ IoU 0.5")
ax[1].set_title("PGD attack crafted on FP32 (FP32 and INT8 overlap)"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(out / "robustness.png", dpi=140)
print((out / "summary.md").read_text())
