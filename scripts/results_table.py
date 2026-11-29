"""Print the README results table from results/*.json."""
import json

rows = ["| Dataset | Two real samples | Flow matching, 1 step | Reflow, 1 step | Reflow twice, 1 step | Minibatch OT, 1 step | Flow matching, 128 steps | Extra path length, flow matching → reflow |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
for d in ["eight", "moons", "checker", "spiral", "rings"]:
    r = json.load(open(f"results/{d}.json")); m = r["models"]
    rows.append(f"| {r['label']} | {r['floor']:.3f} | {m['fm']['euler']['1']:.3f} | **{m['rf2']['euler']['1']:.3f}** | {m['rf3']['euler']['1']:.3f} | "
                f"{m['ot']['euler']['1']:.3f} | {m['fm']['euler']['128']:.3f} | {100*m['fm']['excess_length']:.0f}% → {100*m['rf2']['excess_length']:.1f}% |")
print("\n".join(rows))
