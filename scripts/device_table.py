"""Tabulate on-device measurements written by scripts/measure_device.sh.

Instruction counts: under QEMU -icount shift=0 every executed instruction advances
virtual time by 1 ns, so a cycle-counter delta c corresponds to c * 2001 / ccount_cal
instructions (ccount_cal is the delta of a calibration loop of exactly 2001 instructions).
Counts include any interrupt handlers that ran on the same core during the interval.
Instructions / 240e6 is a lower bound on time at 240 MHz (no stalls, CPI >= 1).
"""
import json
import pathlib
import re
import sys

R = pathlib.Path(__file__).resolve().parents[1] / "results" / "firmware"
CAL_INSTR = 2001
F_CPU = 240e6


def size_of(run):
    t = (R / f"size_{run}.txt").read_text(encoding="utf-8", errors="replace")
    def row(name):
        m = re.search(rf"│\s*{re.escape(name)}\s*│\s*(\d+)", t)
        return int(m.group(1)) if m else None
    return {"dram_static": row("DRAM"), "iram": row("IRAM"),
            "flash_code": row("Flash Code"), "flash_data": row("Flash Data"),
            "image": int(re.search(r"Total image size: (\d+)", t).group(1))}


def main():
    rows = []
    for log in sorted(R.glob("device_*.log")):
        run = log.stem[len("device_"):]
        st = [json.loads(l.split("status ", 1)[1]) for l in log.read_text().splitlines() if "status {" in l][-1]
        k = CAL_INSTR / st["ccount_cal"]
        dsp, inf = st["ccount_dsp"] * k, st["ccount_inf"] * k
        rows.append({"run": run, **size_of(run), "arena_used": st["arena_used"],
                     "heap_min": st["heap_min"], "instr_dsp": round(dsp), "instr_inf": round(inf),
                     "ms_lower_bound_dsp": dsp / F_CPU * 1e3, "ms_lower_bound_inf": inf / F_CPU * 1e3,
                     "windows": st["windows"]})
    (R / "device_summary.json").write_text(json.dumps(rows, indent=1))
    out = ["| Variant | Image (B) | Static DRAM (B) | Arena used (B) | Min free heap (B) | "
           "DSP + features (instr) | Inference (instr) | Lower-bound time at 240 MHz (ms) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| `{r['run']}` | {r['image']:,} | {r['dram_static']:,} | {r['arena_used']:,} | "
                   f"{r['heap_min']:,} | {r['instr_dsp']:,} | {r['instr_inf']:,} | "
                   f"{r['ms_lower_bound_dsp']:.1f} + {r['ms_lower_bound_inf']:.1f} |")
    (R / "device_summary.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.exit(main())
