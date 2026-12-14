"""Extract each downloaded archive, keep only the vibration channel, drop the rest.

The full .mat files are ~700 MB per bearing (motor currents, force, torque...);
the float32 vibration cache is ~80 MB. Run after scripts/download_paderborn.sh.

    python scripts/prepare_data.py            # every archive present in raw/
    python scripts/prepare_data.py KA04 KI18  # selected bearings
"""
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bearing import config  # noqa: E402
from bearing.data import list_recordings, load_vibration  # noqa: E402


def prepare(bearing: str) -> None:
    done = config.CACHE_DIR / bearing / ".complete"
    if done.exists():
        print(f"{bearing}: cached")
        return
    archive = config.RAW_DIR / f"{bearing}.rar"
    if not archive.exists():
        print(f"{bearing}: archive missing, skipped")
        return
    if not (config.MAT_DIR / bearing).exists():
        config.MAT_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["unar", "-q", "-f", "-o", str(config.MAT_DIR), str(archive)], check=True)
    recs = list_recordings(bearing)
    bad = []
    for rec in recs:
        try:
            load_vibration(rec)
        except Exception as e:  # a few files in the public archive cannot be parsed
            bad.append(f"{rec.path.name}: {type(e).__name__}: {e}")
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(f"{len(recs) - len(bad)} recordings\n" + "".join(f"unreadable {b}\n" for b in bad))
    shutil.rmtree(config.MAT_DIR / bearing)
    print(f"{bearing}: {len(recs) - len(bad)} recordings cached" + (f", {len(bad)} unreadable: {bad}" if bad else ""))


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(p.stem for p in config.RAW_DIR.glob("*.rar"))
    for b in names:
        prepare(b)
