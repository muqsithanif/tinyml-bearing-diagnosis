"""Live view of the node's MQTT results next to the true class, with fault injection keys.

Relays the node's broker connection (1883 -> 1884), so the link can be cut from here.
One line per recording (8 windows). Keys: c cut link, r restore link, h hang the node, q quit.
Usually started by scripts/demo.sh.
"""
import csv
import json
import select
import sys
import termios
import time
import tty
from collections import Counter
from pathlib import Path

import paho.mqtt.client as mqtt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "firmware" / "system_test"))
from bearing import config  # noqa: E402
from link_proxy import LinkProxy  # noqa: E402

G, R, Y, B, DIM, OFF = "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[2m", "\033[0m"
MANIFEST = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "system" / "manifest.csv"
name = lambda c: c.replace("_", " ")  # noqa: E731


class Monitor:
    def __init__(self):
        self.rows, self.group = None, []
        self.seen, self.seqs, self.dup, self.boot = set(), set(), 0, None
        self.inbox = []

    def emit(self, text):
        print(f"\r\033[K{text}", end="\r\n")

    def flush(self):
        if not self.group:
            return
        row = self.group[0][0]
        truth = config.CLASSES[int(row["label"])]
        votes = Counter(d["cls"] for _, d in self.group)
        pred, k = votes.most_common(1)[0]
        mark = f"{G}ok   {OFF}" if pred == truth else f"{R}WRONG{OFF}"
        self.emit(f" {row['bearing']:<6}{name(truth):<12}{name(pred):<12}{k}/{len(self.group)}   {mark}")
        self.group = []

    def diagnosis(self, d):
        if self.rows is None:
            self.rows = {int(r["window_id"]): r for r in csv.DictReader(MANIFEST.open())}
        key = (d["boot"], d["seq"])
        if key in self.seen:
            self.dup += 1
            return
        if self.boot not in (None, d["boot"]):
            self.group = []  # drop the recording that the reset interrupted
            self.emit(f"{Y} node restarted: boot {d['boot']}, results continue at seq {d['seq']}{OFF}")
        self.boot = d["boot"]
        self.seen.add(key)
        self.seqs.add(d["seq"])
        row = self.rows[d["win"]]
        if self.group and (row["recording"] != self.group[0][0]["recording"]
                           or int(row["index"]) <= int(self.group[-1][0]["index"])):
            self.flush()
        self.group.append((row, d))
        if len(self.group) == 8:
            self.flush()

    def footer(self, link_up):
        missing = max(self.seqs) - min(self.seqs) + 1 - len(self.seqs) if self.seqs else 0
        link = f"{G}UP{OFF}" if link_up else f"{R}DOWN{OFF}"
        print(f"\r\033[K {B}link {link}{B}  received {len(self.seen)}  missing {missing}  "
              f"duplicates {self.dup}{OFF}", end="", flush=True)


def main():
    proxy = LinkProxy(1883, 1884)
    proxy.start()
    m = Monitor()
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="demo-monitor")
    c.on_connect = lambda c, *a: c.subscribe("bearing/+/diagnosis", qos=1)
    c.on_message = lambda c, u, msg: m.inbox.append(json.loads(msg.payload))
    c.connect("127.0.0.1", 1884)
    c.loop_start()
    old = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin)
    try:
        print(f"{B} bearing true class  node says   windows{OFF}")
        while True:
            while m.inbox:
                m.diagnosis(m.inbox.pop(0))
            m.footer(proxy.up)
            if not select.select([sys.stdin], [], [], 0.1)[0]:
                continue
            key = sys.stdin.read(1)
            if key == "c" and proxy.up:
                proxy.cut()
                m.emit(f"{Y} {time.strftime('%H:%M:%S')} network link cut{OFF}")
            elif key == "r" and not proxy.up:
                proxy.restore()
                m.emit(f"{Y} {time.strftime('%H:%M:%S')} network link restored{OFF}")
            elif key == "h":
                c.publish("bearing/node1/cmd", "hang", qos=1)
                m.emit(f"{Y} {time.strftime('%H:%M:%S')} command sent: hang the processing task{OFF}")
            elif key == "q":
                break
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        print()


if __name__ == "__main__":
    main()
