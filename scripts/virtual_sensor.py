"""Virtual vibration sensor: replays Paderborn recordings to the firmware over TCP.

The node connects, says which sampling rate and window length it runs, and receives,
for each recording, a warm-up frame (the start-up transient that the Python pipeline
drops) followed by the same windows that bearing/dataset.py produces. Every window gets
an id; a manifest CSV maps ids to bearing, recording and true class, so results that
come back over MQTT can be scored and compared with the PC model.

    python scripts/virtual_sensor.py --bearings KA04,KI18,K001 --recordings 2
    python scripts/virtual_sensor.py --protocol extended --recordings 4 --realtime
"""
from __future__ import annotations

import argparse
import csv
import select
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bearing import config, dsp  # noqa: E402
from bearing.data import list_recordings, load_vibration  # noqa: E402
from bearing.dataset import TRANSIENT_SECONDS, WINDOWS_PER_RECORDING  # noqa: E402

WARMUP = 0x1


def plan(bearings, recordings_per_bearing, seed=0):
    """Which recordings to replay: spread over the four operating settings."""
    rng = np.random.default_rng(seed)
    out = []
    for b in bearings:
        recs = list_recordings(b)
        by_setting = {}
        for r in recs:
            by_setting.setdefault(r.setting, []).append(r)
        chosen = []
        while len(chosen) < recordings_per_bearing and any(by_setting.values()):
            for s in sorted(by_setting):
                if by_setting[s] and len(chosen) < recordings_per_bearing:
                    chosen.append(by_setting[s].pop(rng.integers(len(by_setting[s]))))
        out += chosen
    return out


def frames(recs, fs):
    """Yield (header fields, samples, manifest row) for every frame to send."""
    n = dsp.window_length(fs)
    skip = int(TRANSIENT_SECONDS * fs)
    wid = 0
    for rec in recs:
        x = dsp.resample(load_vibration(rec), fs)
        shaft = rec.speed_rpm / 60.0
        yield (0xFFFFFFFF, skip, shaft, WARMUP), x[:skip], None
        w = dsp.segment(x, n, skip)[:WINDOWS_PER_RECORDING]
        for k, win in enumerate(w):
            row = {"window_id": wid, "bearing": rec.bearing, "recording": rec.path.stem, "index": k,
                   "setting": rec.setting, "label": config.label_of(rec.bearing)}
            yield (wid, n, shaft, 0), win, row
            wid += 1


def recv_exact(conn, k):
    buf = b""
    while len(buf) < k:
        chunk = conn.recv(k - len(buf))
        if not chunk:
            raise ConnectionError("node closed the connection")
        buf += chunk
    return buf


def wait_ack(conn, srv):
    """Wait for the node's acknowledgement, or for a new connection that replaces this one.

    A node that resets does not close its TCP connection, so the old one can look alive for
    a long time. A pending new connection means the node has restarted.
    """
    readable, _, _ = select.select([conn, srv], [], [])
    if conn not in readable:
        raise ConnectionError("node opened a new connection")
    if recv_exact(conn, 1) != b"A":
        raise ConnectionError("bad ack")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--bearings", help="comma-separated bearing codes")
    g.add_argument("--protocol", choices=list(config.PROTOCOLS), help="replay the test bearings of a protocol")
    ap.add_argument("--recordings", type=int, default=2, help="recordings per bearing")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--manifest", type=Path, default=Path("results/system/manifest.csv"))
    ap.add_argument("--realtime", action="store_true", help="pace windows at the real signal rate")
    ap.add_argument("--loop", action="store_true", help="start again after the last window")
    args = ap.parse_args()

    bearings = args.bearings.split(",") if args.bearings else list(config.PROTOCOLS[args.protocol]["test"])
    recs = plan(bearings, args.recordings)
    srv = socket.create_server(("0.0.0.0", args.port))
    print(f"virtual sensor: {len(recs)} recordings from {len(bearings)} bearings, port {args.port}", flush=True)
    all_frames = None
    pos = 0  # index of the next frame to deliver
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            hello = recv_exact(conn, 12)
            assert hello[:4] == b"HELO", hello
            fs, n = struct.unpack("<II", hello[4:])
            print(f"node {addr[0]} connected: fs={fs} Hz, window={n}", flush=True)
            assert n == dsp.window_length(fs), f"node window {n} != {dsp.window_length(fs)}"
            if all_frames is None:
                all_frames = list(frames(recs, fs))
                rows = [r for _, _, r in all_frames if r]
                args.manifest.parent.mkdir(parents=True, exist_ok=True)
                with args.manifest.open("w", newline="") as f:
                    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                    wr.writeheader()
                    wr.writerows(rows)
                print(f"manifest: {len(rows)} windows -> {args.manifest}", flush=True)
            # After a reconnect (e.g. node reset), restart the current recording from its
            # warm-up frame so the node's filter state is rebuilt; windows of that recording
            # may be processed twice and are told apart by the node's (boot, seq).
            while pos > 0 and not (all_frames[min(pos, len(all_frames) - 1)][0][3] & WARMUP):
                pos -= 1
            while True:
                while pos < len(all_frames):
                    (wid, k, shaft, flags), samples, row = all_frames[pos]
                    t0 = time.monotonic()
                    conn.sendall(struct.pack("<4sIIfI", b"BRG1", wid, k, shaft, flags)
                                 + np.ascontiguousarray(samples, dtype="<f4").tobytes())
                    wait_ack(conn, srv)
                    pos += 1
                    if row and (row["window_id"] + 1) % 50 == 0:
                        print(f"sent {row['window_id'] + 1} windows", flush=True)
                    if args.realtime:
                        time.sleep(max(0.0, k / fs - (time.monotonic() - t0)))
                print(f"done: {len(rows)} windows", flush=True)
                if not args.loop:
                    break
                pos = 0
            conn.close()
            break
        except (ConnectionError, BrokenPipeError, ConnectionResetError, socket.timeout) as e:
            print(f"node disconnected ({e}); waiting for it to reconnect", flush=True)
            conn.close()


if __name__ == "__main__":
    main()
