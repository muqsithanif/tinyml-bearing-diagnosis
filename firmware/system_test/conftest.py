"""Fixtures for the emulator system test: broker, link proxy, virtual sensor, subscriber.

Topology (all on the host; the node reaches the host as 10.0.2.2 through QEMU user networking):

    node --tcp:1883--> LinkProxy --tcp:1884--> mosquitto <--1884-- test subscriber
    node --tcp:5555--> virtual_sensor.py

The proxy stands for the node's network link: cutting it simulates a Wi-Fi/Ethernet
outage for the node only, while the subscriber keeps listening.
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]  # repo root
RESULTS = ROOT / "results" / "system"
PY_ML = os.environ.get("BEARING_PY", str(Path.home() / "venvs" / "tinyml" / "bin" / "python"))
BROKER_PORT, PROXY_PORT, SENSOR_PORT = 1884, 1883, 5555


class LinkProxy(threading.Thread):
    """TCP relay that can be switched off: open connections are reset, new ones refused."""

    def __init__(self, listen, target):
        super().__init__(daemon=True)
        self.listen, self.target = listen, target
        self.up = True
        self.conns = []
        self.lock = threading.Lock()

    def run(self):
        srv = socket.create_server(("0.0.0.0", self.listen))
        while True:
            c, _ = srv.accept()
            if not self.up:
                c.close()
                continue
            try:
                u = socket.create_connection(("127.0.0.1", self.target))
            except OSError:
                c.close()
                continue
            with self.lock:
                self.conns += [c, u]
            for a, b in ((c, u), (u, c)):
                threading.Thread(target=self._pipe, args=(a, b), daemon=True).start()

    @staticmethod
    def _pipe(a, b):
        try:
            while True:
                d = a.recv(65536)
                if not d:
                    break
                b.sendall(d)
        except OSError:
            pass
        for s in (a, b):
            try:
                s.close()
            except OSError:
                pass

    def cut(self):
        self.up = False
        with self.lock:
            for s in self.conns:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                    s.close()
                except OSError:
                    pass
            self.conns = []

    def restore(self):
        self.up = True


class Subscriber:
    def __init__(self):
        import paho.mqtt.client as mqtt
        self.msgs = []
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="system-test")
        self.c.on_message = self._on
        self.c.on_connect = lambda c, u, f, rc, p=None: c.subscribe("bearing/#", qos=1)
        self.c.connect("127.0.0.1", BROKER_PORT)
        self.c.loop_start()

    def _on(self, c, u, m):
        try:
            payload = json.loads(m.payload)
        except ValueError:
            payload = m.payload.decode(errors="replace")
        self.msgs.append((time.monotonic(), m.topic, payload))

    def diagnoses(self):
        return [p for _, t, p in self.msgs if t.endswith("/diagnosis")]

    def statuses(self):
        return [p for _, t, p in self.msgs if t.endswith("/status") and isinstance(p, dict) and "boot" in p]

    def publish(self, topic, payload):
        self.c.publish(topic, payload, qos=1).wait_for_publish(5)


@pytest.fixture(scope="session")
def broker():
    exe = shutil.which("mosquitto")
    p = subprocess.Popen([exe, "-p", str(BROKER_PORT)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.5)
    yield p
    p.terminate()


@pytest.fixture(scope="session")
def link(broker):
    proxy = LinkProxy(PROXY_PORT, BROKER_PORT)
    proxy.start()
    return proxy


@pytest.fixture(scope="session")
def subscriber(broker):
    return Subscriber()


@pytest.fixture(scope="session")
def sensor_plan():
    """Windows replayed in this run: two recordings of each test bearing (extended protocol)."""
    return ["--protocol", "extended", "--recordings", "2"]


@pytest.fixture(scope="session")
def expected(sensor_plan):
    RESULTS.mkdir(parents=True, exist_ok=True)
    subprocess.run([PY_ML, str(ROOT / "scripts" / "expected_predictions.py"), *sensor_plan,
                    "--out", str(RESULTS / "expected.json")], check=True, env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3"})
    return json.loads((RESULTS / "expected.json").read_text())


@pytest.fixture(scope="session")
def sensor(sensor_plan, expected):
    log = open(RESULTS / "virtual_sensor.log", "w")
    p = subprocess.Popen([PY_ML, str(ROOT / "scripts" / "virtual_sensor.py"), *sensor_plan, "--realtime", "--loop",
                          "--port", str(SENSOR_PORT), "--manifest", str(RESULTS / "manifest.csv")],
                         stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3"})
    yield p
    p.terminate()
    log.close()


def pytest_configure(config):
    sys.path.insert(0, str(ROOT))
