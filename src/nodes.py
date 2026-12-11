"""
Simulated endpoint nodes for the IoT testbed.

NormalNode   -> stands in for a NodeMCU-class sensor node publishing periodic
                telemetry over MQTT (temperature/humidity + a simulated cellular
                link-quality reading, as context for the "5G-edge IoT" scenario).
AttackerNode -> a rogue/compromised node that floods the broker with PUBLISH
                packets as fast as it can, the classic MQTT application-layer
                DoS pattern (publish flooding).

Both use paho-mqtt (a real MQTT client implementing the real wire protocol)
and run their network loop in a background thread (paho's own loop_start()),
so many nodes can run concurrently against the broker started in
orchestrator.py.
"""
from __future__ import annotations

import json
import random
import threading
import time

import paho.mqtt.client as mqtt


class NormalNode:
    """Simulates one NodeMCU-class sensor node publishing periodic telemetry."""

    def __init__(
        self,
        node_id: str,
        host: str,
        port: int,
        interval_mean: float = 0.5,
        interval_jitter: float = 0.15,
        qos: int = 0,
    ):
        self.node_id = node_id
        self.host = host
        self.port = port
        self.interval_mean = interval_mean
        self.interval_jitter = interval_jitter
        self.qos = qos
        self.topic = f"sensor/{node_id}/telemetry"
        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"nodemcu-{node_id}")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seq = 0
        # a slowly drifting baseline so the simulated readings aren't static noise
        self._temp_base = random.uniform(19.0, 26.0)
        self._rsrp_base = random.uniform(-100.0, -80.0)   # dBm, typical cellular RSRP range
        self._battery = random.uniform(70.0, 100.0)

    def _payload(self) -> bytes:
        self._seq += 1
        self._temp_base += random.gauss(0, 0.05)
        self._battery = max(0.0, self._battery - random.uniform(0.0, 0.01))
        body = {
            "node_id": self.node_id,
            "seq": self._seq,
            "ts": time.time(),
            "temperature_c": round(self._temp_base + random.gauss(0, 0.3), 2),
            "humidity_pct": round(random.uniform(35, 65), 2),
            "rsrp_dbm": round(self._rsrp_base + random.gauss(0, 2.0), 1),
            "sinr_db": round(random.uniform(0, 20), 1),
            "battery_pct": round(self._battery, 2),
        }
        return json.dumps(body).encode("utf-8")

    def _run(self) -> None:
        self._client.connect(self.host, self.port, keepalive=30)
        self._client.loop_start()
        time.sleep(0.05)
        while not self._stop.is_set():
            self._client.publish(self.topic, self._payload(), qos=self.qos)
            sleep_for = max(0.02, random.gauss(self.interval_mean, self.interval_jitter))
            time.sleep(sleep_for)
        self._client.loop_stop()
        self._client.disconnect()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"normal-{self.node_id}")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


class AttackerNode:
    """Simulates a rogue node flooding the broker with PUBLISH packets (DoS)."""

    def __init__(
        self,
        node_id: str,
        host: str,
        port: int,
        min_delay: float = 0.0,
        max_delay: float = 0.002,
        payload_size: int = 128,
        qos: int = 0,
    ):
        self.node_id = node_id
        self.host = host
        self.port = port
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.payload_size = payload_size
        self.qos = qos
        self.topic = f"sensor/intruder-{node_id}/burst"
        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"attacker-{node_id}")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._seq = 0
        self.sent_count = 0

    def _payload(self) -> bytes:
        self._seq += 1
        pad = "X" * self.payload_size
        body = {"node_id": self.node_id, "seq": self._seq, "ts": time.time(), "pad": pad}
        return json.dumps(body).encode("utf-8")

    def _run(self) -> None:
        self._client.connect(self.host, self.port, keepalive=30)
        self._client.loop_start()
        time.sleep(0.05)
        while not self._stop.is_set():
            self._client.publish(self.topic, self._payload(), qos=self.qos)
            self.sent_count += 1
            delay = random.uniform(self.min_delay, self.max_delay)
            if delay > 0:
                time.sleep(delay)
        self._client.loop_stop()
        self._client.disconnect()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"attacker-{self.node_id}")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
