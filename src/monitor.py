"""
The monitor represents the Raspberry Pi's vantage point: it subscribes to
every topic on the broker ('#') and timestamps every PUBLISH it sees as it
arrives, the way a gateway-side IDS/traffic collector would. It does not
know which clients are "attackers" -- that ground truth is only known to
the orchestrator's experiment schedule and is joined on afterwards in
feature_engineering.py, the same way labelled IDS datasets are usually built
(capture everything, label later from the known attack schedule).
"""
from __future__ import annotations

import threading
import time

import paho.mqtt.client as mqtt


class TrafficMonitor:
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="pi-monitor")
        self._client.on_message = self._on_message
        self.events: list[dict] = []
        self._lock = threading.Lock()

    def _on_message(self, client, userdata, msg) -> None:
        # arrival timestamp is recorded by the monitor itself (real wall-clock
        # time of delivery through the broker), not taken from the payload.
        record = {
            "arrival_ts": time.time(),
            "topic": msg.topic,
            "payload_bytes": len(msg.payload),
        }
        with self._lock:
            self.events.append(record)

    def start(self) -> None:
        self._client.connect(self.host, self.port, keepalive=30)
        self._client.subscribe("#", qos=0)
        self._client.loop_start()
        time.sleep(0.05)

    def stop(self) -> None:
        self._client.loop_stop()
        self._client.disconnect()

    def snapshot(self) -> list[dict]:
        with self._lock:
            return list(self.events)
