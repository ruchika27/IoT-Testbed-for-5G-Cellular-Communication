"""
Runs one end-to-end experiment:
  - starts a real MQTT broker (amqtt) standing in for the Raspberry Pi
  - starts N NormalNode "NodeMCU" publishers for the full run duration
  - starts/stops AttackerNode floods on a randomized schedule (ground truth)
  - the monitor records every message's real arrival time and size
  - at the end, writes raw_events + the attack-window ground truth to disk

Usage:
    python3 src/orchestrator.py --run-id 0 --seed 0 --duration 50 \
        --port 18830 --out-dir data/runs

Run this once per --run-id (with different --seed/--port) to build up
several independent capture runs, which feature_engineering.py then turns
into a single labeled dataset.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time

from amqtt.broker import Broker
from amqtt.contexts import BrokerConfig, ListenerConfig

from monitor import TrafficMonitor
from nodes import AttackerNode, NormalNode


def build_attack_schedule(rng: random.Random, duration: float) -> list[dict]:
    """Pick a handful of non-overlapping attack windows within the run."""
    windows = []
    t = rng.uniform(duration * 0.12, duration * 0.22)
    while t < duration * 0.9:
        length = rng.uniform(4.0, 9.0)
        n_attackers = rng.choice([1, 1, 2, 2, 3])
        end = min(t + length, duration * 0.97)
        windows.append({"start": round(t, 3), "end": round(end, 3), "n_attackers": n_attackers})
        t = end + rng.uniform(4.0, 10.0)
    return windows


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--duration", type=float, default=50.0)
    ap.add_argument("--port", type=int, default=18830)
    ap.add_argument("--n-normal-nodes", type=int, default=8)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--out-dir", type=str, default="data/runs")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    random.seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    schedule = build_attack_schedule(rng, args.duration)

    cfg = BrokerConfig(listeners={"default": ListenerConfig(bind=f"{args.host}:{args.port}")})
    broker = Broker(config=cfg)
    await broker.start()
    print(f"[run {args.run_id}] broker listening on {args.host}:{args.port}")

    monitor = TrafficMonitor(args.host, args.port)
    monitor.start()

    normal_nodes = [
        NormalNode(
            node_id=f"{args.run_id}-{i:02d}",
            host=args.host,
            port=args.port,
            interval_mean=rng.uniform(0.35, 0.75),
            interval_jitter=rng.uniform(0.05, 0.15),
        )
        for i in range(args.n_normal_nodes)
    ]
    for n in normal_nodes:
        n.start()

    t_start = time.time()
    active_attackers: list[AttackerNode] = []
    schedule_idx = 0
    attacker_counter = 0

    print(f"[run {args.run_id}] attack schedule: {schedule}")

    while True:
        elapsed = time.time() - t_start
        if elapsed >= args.duration:
            break

        # start any attack window whose time has come
        if schedule_idx < len(schedule) and elapsed >= schedule[schedule_idx]["start"]:
            win = schedule[schedule_idx]
            for _ in range(win["n_attackers"]):
                attacker_counter += 1
                a = AttackerNode(
                    node_id=f"{args.run_id}-{attacker_counter}",
                    host=args.host,
                    port=args.port,
                    min_delay=0.0,
                    max_delay=rng.uniform(0.0005, 0.003),
                    payload_size=rng.choice([64, 128, 256]),
                )
                a.start()
                active_attackers.append(a)
            win["_objs"] = active_attackers[-win["n_attackers"]:]
            schedule_idx += 1

        # stop attackers whose window has ended
        for win in schedule:
            if "_objs" in win and not win.get("_stopped") and elapsed >= win["end"]:
                for a in win["_objs"]:
                    a.stop()
                win["_stopped"] = True

        await asyncio.sleep(0.05)

    for n in normal_nodes:
        n.stop()
    for win in schedule:
        for a in win.get("_objs", []):
            a.stop()

    await asyncio.sleep(0.3)
    monitor.stop()
    await broker.shutdown()

    events = monitor.snapshot()
    print(f"[run {args.run_id}] captured {len(events)} raw MQTT events")

    # strip the bookkeeping fields before serializing the schedule
    clean_schedule = [{"start": w["start"], "end": w["end"], "n_attackers": w["n_attackers"]} for w in schedule]

    run_record = {
        "run_id": args.run_id,
        "seed": args.seed,
        "duration": args.duration,
        "n_normal_nodes": args.n_normal_nodes,
        "attack_windows": clean_schedule,
        "t_start": t_start,
        "n_events": len(events),
    }

    with open(os.path.join(args.out_dir, f"run_{args.run_id}_events.jsonl"), "w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")

    with open(os.path.join(args.out_dir, f"run_{args.run_id}_meta.json"), "w") as f:
        json.dump(run_record, f, indent=2)

    print(f"[run {args.run_id}] done.")


if __name__ == "__main__":
    asyncio.run(main())
