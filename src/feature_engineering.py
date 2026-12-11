"""
Turns raw captured MQTT events (data/runs/run_*_events.jsonl + run_*_meta.json)
into a labeled, windowed feature table for the ML models.

Approach (standard for network/IDS-style traffic classification):
  1. Load each run's raw per-packet events (arrival_ts, topic, payload_bytes).
  2. Slide a fixed-size time window (default 1.0s, 0.5s hop) across the run.
  3. For each window compute traffic-level features (packet rate, byte rate,
     inter-arrival-time stats, unique source count, topic entropy, burstiness).
  4. Label a window ATTACK (1) if it overlaps an attack window from that run's
     ground-truth schedule (run_*_meta.json: attack_windows), else NORMAL (0).
  5. Concatenate all runs into data/dataset.csv.

This is a packet-arrival-based detector (it does not require parsing/control
of the NodeMCU/Pi hardware itself -- the same features would be computed from
a Pi-side tcpdump/mosquitto log in a physical deployment), matching the
project brief's goal of detecting anomalous behaviour in MQTT communication.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

WINDOW_SIZE = 1.0   # seconds
HOP_SIZE = 0.5       # seconds (50% overlap)


def _topic_entropy(topics: list[str]) -> float:
    if not topics:
        return 0.0
    vc = pd.Series(topics).value_counts(normalize=True)
    return float(-(vc * np.log2(vc)).sum())


def load_run(meta_path: str) -> tuple[pd.DataFrame, dict]:
    with open(meta_path) as f:
        meta = json.load(f)
    events_path = meta_path.replace("_meta.json", "_events.jsonl")
    rows = []
    with open(events_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    if df.empty:
        return df, meta
    df = df.sort_values("arrival_ts").reset_index(drop=True)
    df["t_rel"] = df["arrival_ts"] - meta["t_start"]
    # a rough per-topic "source" id: everything after sensor/ and before the
    # last path segment, so sensor/99-00/telemetry -> 99-00
    df["source"] = df["topic"].str.split("/").str[1]
    return df, meta


def windows_overlap(ws: float, we: float, as_: float, ae: float) -> bool:
    return ws < ae and we > as_


def featurize_run(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    duration = meta["duration"]
    attack_windows = meta["attack_windows"]

    records = []
    t = 0.0
    while t + WINDOW_SIZE <= duration:
        w_start, w_end = t, t + WINDOW_SIZE
        chunk = df[(df["t_rel"] >= w_start) & (df["t_rel"] < w_end)]

        n_packets = len(chunk)
        packet_rate = n_packets / WINDOW_SIZE
        byte_sum = chunk["payload_bytes"].sum() if n_packets else 0
        byte_rate = byte_sum / WINDOW_SIZE
        mean_payload = chunk["payload_bytes"].mean() if n_packets else 0.0
        std_payload = chunk["payload_bytes"].std(ddof=0) if n_packets > 1 else 0.0

        if n_packets > 1:
            iat = np.diff(np.sort(chunk["t_rel"].values))
            mean_iat = float(np.mean(iat))
            std_iat = float(np.std(iat))
            min_iat = float(np.min(iat))
        else:
            mean_iat = WINDOW_SIZE
            std_iat = 0.0
            min_iat = WINDOW_SIZE

        n_unique_sources = chunk["source"].nunique() if n_packets else 0
        topic_ent = _topic_entropy(chunk["topic"].tolist())
        # "burstiness": fraction of packets whose inter-arrival time is under
        # 5ms -- a hallmark of flooding vs. periodic sensor telemetry
        if n_packets > 1:
            burst_frac = float(np.mean(iat < 0.005))
        else:
            burst_frac = 0.0

        label = 1 if any(windows_overlap(w_start, w_end, aw["start"], aw["end"]) for aw in attack_windows) else 0

        records.append(
            {
                "run_id": meta["run_id"],
                "window_start": w_start,
                "n_packets": n_packets,
                "packet_rate": packet_rate,
                "byte_rate": byte_rate,
                "mean_payload_bytes": mean_payload,
                "std_payload_bytes": std_payload,
                "mean_iat": mean_iat,
                "std_iat": std_iat,
                "min_iat": min_iat,
                "n_unique_sources": n_unique_sources,
                "topic_entropy": topic_ent,
                "burst_fraction": burst_frac,
                "label": label,
            }
        )
        t += HOP_SIZE

    return pd.DataFrame.from_records(records)


def main(runs_dir: str = "data/runs", out_path: str = "data/dataset.csv") -> None:
    meta_paths = sorted(glob.glob(os.path.join(runs_dir, "run_*_meta.json")))
    if not meta_paths:
        raise SystemExit(f"No run metadata found under {runs_dir}. Run orchestrator.py first.")

    all_frames = []
    for mp in meta_paths:
        df, meta = load_run(mp)
        feats = featurize_run(df, meta)
        if not feats.empty:
            all_frames.append(feats)
        print(f"{mp}: {len(df)} raw events -> {len(feats)} windows "
              f"({feats['label'].sum() if not feats.empty else 0} attack windows)")

    dataset = pd.concat(all_frames, ignore_index=True)
    dataset.to_csv(out_path, index=False)
    print(f"\nWrote {len(dataset)} total windows to {out_path}")
    print(dataset["label"].value_counts(normalize=True).rename("fraction"))


if __name__ == "__main__":
    main()
