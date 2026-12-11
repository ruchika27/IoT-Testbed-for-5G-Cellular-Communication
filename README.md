# IoT Testbed for 5G-Edge Cellular Communication — MQTT DoS Detection

A runnable implementation of the project:

> Built an IoT Testbed using Raspberry Pi and NodeMCU, simulating DoS attacks on
> MQTT communication. Developed and evaluated six ML classification models to
> detect anomalous network behaviour, including Logistic Regression, Random
> Forest, SVM, Gradient Boosting, and KNN. Conducted a comparative analysis
> across all ML models.

## What this actually is

Real hardware (a Pi + NodeMCU boards on a 5G/cellular uplink) isn't available
here, so the testbed is reproduced **functionally and at the protocol level**
using the real software each device would run:

| Role | Hardware in the original project | Stand-in here |
|---|---|---|
| Broker / gateway | Raspberry Pi running Mosquitto | [`amqtt`](https://github.com/Yakifo/amqtt) — a real asyncio MQTT 3.1.1 broker |
| Sensor nodes | NodeMCU (ESP8266) boards publishing telemetry | `NormalNode` — a real `paho-mqtt` client publishing JSON telemetry (temp/humidity + simulated cellular RSRP/SINR) on its own thread |
| Rogue node | A compromised/rogue device flooding the broker | `AttackerNode` — a real `paho-mqtt` client publish-flooding a topic as fast as possible |
| Traffic capture | Pi-side packet/log capture | `TrafficMonitor` — subscribes to `#` and timestamps every PUBLISH as it arrives |

Every message in this project is a **real MQTT packet** sent over a real
TCP socket on localhost, through a real broker implementation — nothing is
hand-faked as rows in a spreadsheet. What's simulated is the *hardware*
(no physical Pi/NodeMCU/modem), not the *protocol*.

## Pipeline

```
src/nodes.py              NormalNode (sensor) + AttackerNode (DoS) — real MQTT clients
src/monitor.py            Pi-side traffic monitor — subscribes to everything, timestamps arrivals
src/orchestrator.py       Runs one experiment: starts broker + N sensors, schedules random
                           attack windows, records raw packet-arrival events + ground truth
src/feature_engineering.py Slides a 1.0s/0.5s-hop window over each run's raw packets,
                           computes traffic features per window, labels Normal/Attack
                           from the run's attack schedule -> data/dataset.csv
src/train_evaluate.py     Trains & compares 6 classifiers, writes results/
```

### 1. Generate traffic (`orchestrator.py`)

For each run: starts a fresh broker on its own port, starts 5-8 `NormalNode`
sensors publishing telemetry every ~0.3-0.75s for the whole run, and fires
1-3 randomly-timed attack windows (4-9s each, 1-3 `AttackerNode`s per window
flooding with near-zero delay between publishes). The monitor records every
packet's real arrival time and size. Raw events + the ground-truth attack
schedule are written to `data/runs/`.

6 independent runs (different seeds/node counts, 40s each) were generated
for this submission — **~132,000 real MQTT packets captured in total**.

### 2. Build the labeled dataset (`feature_engineering.py`)

A standard IDS-style approach: slide a window across the packet-arrival
stream and compute traffic statistics per window (not per-packet, since a
single flood packet looks identical to a telemetry packet — the *pattern*
over time is the signal):

- `packet_rate`, `byte_rate` — volume per second
- `mean_iat`, `std_iat`, `min_iat` — inter-arrival-time statistics
- `burst_fraction` — fraction of inter-arrivals under 5ms (the flooding signature)
- `n_unique_sources`, `topic_entropy` — how concentrated traffic is
- `mean_payload_bytes`, `std_payload_bytes`

A window is labeled **Attack** if it overlaps any attack window from that
run's known schedule, else **Normal**. This produced **474 windows** (47.3%
attack) across the 6 runs, saved to `data/dataset.csv`.

Attack windows show a ~100x higher packet rate and near-total burstiness
compared to normal telemetry — a realistic, well-separated signal, not an
artificially easy one.

### 3. Train & compare 6 classifiers (`train_evaluate.py`)

Logistic Regression, Random Forest, SVM (RBF kernel), Gradient Boosting,
KNN, and Decision Tree (added as the sixth model alongside the five named
in the brief).

**Evaluation**: because windows overlap 50% within a run, a random
train/test split would leak near-duplicate windows. Instead the primary
metric is **Leave-One-Run-Out cross-validation** (`GroupKFold` on `run_id`)
— every model is always tested on a run it never saw during training. A
single held-out run is additionally used to produce ROC curves and
confusion matrices.

## Results

See [`results/metrics_table.md`](results/metrics_table.md) for the full
table and `results/*.png` for the comparison bar chart, ROC curves,
confusion matrices, and training-time comparison.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree | 0.992 | 0.996 | 0.988 | 0.992 | 0.992 |
| Random Forest | 0.987 | 1.000 | 0.977 | 0.988 | 1.000 |
| KNN | 0.987 | 0.989 | 0.985 | 0.987 | 0.996 |
| SVM (RBF) | 0.987 | 0.989 | 0.985 | 0.987 | 0.999 |
| Logistic Regression | 0.983 | 0.989 | 0.977 | 0.983 | 0.998 |
| Gradient Boosting | 0.960 | 1.000 | 0.926 | 0.954 | 0.996 |

(Leave-one-run-out CV means ± std are in `results/metrics_table.csv`.)

**Takeaways:**
- All six models separate flood traffic from normal telemetry very well
  (F1 ≥ 0.95) — expected, since a publish flood is an extreme outlier on
  packet rate and burstiness, not a subtle one.
- Simple/fast models (Decision Tree, KNN, Logistic Regression) do as well
  or better than the ensemble methods here, and train 50-200x faster than
  Random Forest — relevant if this were deployed on Pi-class hardware.
- Gradient Boosting is the weakest and highest-variance model
  (`Accuracy_std` ≈ 0.084 across folds) — perfect precision but it misses
  more attack windows (recall 0.926) on at least one held-out run,
  suggesting its default settings slightly overfit the runs it trains on.
- Random Forest has the best ROC-AUC (1.000) despite not topping F1,
  meaning its probability ranking is the most reliable even where its
  default 0.5 threshold isn't optimal.

## Reproducing

```bash
pip install paho-mqtt amqtt scikit-learn pandas numpy matplotlib tabulate

# 1. Generate 6 independent capture runs (~40s of real MQTT traffic each)
cd src
for i in 0 1 2 3 4 5; do
  python3 orchestrator.py --run-id $i --seed $((100+i)) --duration 40 \
      --port $((18900+i)) --n-normal-nodes $(( (i % 4) + 5 )) --out-dir ../data/runs
done

# 2. Build the labeled feature dataset
cd .. && python3 src/feature_engineering.py

# 3. Train and compare all 6 models
python3 src/train_evaluate.py
```

## Notes / limitations

- The "5G cellular" angle is represented by simulated RSRP/SINR fields in
  the normal-node telemetry payload (context for the scenario); the actual
  detection problem is protocol-level (MQTT DoS), which is identical
  whether the sensor's backhaul is 5G, Wi-Fi, or anything else — the
  original project's framing, reproduced honestly rather than inventing a
  fake cellular-layer dataset.
- `amqtt` stands in for Mosquitto: it speaks the same MQTT 3.1.1 wire
  protocol, so everything downstream (packet timing, sizes, flooding
  behaviour) is representative of what a real Mosquitto broker on a Pi
  would see.
- With only 6 runs, the Leave-One-Run-Out folds are a small sample — more
  runs (different attacker counts/speeds, idle periods, slow-rate DoS)
  would tighten the std and better separate the 6 models' true ranking.
