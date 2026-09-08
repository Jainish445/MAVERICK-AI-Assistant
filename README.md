# MAVERICK

**Multi-model Adversarial Validation Engine with Reasoning and Interactive Critique Kernel**

A decision-support system that runs entirely on one consumer laptop with no
network access. A single language model is a single point of epistemic
failure — it is confidently wrong in ways that are invisible to whoever is
relying on it. MAVERICK answers by routing work across several local models
rather than trusting one, and shows you what the disagreement found.

B.Tech capstone project (BCSE497J Project I), VIT.

---

## Three modes, one engine

The mode is chosen by you and never guessed. All three share the dispatcher
and the model router and nothing else — separate prompts, separate histories,
separate output structures.

| Mode | What it does | Typical latency |
|---|---|---|
| **MAVERICK** | General assistant: 22 tools, file and code operations, memory that survives a restart | seconds |
| **DIOGENES** | Counter-argument engine. States your position, attacks it, defends it, and scores how much scrutiny it survived | minutes — deliberation is the point |
| **SURVIVAL GUIDE** | Crisis guidance grounded in a real offline map: routes, bearings, named features, position without GPS | seconds |

## What is actually novel here

- **RAM-aware model routing.** Free physical memory is probed every 8 seconds
  and models are assigned to reasoning roles against a budget. Below the
  budget, roles execute sequentially — one model resident at a time, so the
  cost is `max(size)` rather than `sum(size)` — which preserves cross-family
  adversarial diversity on a machine that cannot hold two models at once.
- **Cross-family adversarial critique.** The adversary is drawn from a
  different pretraining lineage than the proposer wherever one is installed,
  because a critic sharing the author's weights inherits the author's blind
  spots. When it cannot, it says so, and the robustness score is penalised.
- **Evidence-bounded confidence.** Objections are tagged CRITICAL / MAJOR /
  MINOR and each must be conceded or rebutted before an arbiter rules. The
  score is computed from that ledger, with ceilings that stop a bonus masking
  an unresolved critical fault — the model is never asked to rate itself.
- **A dependency-free geography engine.** ~1,250 lines: a Mapbox Vector Tile
  protobuf decoder, road-graph construction, Dijkstra routing, a gazetteer and
  GPS-free position estimation, with no third-party geometry or graph library,
  built on demand from rendering tiles with no preprocessing step.
- **Deterministic rails.** Distances, bearings, street names and route legs are
  inserted as computed and never paraphrased by a 3B model, which would round,
  drop or invent them.

## Architecture

![Architecture](MAVERICK_architecture.png)

`MAVERICK_architecture_iot.png` shows the same system against the five-layer
IoT reference model. Every transport is loopback or in-process; no component
opens a non-loopback socket.

## Requirements

- Python 3.11, x86-64, 4+ cores. **No GPU** — all inference is CPU-bound.
- 16 GB RAM recommended. It runs below that by loading models sequentially.
- ~8 GB disk: model weights, the offline tile set, and the Python environment.
- [Ollama](https://ollama.com) with `qwen2.5:3b` and `llama3.2:3b` pulled.
  Two different families are what makes the adversarial diversity real.

## Setup

```bash
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen2.5:3b && ollama pull llama3.2:3b
```

The 2.3 GB offline map tile set is **not** in this repository. Build it with
the instructions in [MAP_SETUP.md](MAP_SETUP.md); survival mode's routing and
place lookup need it, the other two modes do not.

Full setup and usage: [INSTRUCTIONS.md](INSTRUCTIONS.md).

## Running

```bash
python app.py
```

`app.py` is the PyQt6 desktop client. `python server.py` serves the same engine
over FastAPI at `127.0.0.1:8000`, and `python main.py` is the terminal client.
All three call one unchanged engine.

## Tests

```bash
python test_geo.py
```

22 checks over the geography engine: tile decoding, graph connectivity,
routing, place resolution and position estimation.

## Measured on the target hardware

Windows 11, 15.4 GB RAM, no GPU, 4.24 GB free at time of measurement.

| | |
|---|---|
| Largest connected component | 88.7% of nodes (12.2% without T-junction stitching) |
| Tile decode throughput | 86 tiles/s |
| Gazetteer | 790 places indexed |

The claimed 40–60% improvement in decision robustness over single-model
baselines is **not** demonstrated by this work. It is stated throughout as a
hypothesis for Project II, and needs a controlled study with a labelled corpus.

## Status

Project I deliverable — the mechanisms are implemented and measured; the
robustness claim is not yet validated. This is a decision-support prototype
and is not a substitute for professional emergency services or medical care.
