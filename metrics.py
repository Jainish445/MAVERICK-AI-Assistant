# ─────────────────────────────────────────────
#  metrics.py  –  Session telemetry and the complexity reference
#
#  Two jobs:
#    1. Record what actually happened — every deliberation's mode, models,
#       timing, RAM at the moment it ran, and the debate's own scores. This is
#       the evaluation evidence the project claims, measured rather than
#       asserted.
#    2. Carry the complexity table for the algorithms, so the costs quoted in
#       a review are the ones the code actually has.
# ─────────────────────────────────────────────

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import psutil


@dataclass
class Run:
    """One deliberation, as measured."""
    mode:        str
    query:       str
    seconds:     float
    models:      tuple = ()
    diverse:     bool = False
    ram_free_gb: float = 0.0
    rounds:      int = 0
    objections:  int = 0
    critical:    int = 0
    robustness:  float = 0.0
    confidence:  str = "—"
    probe_gap:   float | None = None   # mean cross-family calibrated disagreement
    probe_flips: int | None = None     # claims the two families judged oppositely
    targeted:    int = 0               # objections that named the claim they attack
    steered:     bool = False
    at:          float = field(default_factory=time.time)


class Telemetry:
    """In-memory only. Nothing here is written to disk: a session's timings
    are evidence for this run on this machine, and stale numbers taken under a
    different RAM situation would be worse than none."""

    def __init__(self, ram_samples=240):
        self._lock = threading.Lock()
        self.runs = []
        # (timestamp, free_gb) — a rolling window for the rate readout.
        self.ram = deque(maxlen=ram_samples)
        self.model_switches = []
        self._last_proposer = None
        self.started = time.time()
        self.sample_ram()

    # ── Sampling ────────────────────────────────────────────────────────────
    def sample_ram(self):
        vm = psutil.virtual_memory()
        free = vm.available / (1024 ** 3)
        with self._lock:
            self.ram.append((time.time(), free))
        return free

    def note_route(self, decision):
        """Record a proposer change, so model switching is demonstrable."""
        if decision is None:
            return
        name = getattr(decision, "proposer", None)
        if name and name != self._last_proposer:
            with self._lock:
                if self._last_proposer is not None:
                    self.model_switches.append(
                        (time.time(), self._last_proposer, name,
                         getattr(decision, "available_gb", 0.0)))
                self._last_proposer = name

    def record(self, delib):
        route = getattr(delib, "route", None)
        m = delib.metrics() if hasattr(delib, "metrics") else {}
        cpl = m.get("coupling") or {}
        run = Run(
            mode=getattr(delib, "mode", "assistant"),
            query=(delib.query or "")[:70],
            seconds=round(getattr(delib, "elapsed", 0.0), 2),
            models=tuple(sorted({s.model for s in getattr(delib, "stages", [])
                                 if s.model and s.model != "—"})),
            diverse=bool(getattr(route, "diverse", False)),
            ram_free_gb=round(self.sample_ram(), 2),
            rounds=m.get("rounds", 0),
            objections=m.get("objections", 0),
            critical=m.get("critical", 0),
            robustness=m.get("robustness", 0.0),
            confidence=m.get("confidence", "—"),
            probe_gap=cpl.get("probe_gap_mean"),
            probe_flips=cpl.get("probe_flips"),
            targeted=cpl.get("targeted", 0),
            steered=bool(cpl.get("steered", False)),
        )
        with self._lock:
            self.runs.append(run)
        self.note_route(route)
        return run

    # ── Derived views ───────────────────────────────────────────────────────
    def ram_rate_gb_per_min(self):
        """Signed drift over the sample window. Negative means RAM is being
        consumed — the condition that makes the router downgrade."""
        with self._lock:
            pts = list(self.ram)
        if len(pts) < 2:
            return 0.0
        (t0, f0), (t1, f1) = pts[0], pts[-1]
        span = (t1 - t0) / 60.0
        return round((f1 - f0) / span, 3) if span > 0.01 else 0.0

    def ram_series(self):
        with self._lock:
            return list(self.ram)

    def by_mode(self):
        """mode -> {runs, median_s, fastest_s, slowest_s}."""
        buckets = {}
        with self._lock:
            runs = list(self.runs)
        for r in runs:
            buckets.setdefault(r.mode, []).append(r.seconds)
        summary = {}
        for mode, secs in buckets.items():
            s = sorted(secs)
            summary[mode] = {
                "runs": len(s),
                "median_s": round(s[len(s) // 2], 1),
                "fastest_s": round(s[0], 1),
                "slowest_s": round(s[-1], 1),
            }
        return summary

    def diogenes_summary(self):
        with self._lock:
            runs = [r for r in self.runs if r.mode == "diogenes"]
        if not runs:
            return None
        div = [r for r in runs if r.diverse]
        same = [r for r in runs if not r.diverse]

        def avg(xs, k):
            return round(sum(getattr(r, k) for r in xs) / len(xs), 1) if xs else None

        return {
            "runs": len(runs),
            "objections_total": sum(r.objections for r in runs),
            "critical_total": sum(r.critical for r in runs),
            "avg_robustness": avg(runs, "robustness"),
            "avg_seconds": avg(runs, "seconds"),
            "cross_family": {"runs": len(div),
                             "avg_robustness": avg(div, "robustness"),
                             "avg_objections": avg(div, "objections")},
            "same_weights": {"runs": len(same),
                             "avg_robustness": avg(same, "robustness"),
                             "avg_objections": avg(same, "objections")},
            "coupling": {
                "probed_runs": len(probed := [r for r in runs if r.probe_gap is not None]),
                "avg_probe_gap": round(sum(r.probe_gap for r in probed) / len(probed), 3)
                                 if probed else None,
                "flips_total": sum(r.probe_flips or 0 for r in probed),
                "steered_runs": sum(1 for r in runs if r.steered),
                "targeted_total": sum(r.targeted for r in runs),
            },
        }


TELEMETRY = Telemetry()


# ══════════════════════════════════════════════════════════════════
#  Complexity reference
# ══════════════════════════════════════════════════════════════════
# Written against the code as it stands, not the textbook version of each
# algorithm. Where a bound is dominated by something unobvious — tile count
# rather than node count, model calls rather than tokens — that is said
# plainly, because it is the term that decides whether a query is usable.

COMPLEXITY = [
    # (component, operation, complexity, dominant term / note)
    ("geo", "Vector-tile decode", "O(B)",
     "B = bytes in the tile. One pass, no backtracking."),
    ("geo", "Area query", "O(T x F)",
     "T tiles x F features. T grows as (radius / 2.4 km)^2 — the term that "
     "makes long routes infeasible, not the node count."),
    ("geo", "Node interning", "O(V) expected",
     "3x3 cell probe per vertex; degrades to O(V x k) only if many nodes "
     "share one cell."),
    ("geo", "T-junction stitching", "O(D x E_local)",
     "D dangling ends, each probing a 3x3 neighbourhood of edges."),
    ("geo", "Connected components", "O(V + E)", "One iterative DFS pass."),
    ("geo", "Endpoint snapping", "O(V)",
     "Single scan keeping the best node per component, so both ends land in "
     "one reachable component."),
    ("geo", "Dijkstra", "O((V + E) log V)", "Binary heap via heapq."),
    ("geo", "Gazetteer build", "O(T_z7 x F)",
     "120 tiles, ~0.9 s, once per session then cached."),
    ("geo", "Place lookup (local)", "O(T x F)",
     "Expanding rings 5 / 15 / 40 km; stops early on an exact match."),
    ("geo", "Corridor towns", "O(G)",
     "G = gazetteer entries (~790). Touches no street-level tiles."),
    ("diogenes", "Full debate", "O(R) model calls",
     "2R + 2 calls for R rounds: propose, challenge+defend per round, "
     "arbitrate. Latency is dominated by calls, not tokens."),
    ("diogenes", "Objection parsing", "O(L)", "L = lines of adversary output."),
    ("diogenes", "Robustness scoring", "O(N)", "N = distinct objections."),
    ("diogenes", "Stance detection", "O(len(text))",
     "Pure regex, no model call, so it is free to run on every message."),
    ("coupling", "Belief probes", "O(C x M) calls",
     "C claims x M model families, one generated token each; batched per "
     "model so sequential loading swaps once per model."),
    ("coupling", "Probe calibration", "O(A x M) calls, once",
     "A = 16 anchor statements per model, cached by model digest."),
    ("coupling", "Token commitment", "O(T)",
     "T = proposer tokens; logprobs come from the forward pass already paid for."),
    ("coupling", "Objection novelty", "O(K x S x d)",
     "K new objections x S seen, d = 384-dim embeddings; one matrix product."),
    ("router", "Model selection", "O(M)",
     "M = installed models. Re-probed on an 8 s timer, not per token."),
    ("survival", "Position survey", "O(T x F)",
     "One area query across 6 layers around the pin."),
    ("memory", "Fact recall", "~O(log N)",
     "ChromaDB vector index over N stored facts."),
]


def complexity_table() -> str:
    rows = ["ALGORITHM COMPLEXITY", ""]
    last = None
    for comp, op, big_o, note in COMPLEXITY:
        if comp != last:
            rows.append(f"[{comp}]")
            last = comp
        rows.append(f"  {op:<24} {big_o:<22} {note}")
    return "\n".join(rows)


def report() -> str:
    """The whole session as text — used by /metrics, the CLI and the web UI."""
    t = TELEMETRY
    lines = [f"SESSION METRICS  ({(time.time() - t.started) / 60:.1f} min)", ""]

    by_mode = t.by_mode()
    if by_mode:
        lines.append("LATENCY BY MODE")
        lines.append(f"  {'mode':<12}{'runs':>6}{'median':>10}{'fastest':>10}{'slowest':>10}")
        for mode, s in sorted(by_mode.items()):
            lines.append(f"  {mode:<12}{s['runs']:>6}{s['median_s']:>9.1f}s"
                         f"{s['fastest_s']:>9.1f}s{s['slowest_s']:>9.1f}s")
        lines.append("")
    else:
        lines.append("No deliberations recorded yet.")
        lines.append("")

    d = t.diogenes_summary()
    if d:
        lines.append("DIOGENES")
        lines.append(f"  debates {d['runs']}   objections {d['objections_total']} "
                     f"({d['critical_total']} critical)   "
                     f"avg robustness {d['avg_robustness']}   "
                     f"avg {d['avg_seconds']}s")
        cf, sw = d["cross_family"], d["same_weights"]
        lines.append("  ADVERSARY COMPARISON")
        lines.append(f"    cross-family   runs {cf['runs']:<3} "
                     f"avg robustness {cf['avg_robustness']}  "
                     f"avg objections {cf['avg_objections']}")
        lines.append(f"    same weights   runs {sw['runs']:<3} "
                     f"avg robustness {sw['avg_robustness']}  "
                     f"avg objections {sw['avg_objections']}")
        if cf["runs"] and sw["runs"]:
            lines.append("    (a same-weights debate also carries a fixed -6 "
                         "robustness penalty)")
        c = d["coupling"]
        lines.append("  BELOW-THE-TEXT COUPLING")
        lines.append(f"    probed debates {c['probed_runs']}   "
                     f"avg cross-family gap {c['avg_probe_gap']}   "
                     f"opposite judgements {c['flips_total']}   "
                     f"steered {c['steered_runs']}   "
                     f"targeted objections {c['targeted_total']}")
        lines.append("")

    free = t.sample_ram()
    rate = t.ram_rate_gb_per_min()
    pts = [f for _, f in t.ram_series()]
    lines.append("MEMORY")
    lines.append(f"  free now {free:.2f} GB   window min {min(pts):.2f} / "
                 f"max {max(pts):.2f} GB   drift {rate:+.2f} GB/min")
    if t.model_switches:
        lines.append(f"  model switches: {len(t.model_switches)}")
        for ts, a, b, gb in t.model_switches[-4:]:
            lines.append(f"    {a} -> {b}  at {gb:.1f} GB free")
    lines.append("")
    lines.append(complexity_table())
    return "\n".join(lines)
