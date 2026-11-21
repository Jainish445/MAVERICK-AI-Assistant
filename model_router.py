# ─────────────────────────────────────────────
#  model_router.py  –  RAM-aware dynamic model switching
#
#  Objective 2 of the MAVERICK project: pick the strongest locally installed
#  model that real-time free memory can actually hold, and assign distinct
#  models to the debate roles so the adversary is not a copy of the proposer.
# ─────────────────────────────────────────────

import threading
import time
from dataclasses import dataclass, field

import psutil

from config import (
    MODEL_REGISTRY, OLLAMA_MODEL, RAM_RESERVE_GB, RAM_SAFETY_FACTOR,
    RAM_POLL_INTERVAL, DUAL_RESIDENT_MARGIN_GB, SEQUENTIAL_KEEP_ALIVE,
)

TIER_ORDER = ["MINIMAL", "LIGHT", "STANDARD", "HEAVY"]

# Roles the engine asks for. `defender` deliberately reuses the proposer's
# model — the same mind must defend its own plan for the critique to mean
# anything.
ROLES = ("proposer", "adversary", "defender", "arbiter", "chat")


@dataclass(frozen=True)
class ModelSpec:
    name:   str
    ram_gb: float
    tier:   str
    family: str
    ctx:    int

    @property
    def tier_rank(self) -> int:
        return TIER_ORDER.index(self.tier) if self.tier in TIER_ORDER else 0


@dataclass
class RouteDecision:
    """A snapshot of one routing decision, kept for UI display and for the
    transparency trace the arbiter attaches to its verdict."""
    proposer:      str
    adversary:     str
    arbiter:       str
    chat:          str
    tier:          str
    available_gb:  float
    total_gb:      float
    budget_gb:     float
    dual_resident: bool
    diverse:       bool
    installed:     list = field(default_factory=list)
    notes:         list = field(default_factory=list)

    def summary(self) -> str:
        div = "cross-family" if self.diverse else "same-model personas"
        return (f"{self.tier} tier · {self.available_gb:.1f} GB free · "
                f"proposer={self.proposer} · adversary={self.adversary} ({div})")


_REGISTRY = [ModelSpec(n, r, t, f, c) for (n, r, t, f, c) in MODEL_REGISTRY]
_BY_NAME = {m.name: m for m in _REGISTRY}


def _base(name: str) -> str:
    """'llama3.2:3b-instruct-q4_0' -> 'llama3.2:3b' for registry matching."""
    return name.strip()


def _match_spec(installed_name: str):
    """Map an Ollama tag to a registry entry, tolerating suffixed variants."""
    if installed_name in _BY_NAME:
        return _BY_NAME[installed_name]
    for spec in _REGISTRY:
        if installed_name.startswith(spec.name):
            return spec
    # Unknown model: infer a footprint from the parameter count in its tag so
    # it can still take part instead of being ignored.
    return _infer_spec(installed_name)


def _infer_spec(name: str):
    import re
    m = re.search(r"(\d+(?:\.\d+)?)\s*b\b", name.lower())
    params = float(m.group(1)) if m else 7.0
    ram = round(params * 0.75 + 0.9, 1)          # ≈ Q4 weights + KV cache
    if   params >= 12: tier = "HEAVY"
    elif params >= 6:  tier = "STANDARD"
    elif params >= 2:  tier = "LIGHT"
    else:              tier = "MINIMAL"
    family = re.split(r"[:\-.\d]", name.lower())[0] or "unknown"
    ctx = 8192 if params >= 6 else 4096
    return ModelSpec(name, ram, tier, family, ctx)


class ModelRouter:
    """
    Chooses models from what is actually installed, against what RAM is
    actually free, and re-checks on a timer with hysteresis so a transient
    memory spike does not thrash the model in the middle of a debate.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._installed: list[ModelSpec] = []
        self._decision: RouteDecision | None = None
        self._last_probe = 0.0
        self._pinned: str | None = None
        self.refresh_installed()
        self.evaluate(force=True)

    # ── Inventory ────────────────────────────────────────────────────────────

    def refresh_installed(self) -> list:
        """Ask Ollama what is on disk. Falls back to the configured model."""
        names = []
        try:
            import ollama
            names = [m.model for m in ollama.list().models]
        except Exception:
            names = []

        if not names:
            names = [OLLAMA_MODEL]

        specs, seen = [], set()
        for n in names:
            spec = _match_spec(_base(n))
            # Keep the *installed* tag as the callable name, registry data for
            # everything else — 'llama3.2:3b' and its q8 variant are one entry.
            spec = ModelSpec(n, spec.ram_gb, spec.tier, spec.family, spec.ctx)
            if spec.name in seen:
                continue
            seen.add(spec.name)
            specs.append(spec)

        specs.sort(key=lambda s: (s.tier_rank, s.ram_gb), reverse=True)
        with self._lock:
            self._installed = specs
        return specs

    # ── Memory probe ─────────────────────────────────────────────────────────

    @staticmethod
    def memory() -> tuple[float, float]:
        vm = psutil.virtual_memory()
        return vm.available / (1024 ** 3), vm.total / (1024 ** 3)

    def budget(self) -> float:
        avail, _ = self.memory()
        return max(0.0, avail - RAM_RESERVE_GB)

    @staticmethod
    def _fits(spec: ModelSpec, budget: float) -> bool:
        return spec.ram_gb * RAM_SAFETY_FACTOR <= budget

    # ── Selection ────────────────────────────────────────────────────────────

    def evaluate(self, force: bool = False) -> RouteDecision:
        """Re-run the selection if the poll interval has elapsed."""
        now = time.time()
        if not force and self._decision and (now - self._last_probe) < RAM_POLL_INTERVAL:
            return self._decision

        avail, total = self.memory()
        budget = max(0.0, avail - RAM_RESERVE_GB)
        installed = list(self._installed)
        notes = []

        if not installed:
            installed = [_infer_spec(OLLAMA_MODEL)]
            notes.append("Ollama unreachable — assuming the configured model.")

        # Everything the current budget can hold, strongest first.
        fitting = [s for s in installed if self._fits(s, budget)]
        starved = not fitting
        if starved:
            # Memory is too tight for anything in the roster. Rather than
            # refuse to answer, run the smallest model anyway and say so —
            # degraded service beats no service in a crisis.
            smallest = min(installed, key=lambda s: s.ram_gb)
            need = smallest.ram_gb * RAM_SAFETY_FACTOR
            notes.append(
                f"Budget is {budget:.1f} GB ({avail:.1f} GB free less the "
                f"{RAM_RESERVE_GB} GB reserve) — below the {need:.1f} GB "
                f"{smallest.name} needs. Running it anyway; expect swapping.")
            # Crucially, do NOT collapse the roster to that one model. Below
            # the budget every role loads sequentially, so only one model is
            # resident at a time and the cost is max(size), not sum(size) —
            # a second family is therefore free. Collapsing here silently
            # threw away cross-model critique, the one property this project
            # exists to demonstrate, at the exact moment it still cost nothing.
            fitting = [smallest] + [s for s in installed if s.name != smallest.name]

        if self._pinned:
            pin = next((s for s in installed if s.name == self._pinned), None)
            if pin:
                # Pinning means *only* this model, for every role. Merely
                # promoting it to the front still let a different family take
                # the adversary seat, which made it impossible to demonstrate
                # the same-weights baseline the diversity comparison needs.
                fitting = [pin]
                notes.append(f"{pin.name} pinned — every role uses it, and RAM "
                             f"switching is paused. Unpin to restore "
                             f"cross-family critique.")

        proposer = fitting[0]

        # Adversary: prefer a different family, so the critique comes from a
        # genuinely different prior. Falls back to a different model of the
        # same family, then to the proposer itself.
        adversary = next((s for s in fitting
                          if s.family != proposer.family), None)
        if adversary is None:
            adversary = next((s for s in fitting if s.name != proposer.name), None)
        diverse = adversary is not None and adversary.family != proposer.family
        if adversary is None:
            adversary = proposer
            # Say which of the two reasons applies. Reporting "single model
            # installed" when two are present sends the user off to pull a
            # model they already have.
            if len(installed) > 1:
                notes.append(
                    f"{len(installed)} models installed but only "
                    f"{proposer.name} is usable right now — adversary runs as "
                    "a separate persona on the same weights.")
            else:
                notes.append(
                    "Single model installed — adversary runs as a separate "
                    "persona on the same weights. Pull a second family "
                    "(e.g. ollama pull qwen2.5:3b) for true cross-model critique.")

        # Arbiter: prefer a model that is neither proposer nor adversary, for
        # an independent judgement.
        third = next((s for s in fitting
                      if s.name not in (proposer.name, adversary.name)), None)
        arbiter = third or proposer

        dual = (proposer.name != adversary.name and
                (proposer.ram_gb + adversary.ram_gb) * RAM_SAFETY_FACTOR
                <= budget - DUAL_RESIDENT_MARGIN_GB)
        if proposer.name != adversary.name and not dual:
            notes.append(
                "Not enough free RAM to hold both debaters — roles run "
                "sequentially with short keep-alive.")

        decision = RouteDecision(
            proposer=proposer.name,
            adversary=adversary.name,
            arbiter=arbiter.name,
            chat=proposer.name,
            tier=proposer.tier,
            available_gb=avail,
            total_gb=total,
            budget_gb=budget,
            dual_resident=dual,
            diverse=diverse,
            installed=[s.name for s in installed],
            notes=notes,
        )

        with self._lock:
            previous = self._decision
            self._decision = decision
            self._last_probe = now

        decision.changed = bool(          # type: ignore[attr-defined]
            previous and previous.proposer != decision.proposer)
        return decision

    # ── Public accessors ─────────────────────────────────────────────────────

    @property
    def decision(self) -> RouteDecision:
        return self._decision or self.evaluate(force=True)

    def model_for(self, role: str) -> str:
        d = self.evaluate()
        return {
            "proposer":  d.proposer,
            "defender":  d.proposer,     # a plan is defended by its author
            "adversary": d.adversary,
            "arbiter":   d.arbiter,
            "chat":      d.chat,
        }.get(role, d.chat)

    def keep_alive_for(self, role: str):
        """Short keep-alive when two models cannot be resident at once."""
        return self.keep_alive_from(self.evaluate())

    @staticmethod
    def keep_alive_from(d: RouteDecision):
        """Keep-alive implied by one fixed decision, for callers that must not
        re-route partway through a task."""
        if d.dual_resident or d.proposer == d.adversary:
            return None                  # let Ollama use its default
        return SEQUENTIAL_KEEP_ALIVE

    def pin(self, model_name: str | None):
        """Freeze routing on one model (None re-enables RAM-aware switching)."""
        self._pinned = model_name
        self.evaluate(force=True)

    def status(self) -> str:
        d = self.evaluate()
        lines = [
            f"Tier:       {d.tier}",
            f"RAM:        {d.available_gb:.1f} GB free of {d.total_gb:.1f} GB "
            f"(budget {d.budget_gb:.1f} GB after {RAM_RESERVE_GB} GB reserve)",
            f"Proposer:   {d.proposer}",
            f"Adversary:  {d.adversary}" + ("  [cross-family]" if d.diverse else "  [same weights]"),
            f"Arbiter:    {d.arbiter}",
            f"Residency:  {'both models resident' if d.dual_resident else 'sequential load'}",
            f"Installed:  {', '.join(d.installed)}",
        ]
        lines += [f"Note:       {n}" for n in d.notes]
        return "\n".join(lines)


# Single shared router — RAM is a global resource, so one probe serves all.
ROUTER = ModelRouter()
