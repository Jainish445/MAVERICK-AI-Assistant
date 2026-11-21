# ─────────────────────────────────────────────
#  coupling.py  –  Signals that pass between the debate models below the text
#
#  The debate roles cannot share activations or a KV cache: the two families
#  differ in tokenizer, depth, width and positional encoding, and independently
#  trained networks sit in unrelated bases. The one representation both share
#  is a probability distribution over text. Everything here works at that
#  level:
#
#    claims       the position split into numbered, individually attackable
#                 assertions, with character offsets into the generated text
#    token_unc    how committed the author's model was while writing each
#                 claim, from its per-token distributions (not the sampled
#                 token, which at temperature > 0 is partly sampling noise)
#    probes       a one-token YES/NO question per claim under each family,
#                 read as log-odds and calibrated per model, because the two
#                 families put the same belief on very different scales
#    novelty      whether an objection repeats an earlier one, by embedding
#                 similarity rather than string prefix
#    schemas      JSON shapes for objections that name their target claim and
#                 defences that answer each objection by number
# ─────────────────────────────────────────────

import json
import math
import re
import time
from dataclasses import dataclass, field

import ollama

from config import NOVELTY_THRESHOLD, PROBE_CALIBRATION_PATH, PROBE_MAX_CLAIMS


def _a(o, k):
    """Ollama returns pydantic objects; tests pass dicts. Read either."""
    if o is None:
        return None
    return o.get(k) if isinstance(o, dict) else getattr(o, k, None)


# ── Claims ───────────────────────────────────────────────────────────────────

@dataclass
class Belief:
    model:    str
    log_odds: float | None = None
    censored: str = ""          # "upper" / "lower" when one answer fell outside top-k
    mass:     float = 0.0       # probability the model put on YES or NO at all
    p:        float | None = None   # calibrated P(true)
    seconds:  float = 0.0

    @property
    def valid(self) -> bool:
        return self.log_odds is not None and self.mass >= 0.5


@dataclass
class Claim:
    idx:   int
    text:  str
    start: int = -1             # offsets into the generated text; -1 if none
    end:   int = -1
    uncertainty: float | None = None
    fork:  str = ""
    beliefs: dict = field(default_factory=dict)     # model -> Belief

    def to_dict(self) -> dict:
        return {
            "idx": self.idx, "text": self.text,
            "uncertainty": None if self.uncertainty is None else round(self.uncertainty, 3),
            "fork": self.fork,
            "beliefs": {m: {"log_odds": None if b.log_odds is None else round(b.log_odds, 2),
                            "p": None if b.p is None else round(b.p, 3),
                            "censored": b.censored, "valid": b.valid}
                        for m, b in self.beliefs.items()},
        }


_HEAD_RE = re.compile(
    r"^[ \t]*\**[ \t]*(REVISED POSITION|STRONGEST FORM OF THE POSITION|POSITION|"
    r"REVISED REASONING|REASONING|ASSUMPTIONS|WEAKNESSES|WHAT I STILL CANNOT DEFEND|"
    r"WHAT IT STILL CANNOT ANSWER)[ \t]*\**[ \t]*:",
    re.IGNORECASE | re.MULTILINE)
_ITEM_RE = re.compile(r"^[ \t]*(\d+)[.)][ \t]+", re.MULTILINE)
_SENT_RE = re.compile(r"[^.!?;\n]+[.!?;]?")
# A user's claim is often one sentence carrying conclusion and premise
# together — "use SQLite, because we can't afford a server" — and the premise
# is usually the part worth attacking. "because" and "given that" split
# anywhere; "since", "so" and "therefore" only after a comma, where they are
# causal rather than temporal ("since 2020") or intensifying ("so small").
_CAUSAL_RE = re.compile(
    r"(?:,\s*(?:since|therefore|so|which means)|,?\s(?:because|given that))\s+",
    re.IGNORECASE)
_PRIORITY = {"POSITION": 0, "REVISED POSITION": 0, "STRONGEST FORM OF THE POSITION": 0,
             "REASONING": 1, "REVISED REASONING": 1, "ASSUMPTIONS": 2}
MIN_CLAIM_CHARS = 15


def _trimmed(text: str, s: int, e: int):
    seg = text[s:e]
    lead = len(seg) - len(seg.lstrip())
    tail = len(seg.rstrip())
    return s + lead, s + tail


def _clean(t: str) -> str:
    return re.sub(r"\s+", " ", t.replace("**", "")).strip()


def split_claims(text: str, limit: int = PROBE_MAX_CLAIMS) -> list:
    """Numbered assertions with offsets into `text`.

    Uses the proposer's mandated sections when present: the position, each
    reasoning step, and the assumptions. Weaknesses are skipped, being the
    author's own critique. Anything unstructured falls back to sentences.
    """
    spans = []                       # (priority, order, start, end)
    heads = list(_HEAD_RE.finditer(text))
    for n, h in enumerate(heads):
        name = h.group(1).upper()
        if name not in _PRIORITY:
            continue
        s, e = h.end(), heads[n + 1].start() if n + 1 < len(heads) else len(text)
        items = list(_ITEM_RE.finditer(text, s, e))
        if items:
            for k, it in enumerate(items):
                ie = items[k + 1].start() if k + 1 < len(items) else e
                spans.append((_PRIORITY[name], len(spans), it.end(), ie))
        else:
            spans.append((_PRIORITY[name], len(spans), s, e))

    if not spans:
        for m in _SENT_RE.finditer(text):
            prev = m.start()
            for cut in _CAUSAL_RE.finditer(text, m.start(), m.end()):
                spans.append((0, len(spans), prev, cut.start()))
                prev = cut.end()
            spans.append((0, len(spans), prev, m.end()))

    claims = []
    for _, _, s, e in sorted(spans):
        s, e = _trimmed(text, s, e)
        body = _clean(text[s:e])
        if len(body) >= MIN_CLAIM_CHARS:
            claims.append(Claim(idx=0, text=body, start=s, end=e))
        if len(claims) >= limit:
            break
    for i, c in enumerate(claims, 1):
        c.idx = i
    return claims


def numbered(claims: list) -> str:
    return "\n".join(f"{c.idx}. {c.text}" for c in claims)


# ── Token-level commitment ───────────────────────────────────────────────────

_STOP = {"the", "and", "for", "that", "this", "with", "are", "was", "but", "not",
         "can", "its", "has", "have", "will", "from", "which", "their", "they"}


def _content(tok: str) -> bool:
    t = tok.strip().lower()
    return len(t) >= 3 and any(ch.isalpha() for ch in t) and t not in _STOP


def token_uncertainty(claims: list, logprobs) -> int:
    """Score each claim by 1 - (top1 - top2) averaged over its content tokens.

    The margin comes from the distribution, not the sampled token: at
    temperature 0.6 the model sometimes emits a 1%-probability word, and that
    is a sampling accident rather than doubt. Returns claims scored.
    """
    positions, off = [], 0
    for t in logprobs or []:
        tok = _a(t, "token") or ""
        alts = _a(t, "top_logprobs") or []
        probs = sorted((math.exp(_a(a, "logprob")) for a in alts), reverse=True)
        if len(probs) >= 2:
            margin = probs[0] - probs[1]
        elif probs:
            margin = probs[0]
        else:
            margin = math.exp(_a(t, "logprob") or 0.0)
        positions.append((off, off + len(tok), tok, 1.0 - margin, alts))
        off += len(tok)

    scored = 0
    for c in claims:
        if c.start < 0:
            continue
        inside = [p for p in positions
                  if p[0] >= c.start and p[1] <= c.end + 1 and _content(p[2])]
        if not inside:
            continue
        c.uncertainty = sum(p[3] for p in inside) / len(inside)
        worst = max(inside, key=lambda p: p[3])
        top = sorted(worst[4], key=lambda a: -_a(a, "logprob"))[:2]
        if len(top) == 2:
            c.fork = " vs ".join(f"'{(_a(a, 'token') or '').strip()}' "
                                 f"{math.exp(_a(a, 'logprob')):.0%}" for a in top)
        scored += 1
    return scored


# ── Belief probes ────────────────────────────────────────────────────────────

PROBE_SYS = "You judge whether a statement is true. Reply with exactly one word: YES or NO."


def probe_prompt(statement: str, context: str = "") -> str:
    ctx = f"Context: {context.strip()[:300]}\n" if context.strip() else ""
    return f"{ctx}Statement: {statement}\nIs this statement true? Answer YES or NO."


def belief_from_alternatives(model: str, alts, seconds: float = 0.0) -> Belief:
    """Log-odds of YES over NO, aggregated across spellings ('YES', ' Yes', ...).

    Probability saturates at 0 or 1 on these models; log-odds keeps the graded
    signal. When one answer is absent from top-k, its logprob is at most the
    smallest one shown, so the result is a bound and is marked as such.
    """
    b = Belief(model=model, seconds=seconds)
    mass = {"yes": 0.0, "no": 0.0}
    lps = []
    for a in alts or []:
        lp = _a(a, "logprob")
        if lp is None:
            continue
        lps.append(lp)
        tok = re.sub(r"[^a-z]", "", (_a(a, "token") or "").lower())
        if tok in mass:
            mass[tok] += math.exp(lp)
    b.mass = mass["yes"] + mass["no"]
    if not lps or b.mass == 0:
        return b
    floor = min(lps)
    ly = math.log(mass["yes"]) if mass["yes"] > 0 else floor
    ln = math.log(mass["no"]) if mass["no"] > 0 else floor
    b.log_odds = ly - ln
    b.censored = "upper" if mass["yes"] == 0 else "lower" if mass["no"] == 0 else ""
    return b


def probe(model: str, statement: str, context: str = "", keep_alive=None) -> Belief:
    kw = {"model": model,
          "messages": [{"role": "system", "content": PROBE_SYS},
                       {"role": "user", "content": probe_prompt(statement, context)}],
          "logprobs": True, "top_logprobs": 20,
          "options": {"num_predict": 1, "temperature": 0.0}}
    if keep_alive:
        kw["keep_alive"] = keep_alive
    t0 = time.time()
    try:
        r = ollama.chat(**kw)
    except Exception:
        return Belief(model=model, seconds=time.time() - t0)
    first = (_a(r, "logprobs") or [None])[0]
    return belief_from_alternatives(model, _a(first, "top_logprobs"), time.time() - t0)


# ── Calibration ──────────────────────────────────────────────────────────────
# Uncontroversial statements with known answers. Deliberately outside the
# domains the engine is usually asked about, so calibration is not fitted to
# the claims it will later score.
ANCHORS = [
    (True,  "Water boils at a lower temperature at high altitude."),
    (True,  "The Earth orbits the Sun roughly once a year."),
    (True,  "Antibiotics do not work against viral infections."),
    (True,  "A larger random sample usually gives a more precise estimate."),
    (True,  "Compound interest grows faster than simple interest over long periods."),
    (True,  "Hypothermia can occur above freezing when a person is wet."),
    (True,  "Adding people to a late software project can delay it further."),
    (True,  "Regular backups reduce the damage done by losing data."),
    (False, "Humans use only ten percent of their brains."),
    (False, "Lightning never strikes the same place twice."),
    (False, "A correlation between two variables proves one causes the other."),
    (False, "Doubling the number of servers always halves response time."),
    (False, "Goldfish have a memory span of only three seconds."),
    (False, "Antibiotics are an effective treatment for the common cold."),
    (False, "A program cannot contain bugs once all its unit tests pass."),
    (False, "The Great Wall of China is visible to the naked eye from the Moon."),
]
# Bump when the calibration formula changes, so fits cached under an older
# formula are refitted instead of silently reused.
CALIBRATION_VERSION = 2

# Only an overflow guard. An earlier ±15 clip was meant to stop extreme values
# dominating the fit, but qwen2.5:3b answers NO at log-odds -18 to -25 on
# anything non-obvious, so the clip collapsed its whole negative range to one
# value and every such claim scored an identical 0.125.
_GUARD = 60.0
_SCALE = 10.0


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))


def _feature(lo: float) -> float:
    return max(-_GUARD, min(_GUARD, lo)) / _SCALE


def fit_platt(log_odds: list, labels: list, l2: float = 0.05,
              steps: int = 3000, lr: float = 0.5) -> tuple:
    """p = sigmoid(a*x + b). The L2 term keeps the slope finite when the
    anchors are perfectly separable, which they usually are for qwen."""
    xs = [_feature(v) for v in log_odds]
    a, b, n = 1.0, 0.0, len(xs)
    for _ in range(steps):
        ga = gb = 0.0
        for x, y in zip(xs, labels):
            err = _sig(a * x + b) - (1.0 if y else 0.0)
            ga += err * x
            gb += err
        a -= lr * (ga / n + 2 * l2 * a)
        b -= lr * (gb / n)
    return a, b


def platt(log_odds: float, a: float, b: float) -> float:
    return _sig(a * _feature(log_odds) + b)


class Calibrator:
    """Per-model Platt scaling, fitted once on ANCHORS and cached by digest,
    so a re-pulled model is recalibrated rather than scored with stale data."""

    def __init__(self, path: str = PROBE_CALIBRATION_PATH):
        self.path = path
        self._digests = None
        try:
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)
        except Exception:
            self.data = {}

    def _key(self, model: str) -> str:
        if self._digests is None:
            try:
                self._digests = {m.model: (m.digest or "")[:12] for m in ollama.list().models}
            except Exception:
                self._digests = {}
        return f"{model}@{self._digests.get(model, 'unknown')}#v{CALIBRATION_VERSION}"

    def cached(self, model: str):
        return self.data.get(self._key(model))

    def get(self, model: str, keep_alive=None):
        key = self._key(model)
        if key in self.data:
            return self.data[key]
        xs, ys = [], []
        for label, text in ANCHORS:
            bl = probe(model, text, keep_alive=keep_alive)
            if bl.valid:
                xs.append(bl.log_odds)
                ys.append(label)
        if len(xs) < 8 or all(ys) or not any(ys):
            return None
        a, b = fit_platt(xs, ys)
        acc = sum((platt(x, a, b) >= 0.5) == y for x, y in zip(xs, ys)) / len(xs)
        rec = {"a": round(a, 4), "b": round(b, 4), "anchors": len(xs),
               "accuracy": round(acc, 3), "at": time.strftime("%Y-%m-%d %H:%M")}
        self.data[key] = rec
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
        except Exception:
            pass
        return rec


def probe_claims(claims: list, models: list, context: str, calibrator: Calibrator,
                 keep_alive=None) -> dict:
    """Probe every claim under every model, batched per model so a machine
    loading models sequentially swaps once per model rather than per claim."""
    report = {}
    for m in models:
        t0 = time.time()
        rec = calibrator.get(m, keep_alive=keep_alive)
        for c in claims:
            bl = probe(m, c.text, context, keep_alive=keep_alive)
            if rec and bl.log_odds is not None:
                bl.p = platt(bl.log_odds, rec["a"], rec["b"])
            c.beliefs[m] = bl
        report[m] = {"calibration": rec, "seconds": round(time.time() - t0, 1)}
    return report


def disagreement(claim: Claim, model_a: str, model_b: str):
    ba, bb = claim.beliefs.get(model_a), claim.beliefs.get(model_b)
    if not (ba and bb and ba.valid and bb.valid) or ba.p is None or bb.p is None:
        return None
    return abs(ba.p - bb.p)


def render_probes(claims: list, models: list) -> str:
    lines = ["Belief probes — calibrated P(true) per model family, from one-token "
             "YES/NO log-odds. No prose is exchanged."]
    for c in claims:
        cells = []
        for m in models:
            bl = c.beliefs.get(m)
            if bl is None or not bl.valid:
                cells.append(f"{m} n/a")
            elif bl.p is None:
                cells.append(f"{m} log-odds {bl.log_odds:+.1f}")
            else:
                cells.append(f"{m} {bl.p:.0%}")
        gap = disagreement(c, models[0], models[1]) if len(models) == 2 else None
        tail = f"   gap {gap:.2f}" if gap is not None else ""
        unc = f"   author commitment {1 - c.uncertainty:.0%}" if c.uncertainty is not None else ""
        lines.append(f"{c.idx}. {c.text[:90]}")
        lines.append(f"   {'  ·  '.join(cells)}{tail}{unc}")
    return "\n".join(lines)


def steering_block(claims: list, proposer: str, adversary: str, diverse: bool,
                   max_signals: int = 3) -> str:
    """What the adversary is told about the other model's internal state."""
    best = {}

    def offer(c, strength, line):
        if c.idx not in best or strength > best[c.idx][0]:
            best[c.idx] = (strength, line)

    for c in claims:
        gap = disagreement(c, proposer, adversary) if diverse else None
        if gap is not None and gap >= 0.4:
            pa, pb = c.beliefs[proposer].p, c.beliefs[adversary].p
            offer(c, 1.0 + gap, f"Claim {c.idx}: the two model families disagree about "
                                f"it — {proposer} rates it {pa:.0%} likely true, "
                                f"{adversary} {pb:.0%}.")
        own = c.beliefs.get(adversary)
        if own and own.valid and own.p is not None and own.p <= 0.35:
            offer(c, 1.0 - own.p, f"Claim {c.idx}: your own model family doubts it — "
                                  f"{own.p:.0%} likely true.")
    scored = [c for c in claims if c.uncertainty is not None]
    if scored:
        w = max(scored, key=lambda c: c.uncertainty)
        offer(w, w.uncertainty, f"Claim {w.idx}: the author's model was least committed "
                                f"while writing it" + (f" (sharpest fork: {w.fork})" if w.fork else "") + ".")
    if not best:
        return ""
    picked = sorted(best.values(), key=lambda v: -v[0])[:max_signals]
    return ("SIGNALS FROM BELOW THE TEXT\n"
            "These come from the models' probability distributions, not from the "
            "wording. They say where to look first. They are not objections, and a "
            "claim with no signal can still be wrong. Do not repeat these numbers "
            "as objections: find what is actually wrong with the claim, in your "
            "own words.\n"
            + "\n".join(f"- {line}" for _, line in picked))


# ── Objection novelty ────────────────────────────────────────────────────────

class NoveltyIndex:
    """Max cosine similarity of each new objection to every earlier one."""

    _fn = None

    def __init__(self, threshold: float = NOVELTY_THRESHOLD):
        self.threshold = threshold
        self.error = None
        self.nearest = []        # per text in the last call: index of its closest earlier text, or -1
        self._rows = []

    def similarity(self, texts: list):
        """Similarity to what has been seen so far, then remember `texts`.
        None if the embedding model is unavailable — the caller must fall back
        visibly, never silently treat a failure as 'everything is new'."""
        if not texts:
            return []
        try:
            import numpy as np
            if NoveltyIndex._fn is None:
                from chromadb.utils import embedding_functions as ef
                NoveltyIndex._fn = ef.DefaultEmbeddingFunction()
            E = np.asarray(NoveltyIndex._fn(list(texts)), dtype=float)
            E /= np.linalg.norm(E, axis=1, keepdims=True)
        except Exception as e:
            self.error = str(e)
            return None
        if self._rows:
            S = E @ np.vstack(self._rows).T
            sims, self.nearest = S.max(axis=1).tolist(), S.argmax(axis=1).tolist()
        else:
            sims, self.nearest = [0.0] * len(texts), [-1] * len(texts)
        self._rows.extend(E)
        return [float(s) for s in sims]


# ── Schemas ──────────────────────────────────────────────────────────────────

OBJECTION_SCHEMA = {
    "type": "object",
    "properties": {"objections": {
        "type": "array", "minItems": 1, "maxItems": 5,
        "items": {"type": "object",
                  "properties": {"severity": {"type": "string", "enum": ["CRITICAL", "MAJOR", "MINOR"]},
                                 "target": {"type": "integer"},
                                 "objection": {"type": "string"}},
                  "required": ["severity", "target", "objection"]}}},
    "required": ["objections"],
}

DEFENCE_SCHEMA = {
    "type": "object",
    "properties": {
        "responses": {"type": "array", "items": {
            "type": "object",
            "properties": {"objection": {"type": "integer"},
                           "verdict": {"type": "string", "enum": ["CONCEDE", "REBUT"]},
                           "reason": {"type": "string"}},
            "required": ["objection", "verdict", "reason"]}},
        "revised_position": {"type": "string"},
        "revised_reasoning": {"type": "array", "items": {"type": "string"}},
        "still_cannot_defend": {"type": "string"},
    },
    "required": ["responses", "revised_position", "revised_reasoning", "still_cannot_defend"],
}

_OBJ_BLOCK = re.compile(r"\{[^{}]*\}")


def _loads(raw: str):
    try:
        return json.loads(raw)
    except Exception:
        return None


def parse_structured_objections(raw: str):
    """List of {severity, target, text}; None if nothing usable came back.
    A reply cut off by the token ceiling still yields its complete objects."""
    data = _loads(raw)
    items = data.get("objections") if isinstance(data, dict) else None
    if not isinstance(items, list):
        items = [x for x in (_loads(m.group(0)) for m in _OBJ_BLOCK.finditer(raw or ""))
                 if isinstance(x, dict) and "objection" in x]
    out, seen = [], set()
    for it in items:
        if not isinstance(it, dict):
            continue
        sev = str(it.get("severity", "")).upper()
        text = str(it.get("objection", "")).strip()
        if sev not in ("CRITICAL", "MAJOR", "MINOR") or len(text) < 12:
            continue
        key = text.lower()[:60]
        if key in seen:
            continue
        seen.add(key)
        try:
            target = max(0, int(it.get("target", 0)))
        except (TypeError, ValueError):
            target = 0
        out.append({"severity": sev, "target": target, "text": text})
    return out[:5] or None


def parse_structured_defence(raw: str):
    """{responses: [(number, verdict, reason)], revised_position, revised_reasoning,
    still_cannot_defend}; None if no verdict could be recovered."""
    data = _loads(raw)
    if not isinstance(data, dict):
        resp = [x for x in (_loads(m.group(0)) for m in _OBJ_BLOCK.finditer(raw or ""))
                if isinstance(x, dict) and "verdict" in x]
        data = {"responses": resp}
        m = re.search(r'"revised_position"\s*:\s*"((?:[^"\\]|\\.)*)"', raw or "")
        if m:
            data["revised_position"] = _loads(f'"{m.group(1)}"') or ""
    responses = []
    for r in data.get("responses") or []:
        try:
            n = int(r.get("objection"))
        except (TypeError, ValueError, AttributeError):
            continue
        v = str(r.get("verdict", "")).upper()
        if v in ("CONCEDE", "REBUT"):
            responses.append((n, v, str(r.get("reason", "")).strip()))
    if not responses:
        return None
    reasoning = data.get("revised_reasoning") or []
    return {"responses": responses,
            "revised_position": str(data.get("revised_position") or "").strip(),
            "revised_reasoning": [str(x).strip() for x in reasoning if str(x).strip()],
            "still_cannot_defend": str(data.get("still_cannot_defend") or "").strip()}
