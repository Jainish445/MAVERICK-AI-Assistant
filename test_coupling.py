"""Checks for the below-the-text coupling. No model is called: Ollama and the
embedding model are replaced by deterministic fakes, so this runs in seconds.

The fidelity check matters most. With every coupling flag off, the engine must
send the models exactly what the committed text-only engine sent, or an
ablation comparing the two measures a changed baseline instead of the
coupling.

    python test_coupling.py
"""
import copy
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import traceback
from types import SimpleNamespace

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ollama

import config
import coupling as CP
import diogenes as D
from model_router import ROUTER, RouteDecision

RESULTS = []


def check(name):
    def wrap(fn):
        RESULTS.append((name, fn))
        return fn
    return wrap


# ── Fixtures ────────────────────────────────────────────────────────────────

POSITION = ("POSITION: Use SQLite for the app.\n\n"
            "REASONING:\n"
            "1. SQLite needs no server to operate.\n"
            "2. The data volume is small enough for one file.\n"
            "ASSUMPTIONS: Only one device writes at a time.\n"
            "WEAKNESSES: Sync is not addressed.")

ROUTE = RouteDecision(proposer="qwen2.5:3b", adversary="llama3.2:3b",
                      arbiter="qwen2.5:3b", chat="qwen2.5:3b", tier="LIGHT",
                      available_gb=3.0, total_gb=15.4, budget_gb=0.5,
                      dual_resident=False, diverse=True)


def tokens_for(text, forks=None):
    """Whitespace-attached tokens that join back to `text` exactly."""
    forks = forks or {}
    out = []
    for tok in re.findall(r"\s*\S+", text):
        word = tok.strip()
        if word in forks:
            a, b = forks[word]
            alts = [{"token": " " + word, "logprob": math.log(a)},
                    {"token": " other", "logprob": math.log(b)}]
        else:
            alts = [{"token": tok, "logprob": math.log(0.99)},
                    {"token": " x", "logprob": math.log(0.01)}]
        out.append({"token": tok, "logprob": alts[0]["logprob"], "top_logprobs": alts})
    assert "".join(t["token"] for t in out) == text
    return out


def yes_no(p_yes):
    return [{"token": "YES", "logprob": math.log(p_yes)},
            {"token": "NO", "logprob": math.log(1 - p_yes)},
            {"token": " maybe", "logprob": -12.0}]


class FakeOllama:
    """Answers by role, recognised from the system prompt."""

    def __init__(self, structured_ok=True):
        self.calls = []
        self.structured_ok = structured_ok
        self.anchor = {text: label for label, text in CP.ANCHORS}

    def chat(self, **kw):
        self.calls.append({k: copy.deepcopy(kw.get(k)) for k in
                           ("model", "messages", "options", "keep_alive",
                            "format", "logprobs", "top_logprobs")})
        sys_p = kw["messages"][0]["content"]
        user = kw["messages"][-1]["content"]
        fmt = kw.get("format")
        lp = None
        if sys_p.startswith("You judge whether"):
            stmt = re.search(r"Statement: (.*)\n", user).group(1)
            if stmt in self.anchor:
                p = 0.97 if self.anchor[stmt] else 0.02
            elif "llama" in kw["model"] and "one file" in stmt:
                p = 0.05                      # the families disagree here
            else:
                p = 0.9
            first = {"token": "YES" if p >= 0.5 else "NO",
                     "logprob": math.log(max(p, 1 - p)), "top_logprobs": yes_no(p)}
            return SimpleNamespace(message=SimpleNamespace(content=first["token"]),
                                   logprobs=[first])
        if "PROPOSER inside" in sys_p and "has been attacked" not in sys_p:
            text = POSITION
            if kw.get("logprobs"):
                lp = tokens_for(text, forks={"file.": (0.30, 0.28)})
        elif "You are DIOGENES, the adversary" in sys_p:
            if fmt and self.structured_ok:
                text = json.dumps({"objections": [
                    {"severity": "CRITICAL", "target": 4,
                     "objection": "Nothing establishes a single writer; sync breaks it."},
                    {"severity": "MAJOR", "target": 3,
                     "objection": "Small data today says nothing about growth."}]})
            elif fmt:
                text = "not json at all"
            else:
                text = ("[CRITICAL] Nothing establishes a single writer; sync breaks it.\n"
                        "[MAJOR] Small data today says nothing about growth.")
        elif "has been attacked" in sys_p or "DEFENDER inside" in sys_p:
            if fmt and self.structured_ok:
                text = json.dumps({
                    "responses": [
                        {"objection": 1, "verdict": "CONCEDE", "reason": "Sync needs a real concurrency story."},
                        {"objection": 2, "verdict": "REBUT", "reason": "Growth is bounded for a notes app."}],
                    "revised_position": "Use SQLite with a sync layer.",
                    "revised_reasoning": ["No server is needed.", "Conflicts get resolved explicitly."],
                    "still_cannot_defend": "Heavy multi-device writing."})
            elif fmt:
                text = "{"
            else:
                text = ("[CONCEDE] 1 — sync needs a real concurrency story\n"
                        "[REBUT] 2 — growth is bounded for a notes app\n"
                        "REVISED POSITION: Use SQLite with a sync layer.")
        elif "ARBITER" in sys_p:
            text = "VERDICT: Stands in narrowed form.\nUNRESOLVED: multi-device writes\nCONFIDENCE: MODERATE"
        else:
            text = "ok"
        return SimpleNamespace(message=SimpleNamespace(content=text), logprobs=lp)


class FakeEmbed:
    """Bag-of-words vectors: identical texts are identical, unrelated ones are not."""

    def __call__(self, texts):
        out = []
        for t in texts:
            v = [0.0] * 64
            for w in re.findall(r"[a-z]+", t.lower()):
                v[hash(w) % 64] += 1.0
            out.append(v)
        return out


class Patched:
    def __init__(self, fake, flags):
        self.fake, self.flags = fake, flags

    def __enter__(self):
        self.saved = (ollama.chat, ROUTER.evaluate, CP.NoveltyIndex._fn,
                      {k: getattr(config, k) for k in self.flags})
        ollama.chat = self.fake.chat
        ROUTER.evaluate = lambda force=False: ROUTE
        CP.NoveltyIndex._fn = FakeEmbed()
        for k, v in self.flags.items():
            setattr(config, k, v)
        return self

    def __exit__(self, *exc):
        ollama.chat, evaluate, CP.NoveltyIndex._fn, flags = self.saved
        ROUTER.evaluate = evaluate
        for k, v in flags.items():
            setattr(config, k, v)


ALL = ("COUPLING_PROBES", "COUPLING_TOKEN_UNC", "COUPLING_STEER",
       "COUPLING_STRUCTURED", "COUPLING_EMBED")
OFF = {k: False for k in ALL}
ON = {k: True for k in ALL}


def engine_with_temp_calibration(tmpdir):
    eng = D.DiogenesEngine(memory=None)
    eng._cal = CP.Calibrator(path=os.path.join(tmpdir, "cal.json"))
    eng._cal._digests = {}
    return eng


# ── Claims and token commitment ─────────────────────────────────────────────

@check("claims come from position, reasoning and assumptions; weaknesses skipped")
def _():
    cs = CP.split_claims(POSITION)
    texts = [c.text for c in cs]
    assert texts == ["Use SQLite for the app.", "SQLite needs no server to operate.",
                     "The data volume is small enough for one file.",
                     "Only one device writes at a time."], texts
    for c in cs:
        assert CP._clean(POSITION[c.start:c.end]) == c.text


@check("unstructured text falls back to sentences; limit is respected")
def _():
    cs = CP.split_claims("Remote work harms juniors. Mentoring suffers without "
                         "proximity. Promotions track visibility.", limit=2)
    assert [c.idx for c in cs] == [1, 2] and cs[0].text.startswith("Remote work")


@check("a one-sentence claim splits into conclusion and premise, not at temporal 'since'")
def _():
    text = "We should build our app on SQLite, because a two-person team cannot afford a server."
    cs = CP.split_claims(text)
    assert [c.text for c in cs] == ["We should build our app on SQLite",
                                    "a two-person team cannot afford a server."], [c.text for c in cs]
    assert all(CP._clean(text[c.start:c.end]) == c.text for c in cs)
    assert len(CP.split_claims("Hosting prices have risen since 2020 across the region.")) == 1
    assert len(CP.split_claims("The data is so small that one file is plenty for it.")) == 1
    assert [c.text for c in CP.split_claims(
        "Remote work is fine for juniors, since mentoring happens over video calls.")] == [
        "Remote work is fine for juniors", "mentoring happens over video calls."]


@check("a re-rendered structured defence splits back into claims")
def _():
    objs = [D.Objection("CRITICAL", "a fault here that matters"),
            D.Objection("MAJOR", "another fault that matters")]
    parsed = CP.parse_structured_defence(FakeOllama().chat(
        model="m", messages=[{"role": "system", "content": "has been attacked"},
                             {"role": "user", "content": ""}],
        format=CP.DEFENCE_SCHEMA).message.content)
    _, revised = D.apply_structured_defence(objs, parsed, "question")
    assert [c.text for c in CP.split_claims(revised)][:2] == [
        "Use SQLite with a sync layer.", "No server is needed."]


@check("token commitment reads the distribution and names the fork")
def _():
    cs = CP.split_claims(POSITION)
    assert CP.token_uncertainty(cs, tokens_for(POSITION, {"file.": (0.30, 0.28)})) == len(cs)
    by = {c.idx: c for c in cs}
    assert by[3].uncertainty > by[2].uncertainty, (by[3].uncertainty, by[2].uncertainty)
    assert "30%" in by[3].fork and "28%" in by[3].fork


# ── Probes and calibration ──────────────────────────────────────────────────

@check("YES/NO aggregates spellings; a missing answer gives a marked bound")
def _():
    b = CP.belief_from_alternatives("m", [{"token": "YES", "logprob": math.log(0.5)},
                                          {"token": " Yes", "logprob": math.log(0.2)},
                                          {"token": "NO", "logprob": math.log(0.3)}])
    assert abs(b.log_odds - math.log(0.7 / 0.3)) < 1e-9 and b.valid and not b.censored
    c = CP.belief_from_alternatives("m", [{"token": "NO", "logprob": -0.001},
                                          {"token": ".NO", "logprob": -19.0}])
    assert c.censored == "upper" and c.log_odds < -18
    d = CP.belief_from_alternatives("m", [{"token": "The", "logprob": -0.1},
                                          {"token": "YES", "logprob": -3.0}])
    assert not d.valid


@check("Platt fit stays finite on separable anchors and is monotone")
def _():
    a, b = CP.fit_platt([3.0, 2.5, 4.0, -20.0, -22.0, -18.0],
                        [True, True, True, False, False, False])
    assert math.isfinite(a) and a > 0
    assert CP.platt(3.0, a, b) > 0.5 > CP.platt(-20.0, a, b)
    assert CP.platt(-5.0, a, b) > CP.platt(-20.0, a, b)
    # Values far below any plausible clip must stay distinguishable: qwen
    # answers NO at -18 to -25, and collapsing that range erased its signal.
    assert CP.platt(-18.0, a, b) > CP.platt(-25.0, a, b) > 0.0


@check("novelty index reports the nearest earlier objection")
def _():
    saved = CP.NoveltyIndex._fn
    CP.NoveltyIndex._fn = FakeEmbed()
    try:
        n = CP.NoveltyIndex()
        assert n.similarity(["sync conflicts are ignored", "the budget is never quantified"]) == [0.0, 0.0]
        assert n.nearest == [-1, -1]
        sims = n.similarity(["the budget is never quantified", "daylight is not considered"])
        assert n.nearest[0] == 1 and sims[0] > 0.99 and sims[1] < 0.5
    finally:
        CP.NoveltyIndex._fn = saved


@check("steering names the disputed claim and stays empty without signals")
def _():
    c = CP.Claim(2, "The data volume is small enough for one file.")
    c.beliefs = {"qwen2.5:3b": CP.Belief("qwen2.5:3b", 2.0, mass=1, p=0.9),
                 "llama3.2:3b": CP.Belief("llama3.2:3b", -3.0, mass=1, p=0.1)}
    block = CP.steering_block([c], "qwen2.5:3b", "llama3.2:3b", True)
    assert "Claim 2" in block and "disagree" in block
    assert CP.steering_block([CP.Claim(1, "Nothing known here at all.")],
                             "qwen2.5:3b", "llama3.2:3b", True) == ""


# ── Structured output ───────────────────────────────────────────────────────

@check("structured objections: valid, truncated, and unusable replies")
def _():
    full = json.dumps({"objections": [
        {"severity": "major", "target": 2, "objection": "A long enough objection."},
        {"severity": "BOGUS", "target": 1, "objection": "Dropped for its severity."}]})
    got = CP.parse_structured_objections(full)
    assert got == [{"severity": "MAJOR", "target": 2, "text": "A long enough objection."}]
    cut = ('{"objections": [{"severity": "CRITICAL", "target": 1, '
           '"objection": "Complete first objection."}, {"severity": "MAJ')
    assert CP.parse_structured_objections(cut)[0]["target"] == 1
    assert CP.parse_structured_objections("I refuse.") is None


@check("structured defence maps verdicts by number, ignoring bad numbers")
def _():
    objs = [D.Objection("CRITICAL", "first objection text"),
            D.Objection("MINOR", "second objection text")]
    parsed = {"responses": [(2, "REBUT", "because reasons"), (9, "CONCEDE", "no such"),
                            (1, "CONCEDE", "fair point")],
              "revised_position": "Narrower claim.", "revised_reasoning": [],
              "still_cannot_defend": ""}
    display, revised = D.apply_structured_defence(objs, parsed, "claim")
    assert [o.verdict for o in objs] == ["conceded", "rebutted"]
    assert revised == "STRONGEST FORM OF THE POSITION: Narrower claim."
    assert "[CONCEDE] 9" not in display


# ── The engine ──────────────────────────────────────────────────────────────

def _load_head_engine(tmpdir):
    src = subprocess.run(["git", "show", "HEAD:diogenes.py"], cwd=HERE,
                         capture_output=True, text=True, encoding="utf-8").stdout
    assert "class DiogenesEngine" in src, "could not read committed diogenes.py"
    path = os.path.join(tmpdir, "diogenes_head.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location("diogenes_head", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@check("flags off: every model call is identical to the committed engine")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        head = _load_head_engine(tmp)
        for query in ("Should a two-person team use SQLite?",
                      "We should use SQLite because it needs no server at all."):
            old, new = FakeOllama(), FakeOllama()
            with Patched(old, OFF):
                d_old = head.DiogenesEngine(memory=None).deliberate(query)
            with Patched(new, OFF):
                d_new = D.DiogenesEngine(memory=None).deliberate(query)
            assert len(old.calls) == len(new.calls), (len(old.calls), len(new.calls))
            for i, (a, b) in enumerate(zip(old.calls, new.calls)):
                assert a == b, f"call {i} differs for {query!r}"
            assert [s.kind for s in d_old.stages] == [s.kind for s in d_new.stages]
            assert d_old.robustness == d_new.robustness and d_new.coupling == {}


@check("flags on: probes, targets, steering, convergence and summary")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        fake = FakeOllama()
        with Patched(fake, ON):
            eng = engine_with_temp_calibration(tmp)
            d = eng.deliberate("Should a two-person team use SQLite?")
        kinds = [s.kind for s in d.stages]
        assert "probe" in kinds and kinds.index("probe") < kinds.index("challenge"), kinds
        ch = next(s for s in d.stages if s.kind == "challenge")
        assert [o.target for o in ch.objections] == [4, 3]
        assert ch.objections[1].target_text.startswith("The data volume")
        adv_prompt = next(c for c in fake.calls if c["format"] == CP.OBJECTION_SCHEMA)
        user = adv_prompt["messages"][-1]["content"]
        assert "CLAIMS UNDER REVIEW" in user and "SIGNALS FROM BELOW THE TEXT" in user
        assert "Claim 3" in user            # the disputed claim is surfaced
        proposer = next(c for c in fake.calls if c["logprobs"])
        assert proposer["top_logprobs"] == 5
        assert d.converged and d.rounds_run == 2
        assert "Do not repeat these numbers" in user
        # Round 2 repeats round 1 word for word, so each objection is a repeat
        # and inherits its earlier verdict instead of being scored as open.
        r1, r2 = [s for s in d.stages if s.kind == "challenge"]
        assert [o.verdict for o in r2.objections] == [o.verdict for o in r1.objections] \
            == ["conceded", "rebutted"], [o.verdict for o in r2.objections]
        assert all(o.response.startswith("same fault") for o in r2.objections)
        assert not any(not o.resolved for o in d.all_objections())
        s = d.coupling["summary"]
        assert s["probe_gap_mean"] is not None and s["probe_flips"] >= 1, s
        assert s["targeted"] >= 2 and s["structured_fallbacks"] == 0 and s["steered"]
        rows = d.coupling["targets"]
        assert {r["target"] for r in rows} == {3, 4} and all(r["uncertainty"] is not None for r in rows)
        json.dumps(d.coupling)
        json.dumps([s.data for s in d.stages])
        assert os.path.exists(os.path.join(tmp, "cal.json"))


@check("structured output that fails is re-run on the text path, visibly counted")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        with Patched(FakeOllama(structured_ok=False), ON):
            d = engine_with_temp_calibration(tmp).deliberate("Should a team use SQLite?")
        st = d.coupling["structured"]
        assert st.get("adversary_fallback", 0) >= 1 and st.get("defence_fallback", 0) >= 1
        ch = next(s for s in d.stages if s.kind == "challenge")
        assert len(ch.objections) == 2 and all(o.target == 0 for o in ch.objections)
        assert any(o.verdict == "conceded" for o in ch.objections)


@check("embedding failure falls back to prefix matching and says so")
def _():
    class Broken:
        def __call__(self, texts):
            raise RuntimeError("onnx model missing")
    with tempfile.TemporaryDirectory() as tmp:
        with Patched(FakeOllama(), {**ON, "COUPLING_PROBES": False}):
            CP.NoveltyIndex._fn = Broken()
            d = engine_with_temp_calibration(tmp).deliberate("Should a team use SQLite?")
        notes = [s.text for s in d.stages if s.kind == "note"]
        assert any("falling back to prefix" in n for n in notes), notes
        assert d.coupling["novelty_by_round"][0]["method"] == "prefix"


if __name__ == "__main__":
    failed = 0
    for name, fn in RESULTS:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception:
            failed += 1
            print(f"  FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} passed")
    sys.exit(1 if failed else 0)
