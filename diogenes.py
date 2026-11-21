# ─────────────────────────────────────────────
#  diogenes.py  –  The counter-argument engine
#                  (Adversarial Validation Engine + Interactive Critique Kernel)
#
#  Two entry paths, chosen by what the user actually said:
#
#    A question ("should we migrate to Postgres?")
#       PROPOSE → CHALLENGE → DEFEND/REFINE → (loop) → ARBITRATE
#       proposer  adversary   proposer                  arbiter
#
#    A claim ("we should migrate to Postgres, it'll cut our costs")
#       POSITION → CHALLENGE → STEELMAN → (loop) → ARBITRATE
#       the user   adversary   defender             arbiter
#
#  The difference matters. When the user asserts something, generating a fresh
#  proposal and attacking that would critique the model's argument instead of
#  theirs — which is not what they asked for. In claim mode the user's own
#  words go under the knife, and the defender's job flips from defending its
#  own reasoning to giving the user's position the best case it can bear.
#
#  Domain-neutral by design: it challenges business decisions, code
#  architecture, essays and life choices with the same machinery. Physical
#  safety doctrine lives in survival.py, where it belongs.
# ─────────────────────────────────────────────

import re
import time
from dataclasses import dataclass, field

import ollama

import config
from config import (
    AGENT_NAME, DIOGENES_NAME, USER_NAME, DEBATE_ROUNDS, EARLY_CONVERGENCE,
    ROLE_TEMPERATURE, ROLE_MAX_TOKENS,
)
from model_router import ROUTER
import coupling as CP

# ── Severity taxonomy the adversary must tag its objections with ─────────────
SEVERITIES = ["CRITICAL", "MAJOR", "MINOR"]
SEVERITY_WEIGHT = {"CRITICAL": 5.0, "MAJOR": 2.5, "MINOR": 1.0}
SERIOUS = ("CRITICAL", "MAJOR")


# ── Data carried through the pipeline ────────────────────────────────────────

@dataclass
class Objection:
    severity: str
    text:     str
    verdict:  str = "open"     # open | conceded | rebutted
    response: str = ""
    target:   int = 0          # claim number attacked; 0 = the position as a whole
    target_text: str = ""      # that claim's text, since numbering changes per round
    novelty:  float | None = None   # 1 - max similarity to any earlier objection

    @property
    def resolved(self) -> bool:
        return self.verdict in ("conceded", "rebutted")


@dataclass
class Stage:
    """One visible step of the debate — what the UI renders."""
    kind:    str          # propose | challenge | defend | arbitrate | note
    role:    str          # proposer | adversary | arbiter | system
    model:   str
    text:    str
    round:   int = 0
    seconds: float = 0.0
    objections: list = field(default_factory=list)
    data:    dict = field(default_factory=dict)   # machine-readable payload, e.g. probes


@dataclass
class Deliberation:
    """The full record of one adversarial pass."""
    query:      str
    answer:     str = ""
    stages:     list = field(default_factory=list)
    rounds_run: int = 0
    converged:  bool = False
    robustness: float = 0.0
    confidence: str = "—"
    residual:   list = field(default_factory=list)
    route:      object = None
    elapsed:    float = 0.0
    escalated:  bool = True
    reasons:    list = field(default_factory=list)
    stance:     str = "question"     # "claim" = the user's own words were attacked
    mode:       str = "diogenes"
    # Sub-surface coupling evidence: flags in force, claims with their probe
    # beliefs and token commitment, novelty per round, structured-output
    # outcomes and any fallback taken. Empty when every coupling flag is off.
    coupling:   dict = field(default_factory=dict)

    # Set by survival mode when the query was a routing request, so the UI can
    # draw the line on the map instead of only describing it in prose.
    route_result: object = None
    route_origin: object = None
    route_dest:   object = None

    def all_objections(self) -> list:
        """Every distinct objection raised across the debate.

        A challenge stage and the defence that answers it deliberately share
        one list of Objection instances — that is how a verdict recorded during
        the defence shows up on the challenge card. So deduplicate by identity
        here; a naive flatten double-counts every objection.
        """
        seen, out = set(), []
        for s in self.stages:
            for o in s.objections:
                if id(o) not in seen:
                    seen.add(id(o))
                    out.append(o)
        return out

    # Metrics the project's evaluation section needs.
    def metrics(self) -> dict:
        objs = self.all_objections()
        return {
            "rounds":            self.rounds_run,
            "objections":        len(objs),
            "critical":          sum(1 for o in objs if o.severity == "CRITICAL"),
            "major":             sum(1 for o in objs if o.severity == "MAJOR"),
            "minor":             sum(1 for o in objs if o.severity == "MINOR"),
            "conceded":          sum(1 for o in objs if o.verdict == "conceded"),
            "rebutted":          sum(1 for o in objs if o.verdict == "rebutted"),
            "unresolved":        sum(1 for o in objs if not o.resolved),
            "robustness":        round(self.robustness, 1),
            "confidence":        self.confidence,
            "converged":         self.converged,
            "elapsed_seconds":   round(self.elapsed, 1),
            "coupling":          dict(self.coupling.get("summary", {})),
        }

    def transcript(self) -> str:
        out = []
        for s in self.stages:
            head = f"── {s.kind.upper()} · {s.role} · {s.model}"
            if s.round:
                head += f" · round {s.round}"
            head += f" · {s.seconds:.1f}s"
            out.append(head)
            out.append(s.text.strip())
            out.append("")
        return "\n".join(out)


# ── Prompts ──────────────────────────────────────────────────────────────────

# What the adversary is required to check on every pass, whatever the subject.
# The survival edition of this engine checked physical safety invariants; the
# general edition checks the reasoning itself.
REASONING_INVARIANTS = [
    "Is the conclusion actually supported by the reasons given, or does it "
    "only sound like it follows?",
    "What has to be true for this to work, that nobody has stated?",
    "What is the strongest version of the opposite position?",
    "Whose interests or costs are missing from this framing?",
    "Is the evidence load-bearing, or is it an anecdote doing the work of data?",
    "What happens if the central assumption is wrong by a factor of two?",
    "Is a cost, a delay, or a second-order effect being quietly ignored?",
    "Would this still look right if it were someone else's idea?",
]

_PROPOSER_SYS = f"""You are the PROPOSER inside {DIOGENES_NAME}, a local
counter-argument engine working for {USER_NAME}.

Give your genuine best answer to what the user asked. Be concrete and commit to
a position — a hedged non-answer cannot be tested, and testing is the point.

Structure your answer exactly like this:
POSITION: one or two sentences — what you actually think, stated plainly.
REASONING:
1. …
2. …
ASSUMPTIONS: what you had to take for granted because the user did not say.
WEAKNESSES: where this is most likely to be wrong.

Rules:
- Take a side. "It depends" is only acceptable if you then say on what, and
  what you would conclude under each branch.
- State assumptions honestly. The ones you hide are the ones that get attacked.
- Do not pad. Every sentence should carry an argument.
- You have no internet. Everything you know is local and may be out of date."""

_ADVERSARY_SYS = f"""You are DIOGENES, the adversary. You did NOT write the
position under review, you are not trying to be agreeable, and you gain nothing
by being liked. Your job is to find where this reasoning breaks.

Attack it. Output one line per fault, tagged by severity. Like this:

[CRITICAL] The conclusion assumes the trend continues linearly, and the entire
recommendation collapses if it plateaus — which is what the cited data shows.
[MAJOR] It compares the new cost against zero rather than against the cost of
doing nothing, which flatters the result.
[MINOR] "Significant improvement" is never quantified, so it cannot be checked.

CRITICAL = the conclusion does not survive this. The argument fails.
MAJOR    = the argument holds only under conditions that were never established.
MINOR    = imprecision, missing evidence, or an unstated assumption.

Work through every one of these before you finish:
{chr(10).join('- ' + s for s in REASONING_INVARIANTS)}

Rules:
- Between 2 and 5 objections. Sharpest first.
- Attack the reasoning, never the person.
- Write your own words after the tag. Never copy this template's wording.
- Do not restate the position. Do not praise it. Do not offer your own answer.
- No objection may be a rewording of another.
- Do not manufacture a fault to seem rigorous — but a position with zero faults
  is very rare, so look harder before you claim it."""

_DEFENDER_SYS = f"""You are the PROPOSER inside {DIOGENES_NAME}. Your position
has been attacked. Answer the critique honestly — you are trying to reach the
truth, not to win.

For each objection, output one line starting with [CONCEDE] or [REBUT], the
objection's number, and then your actual reasoning. Like this:

[CONCEDE] 1 — the linear extrapolation is doing work the data does not support;
I am narrowing the claim to the next two quarters only
[REBUT] 2 — the comparison is against the do-nothing baseline; it is stated in
reason 3, so the objection misreads the argument
[CONCEDE] 3 — quantifying it: 15-20% on the sample given, not "significant"

Then output your revised position:

REVISED POSITION: …
REVISED REASONING:
1. …
2. …
WHAT I STILL CANNOT DEFEND: what remains genuinely uncertain after the revision.

Rules:
- Write your own words after the dash. Never copy this template's wording.
- Concede when the objection is right. A conceded fault that gets fixed is the
  whole point of this system.
- Conceding every objection is a failure, not politeness. If an objection is
  wrong, misreads the argument, or invents a constraint nobody claimed, rebut
  it and say why.
- Rebut only with an actual reason, never by restating your original claim.
- If the critique has genuinely destroyed the position, say so and abandon it.
  That is a valid outcome, not a defeat.
- Address every objection exactly once."""

# In claim mode the user supplied the position, so the model defends someone
# else's argument. It has to steelman rather than retreat, or the user only
# ever hears their own idea attacked and never hears its best case.
_STEELMAN_SYS = f"""You are the DEFENDER inside {DIOGENES_NAME}. The position
under attack is {USER_NAME}'s, not yours. Your job is to give it the strongest
honest defence it can bear — the defence its smartest advocate would give.

For each objection, output one line starting with [CONCEDE] or [REBUT], the
objection's number, and then your actual reasoning. Like this:

[REBUT] 1 — the objection assumes a fixed budget, but the claim was explicitly
about marginal spend, where the arithmetic goes the other way
[CONCEDE] 2 — this one lands; the position cannot survive without evidence the
effect persists past the first year

Then output:

STRONGEST FORM OF THE POSITION: the argument restated at its most defensible,
including any narrowing it needs to survive.
WHAT IT STILL CANNOT ANSWER: the objections that genuinely stuck.

Rules:
- Steelman, do not flatter. Defending a bad argument badly helps nobody, and
  neither does pretending it is better than it is.
- Concede what genuinely lands. If the position cannot be saved, say so plainly.
- Rebutting every objection is a failure, not loyalty. You are not the
  position's lawyer; you are testing whether it holds. If you find yourself
  rebutting a CRITICAL objection, be sure you have an actual reason and not
  just a reframing of the original claim.
- Never invent facts to rescue it. A defence that needs invented evidence is a
  concession in disguise."""

_ARBITER_SYS = f"""You are the ARBITER inside {DIOGENES_NAME}. You have read a
position, an adversarial critique, and a defence. Deliver the honest verdict.

You are not a mediator and you are not here to split the difference. If the
position survived, say so. If it was destroyed, say that just as plainly.

Structure:
VERDICT: does the position stand, stand in narrowed form, or fail? 1-2 sentences.
WHAT SURVIVED: the parts that held up under attack.
WHAT DID NOT: the objections that stuck, and what they cost the argument.
IF YOU ACT ON THIS: the practical upshot, given what survived.
UNRESOLVED: what the debate could not settle — state it plainly.
CONFIDENCE: HIGH, MODERATE or LOW, followed by a short reason.

Rules:
- Where the adversary was right and it was conceded, that fix binds the verdict.
- Where they disagreed and neither won, say the question is open and name what
  evidence would close it.
- Do not manufacture balance. "Both sides have a point" is only an acceptable
  verdict when it is actually true.
- Never flatter the user because the position was theirs."""

# Structured-output variants. Each is the text prompt plus an override, rather
# than a rewrite, so the reasoning instructions are identical in both modes and
# an ablation compares output format alone.
_JSON_OBJECTIONS = """

OUTPUT FORMAT OVERRIDE: ignore the one-line format shown above. Respond only
with JSON. For each objection give its severity, the number of the claim it
attacks as "target" (0 if it attacks the position as a whole), and the
objection itself, in your own words, as "objection"."""

_JSON_DEFENCE = """

OUTPUT FORMAT OVERRIDE: ignore the line format shown above. Respond only with
JSON. Put one entry in "responses" per objection, using the objection's
number, CONCEDE or REBUT, and your actual reason. Then give
"revised_position", "revised_reasoning" as a list of short steps, and
"still_cannot_defend"."""

_JSON_STEELMAN = """

OUTPUT FORMAT OVERRIDE: ignore the line format shown above. Respond only with
JSON. Put one entry in "responses" per objection, using the objection's
number, CONCEDE or REBUT, and your actual reason. Put the strongest form of
the position in "revised_position", its supporting steps in
"revised_reasoning", and what it still cannot answer in
"still_cannot_defend"."""

_CHAT_SYS = f"""You are {AGENT_NAME}, a local AI assistant for {USER_NAME}.
Personality: calm, precise, and slightly dry. You run entirely on this machine
with no internet access.

You have tools to take real actions on this computer — use them when the request
warrants it, and report what the tool returned rather than describing what you
are about to do. Never claim to have read, found or changed a file unless a
tool actually returned that result.

You can work with code in the current workspace: `find_files` locates files,
`grep` searches their contents, `read_file` shows a file with line numbers,
`edit_file` replaces an exact snippet, and `write_file` creates one.

Working order matters. Locate before reading, and always read before editing —
`edit_file` needs the old text copied verbatim from the file, indentation
included, and it will refuse anything that is not an exact, unique match.

Answer the question that was asked. Keep it short and conversational; it may be
spoken aloud. Do not offer menus of what else you could do, and do not end with
an offer of further assistance — the user will ask if they want more."""


# ── Stance detection ─────────────────────────────────────────────────────────
# Openers that mark a request for an answer rather than an assertion of one.
_QUESTION_OPENERS = (
    "should ", "what ", "which ", "how ", "why ", "when ", "where ", "who ",
    "is ", "are ", "was ", "were ", "do ", "does ", "did ", "can ", "could ",
    "would ", "will ", "shall ", "may ", "might ", "am i", "give me",
    "tell me", "explain", "compare", "help me", "evaluate", "assess",
)

# First-person commitment: the user is staking a position, not asking for one.
_CLAIM_MARKERS = (
    "i think", "i believe", "i reckon", "my view", "my position",
    "my plan is", "i'm going to", "im going to", "i am going to",
    "i've decided", "ive decided", "i have decided", "we should",
    "i should", "obviously", "clearly ", "everyone knows", "it's obvious",
    "the best way is", "the right answer is", "there's no reason",
    "prove me wrong", "change my mind", "convince me",
)


# A copula or modal in a non-leading position turns a phrase into a predication:
# "X is Y" asserts, while a leading "Is X Y" asks.
_ASSERTIVE_INFIX = (
    " is ", " are ", " was ", " were ", " isn't ", " aren't ", " will ",
    " won't ", " should ", " shouldn't ", " must ", " can't ", " cannot ",
    " does ", " doesn't ", " has ", " have ", " beats ", " outperforms ",
    " causes ", " means ", " makes ", " needs ", " requires ",
)


def detect_stance(text: str) -> str:
    """'claim' if the user asserted a position, 'question' if they asked for one.

    Cheap and deliberately biased toward 'question': mistaking a question for a
    claim puts the user's words under attack when they never staked anything,
    which reads as the engine picking a fight with a request for help.
    """
    t = text.strip().lower()
    if not t:
        return "question"

    for m in _CLAIM_MARKERS:
        if m in t:
            return "claim"
    if t.endswith("?"):
        return "question"
    if t.startswith(_QUESTION_OPENERS):
        return "question"

    # A short declarative is still a position if it actually predicates
    # something — "microservices are overrated" is an argument, while
    # "postgres vs mysql" is only a topic and deserves a proposal first.
    if any(v in f" {t} " for v in _ASSERTIVE_INFIX):
        return "claim"

    # Longer declaratives are positions even without a copula, e.g.
    # "remote work destroys junior engineers' career development".
    return "claim" if len(t.split()) >= 6 else "question"


# ── Ollama call helper ───────────────────────────────────────────────────────

_ROLE_FIELD = {"proposer": "proposer", "defender": "proposer",
               "adversary": "adversary", "arbiter": "arbiter", "chat": "chat"}


def _call_full(role: str, messages: list, fmt=None, logprobs: bool = False,
               route=None):
    """One role's turn with the optional sub-surface extras.

    Returns (raw_text, model, seconds, logprobs, error). The text is left
    unstripped, because token logprobs index into it character for character.

    Pass the debate's opening `route` to hold every role to that assignment.
    Asking the router afresh on each call let a debate change models midway:
    loading a 2 GB model moves free RAM across the starvation line, the router
    reorders its roster, and a real run then had the position's author attack
    its own position while a different model defended it.
    """
    if route is not None:
        model = getattr(route, _ROLE_FIELD.get(role, "chat"))
        ka = ROUTER.keep_alive_from(route)
    else:
        model = ROUTER.model_for(role)
        ka = ROUTER.keep_alive_for(role)
    opts = {
        "temperature": ROLE_TEMPERATURE.get(role, 0.7),
        "num_predict": ROLE_MAX_TOKENS.get(role, 600),
    }
    kwargs = {"model": model, "messages": messages, "options": opts}
    if ka:
        kwargs["keep_alive"] = ka
    if fmt is not None:
        kwargs["format"] = fmt
    if logprobs:
        kwargs["logprobs"] = True
        kwargs["top_logprobs"] = 5

    t0 = time.time()
    try:
        resp = ollama.chat(**kwargs)
        return (resp.message.content or ""), model, time.time() - t0, \
            getattr(resp, "logprobs", None), None
    except Exception as e:
        return f"[{role} unavailable: {e}]", model, time.time() - t0, None, str(e)


def _call(role: str, messages: list, route=None) -> tuple[str, str, float]:
    """Run one role's turn. Returns (text, model_used, seconds)."""
    text, model, secs, _, _ = _call_full(role, messages, route=route)
    return text.strip(), model, secs


# ── Parsing ──────────────────────────────────────────────────────────────────

_OBJ_RE = re.compile(r"^\s*[\-\*•]?\s*\[?(CRITICAL|MAJOR|MINOR)\]?\s*[:\-–]?\s*(.+)$",
                     re.IGNORECASE)
_RESP_RE = re.compile(r"^\s*[\-\*•]?\s*\[?(CONCEDE|CONCEDED|REBUT|REBUTTED)\]?\s*"
                      r"[:\-–]?\s*(\d+)?\s*[\-–—:.]?\s*(.*)$", re.IGNORECASE)

# Small models sometimes echo a prompt's placeholder instead of filling it in.
# Recording "what you are changing and why" as a rationale would be worse than
# recording nothing, so those get dropped.
_PLACEHOLDER_RE = re.compile(
    r"^(what (you|i) (are|am) changing and why"
    r"|why the objection does not hold.*"
    r"|the fault,? stated in one sentence"
    r"|your (fix|reason)"
    r"|<[^>]*>"
    r"|\.\.\.|…)$", re.IGNORECASE)


def parse_objections(text: str) -> list:
    """Pull tagged objections out of the adversary's reply, tolerating the
    formatting drift small models produce."""
    found, seen = [], set()
    for line in text.splitlines():
        m = _OBJ_RE.match(line)
        if not m:
            continue
        sev = m.group(1).upper()
        body = m.group(2).strip(" .*-–—")
        if len(body) < 12 or _PLACEHOLDER_RE.match(body.strip()):
            continue
        key = body.lower()[:60]
        if key in seen:
            continue
        seen.add(key)
        found.append(Objection(severity=sev, text=body))

    if not found:
        # The adversary ignored the format. Salvage its substance rather than
        # discarding a whole round: treat non-trivial sentences as MAJOR.
        for line in text.splitlines():
            s = line.strip(" .*-–—0123456789)")
            s = re.sub(r"^\[?(CRITICAL|MAJOR|MINOR)\]?\s*[:\-–]?\s*", "", s,
                       flags=re.IGNORECASE).strip()
            if _PLACEHOLDER_RE.match(s):
                continue
            if len(s) > 30 and not s.lower().startswith(("the plan", "overall", "in summary")):
                found.append(Objection(severity="MAJOR", text=s))
            if len(found) >= 3:
                break
    return found[:5]


def apply_defence(objections: list, defence: str) -> str:
    """Attach the proposer's concede/rebut verdicts to each objection and
    return the revised-plan portion of the reply."""
    lines = defence.splitlines()
    revised_from = len(lines)

    for i, line in enumerate(lines):
        if re.match(r"^\s*REVISED", line, re.IGNORECASE):
            revised_from = min(revised_from, i)
        m = _RESP_RE.match(line)
        if not m:
            continue
        verb = m.group(1).upper()
        verdict = "conceded" if verb.startswith("CONCEDE") else "rebutted"
        idx = int(m.group(2)) - 1 if m.group(2) and m.group(2).isdigit() else None
        body = (m.group(3) or "").strip(" .*-–—")
        if _PLACEHOLDER_RE.match(body.strip()):
            body = ""

        target = None
        if idx is not None and 0 <= idx < len(objections):
            target = objections[idx]
        else:
            # No usable number — attach to the first still-open objection.
            target = next((o for o in objections if o.verdict == "open"), None)
        if target is not None and target.verdict == "open":
            target.verdict = verdict
            target.response = body

    revised = "\n".join(lines[revised_from:]).strip()
    return revised or defence.strip()


def _new_serious(objections: list, previous_texts: set) -> list:
    """Objections at CRITICAL/MAJOR that were not raised in an earlier round."""
    out = []
    for o in objections:
        if o.severity not in SERIOUS:
            continue
        key = o.text.lower()[:60]
        if key not in previous_texts:
            out.append(o)
    return out


# ── Structured turns ─────────────────────────────────────────────────────────

def run_challenge(base_sys: str, context: str, prompt: str, structured: bool,
                  stats: dict, route=None):
    """The adversary's turn. Returns (objections, display_text, model, seconds).

    Structured mode asks for schema-constrained JSON naming each objection's
    target claim. If that yields nothing usable, the turn is re-run on the
    text prompt rather than salvaging JSON syntax as prose objections.
    """
    ctx = f"\n\n{context}" if context else ""
    spent = 0.0
    if structured:
        raw, model, secs, _, err = _call_full(
            "adversary",
            [{"role": "system", "content": base_sys + _JSON_OBJECTIONS + ctx},
             {"role": "user", "content": prompt}],
            fmt=CP.OBJECTION_SCHEMA, route=route)
        spent += secs
        items = None if err else CP.parse_structured_objections(raw)
        if items:
            stats["adversary_ok"] = stats.get("adversary_ok", 0) + 1
            objs = [Objection(severity=i["severity"], text=i["text"], target=i["target"])
                    for i in items]
            text = "\n".join(f"[{o.severity}] {o.text}"
                             + (f"  (claim {o.target})" if o.target else "")
                             for o in objs)
            return objs, text, model, spent
        stats["adversary_fallback"] = stats.get("adversary_fallback", 0) + 1
    text, model, secs = _call("adversary",
                              [{"role": "system", "content": base_sys + ctx},
                               {"role": "user", "content": prompt}],
                              route=route)
    return parse_objections(text), text, model, spent + secs


def apply_structured_defence(objections: list, parsed: dict, stance: str):
    """Record one verdict per numbered objection. Returns (display, revised).

    The revised position is re-rendered in the same sections the text path
    produces, so the arbiter and the claim splitter read either path alike.
    """
    lines = []
    for n, verb, reason in parsed["responses"]:
        if not 1 <= n <= len(objections):
            continue
        o = objections[n - 1]
        if o.verdict == "open":
            o.verdict = "conceded" if verb == "CONCEDE" else "rebutted"
            o.response = "" if _PLACEHOLDER_RE.match(reason) else reason
        lines.append(f"[{verb}] {n} — {reason}")

    pos = parsed["revised_position"]
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(parsed["revised_reasoning"], 1))
    still = parsed["still_cannot_defend"]
    revised = ""
    if pos:
        if stance == "claim":
            revised = (f"STRONGEST FORM OF THE POSITION: {pos}"
                       + (f"\nREASONING:\n{steps}" if steps else "")
                       + (f"\nWHAT IT STILL CANNOT ANSWER: {still}" if still else ""))
        else:
            revised = (f"REVISED POSITION: {pos}"
                       + (f"\nREVISED REASONING:\n{steps}" if steps else "")
                       + (f"\nWHAT I STILL CANNOT DEFEND: {still}" if still else ""))
    display = "\n".join(lines) + (f"\n\n{revised}" if revised else "")
    return display, revised


# ── Robustness scoring ───────────────────────────────────────────────────────

def score_robustness(delib: Deliberation) -> tuple[float, str]:
    """
    0–100. Rewards a plan that survived real scrutiny; penalises unresolved
    critical faults. A plan nobody attacked is *not* robust — it is untested,
    so a debate that produced no objections is capped rather than perfect.
    """
    objs = delib.all_objections()
    if not objs:
        return 55.0, "LOW"          # untested, not validated

    weighted_total = sum(SEVERITY_WEIGHT[o.severity] for o in objs)
    resolved = sum(SEVERITY_WEIGHT[o.severity] for o in objs if o.resolved)
    critical = [o for o in objs if o.severity == "CRITICAL"]
    unresolved_critical = sum(1 for o in critical if not o.resolved)

    base = 100.0 * (resolved / weighted_total)

    # Scrutiny bonus: surviving more rounds of attack means more.
    base += min(8.0, 4.0 * (delib.rounds_run - 1))

    # Early convergence — the adversary ran out of new serious faults.
    if delib.converged:
        base += 5.0

    # Unresolved critical faults dominate everything else.
    base -= 22.0 * unresolved_critical

    # Repair debt: a plan that needed several critical fixes is less
    # trustworthy than one that needed none, even after every fix lands. The
    # fixes are the proposer's own assertion, and a proposal that was that
    # wrong that many times probably still hides a fault nobody found.
    base -= min(25.0, 5.0 * len(critical))

    # A debate between one model wearing two hats is weaker evidence.
    if delib.route is not None and not getattr(delib.route, "diverse", False):
        base -= 6.0

    # Talking a fault away is not the same as fixing it. A defence that rebuts
    # everything and concedes nothing changed the position not at all, so
    # "resolved" here means only that the defender disagreed — which small
    # models do far too readily. Blanket rebuttal is the mirror image of
    # blanket concession, and neither is evidence of a strong position.
    conceded = sum(1 for o in objs if o.verdict == "conceded")
    rebutted = sum(1 for o in objs if o.verdict == "rebutted")
    blanket_rebuttal = rebutted >= 3 and conceded == 0
    if blanket_rebuttal:
        base -= 10.0

    score = max(0.0, min(100.0, base))

    # Ceilings, so the bonuses can never wash out a serious fault. A plan that
    # had a CRITICAL objection raised against it must not read as near-perfect
    # just because the proposer agreed to fix it.
    if critical:
        score = min(score, 90.0 - 4.0 * len(critical))
    if unresolved_critical:
        score = min(score, 45.0)
    # A CRITICAL fault that was argued away rather than fixed leaves the
    # position exactly as it started. Treat that as untested, not validated.
    if critical and conceded == 0:
        score = min(score, 70.0)
    score = max(0.0, score)

    confidence = "HIGH" if score >= 75 and not unresolved_critical else \
                 "MODERATE" if score >= 50 else "LOW"
    return score, confidence


_CONF_RE = re.compile(r"CONFIDENCE\s*[:\-]\s*(HIGH|MODERATE|MEDIUM|LOW)", re.IGNORECASE)


def _extract_residual(text: str) -> list:
    out = []
    capture = False
    for line in text.splitlines():
        if re.match(r"^\s*UNRESOLVED", line, re.IGNORECASE):
            capture = True
            rest = line.split(":", 1)
            if len(rest) > 1 and rest[1].strip():
                out.append(rest[1].strip())
            continue
        if capture:
            if re.match(r"^\s*(CONFIDENCE|VERDICT|WATCH FOR|DO THIS)", line, re.IGNORECASE):
                break
            s = line.strip(" -*•")
            if s:
                out.append(s)
    return out[:5]


# ── The engine ───────────────────────────────────────────────────────────────

class DiogenesEngine:
    """
    Runs the full POSITION → CHALLENGE → DEFEND → ARBITRATE cycle.

    `on_event(stage)` is called after every stage completes, so a UI can render
    the debate as it happens instead of waiting for the verdict.
    """

    def __init__(self, memory=None):
        self.memory = memory
        self._cal = None

    def _calibrator(self):
        if self._cal is None:
            self._cal = CP.Calibrator()
        return self._cal

    # ── Context assembly ─────────────────────────────────────────────────────

    def _context(self, query: str) -> str:
        bits = []
        if self.memory is not None:
            facts = self.memory.get_relevant_facts(query, n=3)
            if facts:
                bits.append(f"Known about {USER_NAME}:\n"
                            + "\n".join(f"- {f}" for f in facts))
        return "\n\n".join(bits)

    # ── Public entry point ───────────────────────────────────────────────────

    def deliberate(self, query: str, history: list | None = None,
                   on_event=None, rounds: int | None = None,
                   stance: str | None = None) -> Deliberation:
        t_start = time.time()
        route = ROUTER.evaluate(force=True)
        delib = Deliberation(query=query, route=route)
        rounds = rounds or DEBATE_ROUNDS
        stance = stance or detect_stance(query)
        delib.stance = stance

        def emit(stage: Stage):
            delib.stages.append(stage)
            if on_event:
                try:
                    on_event(stage)
                except Exception:
                    pass          # a broken UI callback must not kill a debate

        emit(Stage(kind="note", role="system", model="—",
                   text=f"Routing: {route.summary()}"
                        + ("\n" + "\n".join(route.notes) if route.notes else "")))

        context = self._context(query)
        hist = (history or [])[-4:]

        flags = {"probes": config.COUPLING_PROBES,
                 "token_unc": config.COUPLING_TOKEN_UNC,
                 "steer": config.COUPLING_STEER,
                 "structured": config.COUPLING_STRUCTURED,
                 "embed": config.COUPLING_EMBED}
        coupled = any(flags.values())
        cp = delib.coupling
        stats = {}
        if coupled:
            cp.update({"flags": flags, "structured": stats,
                       "novelty_by_round": [], "notes": []})
        models = ([route.proposer] if route.adversary == route.proposer
                  else [route.proposer, route.adversary])

        # ── 1. POSITION ──────────────────────────────────────────────────────
        # Either the user staked one, or the proposer generates one to test.
        proposer_lp = None
        if stance == "claim":
            proposal = raw_position = query.strip()
            emit(Stage(kind="propose", role="user", model="—",
                       text=proposal, round=1, seconds=0.0))
        else:
            sys_p = _PROPOSER_SYS + (f"\n\n{context}" if context else "")
            msgs = [{"role": "system", "content": sys_p}] + hist + \
                   [{"role": "user", "content": query}]
            raw_position, model, secs, proposer_lp, _ = _call_full(
                "proposer", msgs, logprobs=flags["token_unc"], route=route)
            proposal = raw_position.strip()
            emit(Stage(kind="propose", role="proposer", model=model,
                       text=proposal, round=1, seconds=secs))

        current_plan = proposal
        seen_serious: set = set()
        novelty = CP.NoveltyIndex() if flags["embed"] else None
        indexed: list = []       # objections in the order the novelty index holds them
        repeat_of: dict = {}     # id(objection) -> the earlier objection it repeats

        # ── Signals from below the text, on the opening position ─────────────
        # Offsets come from the unstripped text, because that is what the
        # token logprobs index into.
        claims = CP.split_claims(raw_position) if coupled else []
        if flags["token_unc"] and proposer_lp:
            CP.token_uncertainty(claims, proposer_lp)
        if flags["probes"] and claims:
            cal = self._calibrator()
            if any(cal.cached(m) is None for m in models):
                emit(Stage(kind="note", role="system", model="—", text=(
                    "Calibrating belief probes against 16 anchor statements — "
                    "once per model, then cached.")))
            t_probe = time.time()
            report = CP.probe_claims(
                claims, models, context=query if stance != "claim" else "",
                calibrator=cal, keep_alive=ROUTER.keep_alive_from(route))
            cp["calibration"] = {m: report[m]["calibration"] for m in report}
            emit(Stage(kind="probe", role="system", model=" + ".join(models),
                       text=CP.render_probes(claims, models), round=1,
                       seconds=time.time() - t_probe,
                       data={"claims": [c.to_dict() for c in claims],
                             "calibration": cp["calibration"]}))
            if not route.diverse:
                cp["notes"].append("Same weights on both sides, so cross-family "
                                   "disagreement cannot be measured in this debate.")

        # ── 2..N. CHALLENGE / DEFEND — the Interactive Critique Kernel ───────
        for rnd in range(1, rounds + 1):
            if stance == "claim":
                challenge_prompt = (
                    f"{USER_NAME} ASSERTS THE FOLLOWING (round {rnd}). "
                    f"This is their own position, not a draft you wrote:\n"
                    f"{current_plan}")
            else:
                challenge_prompt = (
                    f"QUESTION FROM THE USER:\n{query}\n\n"
                    f"POSITION UNDER REVIEW (round {rnd}):\n{current_plan}")
            if rnd > 1:
                challenge_prompt += (
                    "\n\nThis has already been revised once. Do not repeat "
                    "objections that have already been addressed — find what is "
                    "still wrong, or what the revision itself broke.")

            # Numbered claims give objections a target. Signals are attached
            # to round 1 only: later positions are the defender's revision,
            # which has no probes or token distributions of its own.
            round_claims = claims if rnd == 1 else (
                CP.split_claims(current_plan) if coupled else [])
            steer = (CP.steering_block(claims, route.proposer, route.adversary,
                                       route.diverse)
                     if flags["steer"] and rnd == 1 and claims else "")
            if round_claims and (flags["structured"] or steer):
                challenge_prompt += ("\n\nCLAIMS UNDER REVIEW (numbered):\n"
                                     + CP.numbered(round_claims))
            if steer:
                challenge_prompt += "\n\n" + steer
                cp["steering"] = steer

            objections, critique, amodel, asecs = run_challenge(
                _ADVERSARY_SYS, context, challenge_prompt,
                flags["structured"], stats, route=route)
            for o in objections:
                if 1 <= o.target <= len(round_claims):
                    o.target_text = round_claims[o.target - 1].text
                else:
                    o.target = 0

            if novelty is not None:
                sims = novelty.similarity([o.text for o in objections])
                if sims is None:
                    msg = (f"Embedding novelty unavailable ({novelty.error}); "
                           "falling back to prefix matching.")
                    cp["notes"].append(msg)
                    emit(Stage(kind="note", role="system", model="—", text=msg))
                    novelty = None
                else:
                    for o, s, j in zip(objections, sims, novelty.nearest):
                        o.novelty = round(1.0 - s, 3)
                        if j >= 0 and s >= novelty.threshold:
                            repeat_of[id(o)] = indexed[j]
                    indexed.extend(objections)

            emit(Stage(kind="challenge", role="adversary", model=amodel,
                       text=critique, round=rnd, seconds=asecs,
                       objections=objections))

            if novelty is not None:
                fresh = [o for o in objections if o.severity in SERIOUS
                         and o.novelty is not None
                         and (1.0 - o.novelty) < novelty.threshold]
            else:
                fresh = _new_serious(objections, seen_serious)
            for o in objections:
                seen_serious.add(o.text.lower()[:60])
            if coupled:
                serious = [o for o in objections if o.severity in SERIOUS]
                vals = [o.novelty for o in serious if o.novelty is not None]
                cp["novelty_by_round"].append({
                    "round": rnd, "serious": len(serious), "new_serious": len(fresh),
                    "mean_novelty": round(sum(vals) / len(vals), 3) if vals else None,
                    "method": "embedding" if novelty is not None else "prefix"})

            if EARLY_CONVERGENCE and rnd > 1 and not fresh:
                # The loop stops before this round is defended. An objection
                # judged a repeat carries the resolution its earlier form got;
                # left open, it would be scored as a new unresolved fault, and
                # a better repeat detector would lower robustness merely by
                # ending debates sooner.
                for o in objections:
                    earlier = repeat_of.get(id(o))
                    if o.verdict == "open" and earlier is not None and earlier.resolved:
                        o.verdict = earlier.verdict
                        o.response = ("same fault as an earlier objection"
                                      + (f": {earlier.response}" if earlier.response else ""))
                delib.converged = True
                delib.rounds_run = rnd
                emit(Stage(kind="note", role="system", model="—", round=rnd,
                           text="Converged: the adversary found no new critical "
                                "or major faults in this round."))
                break

            numbered = "\n".join(
                f"{i+1}. [{o.severity}] {o.text}" for i, o in enumerate(objections))
            if stance == "claim":
                defend_prompt = (
                    f"{USER_NAME}'S POSITION:\n{current_plan}\n\n"
                    f"OBJECTIONS RAISED AGAINST IT:\n{numbered}\n\n"
                    "Defend it as strongly as it can honestly be defended.")
                base_d = _STEELMAN_SYS
            else:
                defend_prompt = (
                    f"QUESTION FROM THE USER:\n{query}\n\n"
                    f"YOUR CURRENT POSITION:\n{current_plan}\n\n"
                    f"OBJECTIONS RAISED AGAINST IT:\n{numbered}")
                base_d = _DEFENDER_SYS

            ctx = f"\n\n{context}" if context else ""
            parsed, dsecs = None, 0.0
            if flags["structured"]:
                override = _JSON_STEELMAN if stance == "claim" else _JSON_DEFENCE
                raw, dmodel, dsecs, _, err = _call_full(
                    "defender",
                    [{"role": "system", "content": base_d + override + ctx},
                     {"role": "user", "content": defend_prompt}],
                    fmt=CP.DEFENCE_SCHEMA, route=route)
                parsed = None if err else CP.parse_structured_defence(raw)
                key = "defence_ok" if parsed else "defence_fallback"
                stats[key] = stats.get(key, 0) + 1
            if parsed:
                defence, revised = apply_structured_defence(objections, parsed, stance)
            else:
                defence, dmodel, more = _call(
                    "defender",
                    [{"role": "system", "content": base_d + ctx},
                     {"role": "user", "content": defend_prompt}],
                    route=route)
                dsecs += more
                revised = apply_defence(objections, defence)
            current_plan = revised or current_plan
            emit(Stage(kind="defend", role="proposer", model=dmodel,
                       text=defence, round=rnd, seconds=dsecs,
                       objections=objections))

            delib.rounds_run = rnd

        # ── 3. ARBITRATE ─────────────────────────────────────────────────────
        all_objs = delib.all_objections()
        ledger = "\n".join(
            f"- [{o.severity}] {o.text}\n    → {o.verdict.upper()}"
            + (f": {o.response}" if o.response else "")
            for o in all_objs) or "- (no objections were raised)"

        origin = (f"{USER_NAME}'S OWN POSITION" if stance == "claim"
                  else "POSITION PROPOSED IN ANSWER TO THE QUESTION")
        probed = [c for c in claims if c.beliefs]
        probe_block = (CP.render_probes(probed, models) + "\n\n") if probed else ""
        arb_prompt = (
            f"QUESTION OR CLAIM FROM THE USER:\n{query}\n\n"
            f"{origin}:\n{proposal}\n\n"
            f"{probe_block}"
            f"OBJECTION LEDGER:\n{ledger}\n\n"
            f"AFTER {delib.rounds_run} ROUND(S) OF CRITIQUE:\n{current_plan}\n\n"
            f"Deliver the verdict.")

        sys_arb = _ARBITER_SYS + (f"\n\n{context}" if context else "")
        verdict, vmodel, vsecs = _call(
            "arbiter",
            [{"role": "system", "content": sys_arb},
             {"role": "user", "content": arb_prompt}],
            route=route)
        emit(Stage(kind="arbitrate", role="arbiter", model=vmodel,
                   text=verdict, seconds=vsecs, round=delib.rounds_run))

        # ── Scoring ──────────────────────────────────────────────────────────
        delib.answer = verdict.strip() or current_plan.strip()
        delib.elapsed = time.time() - t_start
        delib.robustness, computed_conf = score_robustness(delib)

        stated = _CONF_RE.search(verdict)
        if stated:
            said = stated.group(1).upper().replace("MEDIUM", "MODERATE")
            # The arbiter never gets to claim more confidence than the evidence
            # supports — an unresolved CRITICAL caps it regardless.
            order = {"LOW": 0, "MODERATE": 1, "HIGH": 2}
            delib.confidence = said if order[said] <= order[computed_conf] else computed_conf
        else:
            delib.confidence = computed_conf

        delib.residual = _extract_residual(verdict) or [
            o.text for o in all_objs if not o.resolved][:3]

        if coupled:
            self._summarise_coupling(delib, claims, route)
        return delib

    @staticmethod
    def _summarise_coupling(delib: Deliberation, claims: list, route) -> None:
        """Condense the sub-surface evidence, and keep one row per round-1
        objection that named a probed claim — the rows the concession test
        needs (does a low-commitment or disputed claim get conceded more?)."""
        cp = delib.coupling
        gaps, flips = [], 0
        if route.diverse:
            for c in claims:
                g = CP.disagreement(c, route.proposer, route.adversary)
                if g is None:
                    continue
                gaps.append(g)
                pa, pb = c.beliefs[route.proposer].p, c.beliefs[route.adversary].p
                flips += (pa - 0.5) * (pb - 0.5) < 0

        by_idx = {c.idx: c for c in claims}
        rows = []
        for s in delib.stages:
            if s.kind != "challenge" or s.round != 1:
                continue
            for o in s.objections:
                c = by_idx.get(o.target)
                if c is None:
                    continue
                own = c.beliefs.get(route.adversary)
                rows.append({
                    "severity": o.severity, "verdict": o.verdict, "target": o.target,
                    "uncertainty": c.uncertainty,
                    "gap": CP.disagreement(c, route.proposer, route.adversary)
                           if route.diverse else None,
                    "adversary_p": own.p if own and own.valid else None})

        objs = delib.all_objections()
        st = cp.get("structured", {})
        cp["claims"] = [c.to_dict() for c in claims]
        cp["targets"] = rows
        cp["summary"] = {
            "claims": len(claims),
            "probe_gap_mean": round(sum(gaps) / len(gaps), 3) if gaps else None,
            "probe_gap_max": round(max(gaps), 3) if gaps else None,
            "probe_flips": flips if gaps else None,
            "targeted": sum(1 for o in objs if o.target),
            "structured_fallbacks": st.get("adversary_fallback", 0)
                                    + st.get("defence_fallback", 0),
            "steered": bool(cp.get("steering")),
        }

    # ── Single-model fast path (no debate) ───────────────────────────────────

    def quick(self, messages: list, tools=None):
        """Plain single-model call used by the non-adversarial path."""
        model = ROUTER.model_for("chat")
        kwargs = {
            "model": model,
            "messages": messages,
            "options": {"temperature": ROLE_TEMPERATURE["chat"],
                        "num_predict": ROLE_MAX_TOKENS["chat"]},
        }
        if tools:
            kwargs["tools"] = tools
        return ollama.chat(**kwargs), model


CHAT_SYSTEM_PROMPT = _CHAT_SYS

# Back-compat: the module and class were called "adversarial"/
# "AdversarialEngine" before the engine was split out of survival mode.
AdversarialEngine = DiogenesEngine
