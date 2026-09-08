# ─────────────────────────────────────────────
#  brain.py  –  Mode dispatcher
#
#  Three products, one engine, one model router:
#
#    assistant  MAVERICK proper. Answers, runs tools, remembers. Fast.
#    diogenes   Attacks a claim or plan until it breaks or holds.
#    survival   Crisis guidance grounded in a real position on the map.
#
#  The mode is chosen by the user, not guessed. An earlier version triaged
#  every query and escalated the high-stakes ones into a debate, which meant
#  someone asking an urgent survival question waited five minutes for two
#  models to argue about it. Splitting them is the whole point of this design:
#  survival guidance is fast because it is grounded rather than debated, and
#  Diogenes is slow because being slow is what it is for.
# ─────────────────────────────────────────────

import json
import re
import time

import metrics
import survival
from config import (
    CONVERSATION_WINDOW, DEFAULT_MODE, MODES, USER_NAME,
)
from diogenes import (
    CHAT_SYSTEM_PROMPT, Deliberation, DiogenesEngine, Stage, detect_stance,
)
from memory import MaverickMemory
from model_router import ROUTER
from skills import SKILL_MAP, TOOL_DEFINITIONS, execute_skill

# Names the salvage parser is willing to accept, including the two memory
# tools that brain handles itself rather than dispatching to SKILL_MAP.
SKILL_NAMES = set(SKILL_MAP) | {"remember_fact", "recall_facts"}

# Tools whose return value is already a finished answer for the user. Anything
# not listed here returns raw material the model still has to interpret (a file
# listing, a search result), so those get the usual follow-up call.
SELF_CONTAINED_TOOLS = {
    "get_current_time", "get_current_date", "calculate", "get_system_info",
    "remember_fact", "recall_facts", "open_application", "get_model_status",
    "assess_survival_priority", "survival_protocol",
    # Code tools included deliberately. A numbered file listing or a grep
    # result is already the answer, and a 3B model asked to restate one
    # reliably drops lines, renumbers them, or invents a path. The raw output
    # goes to the user; it also lands in history, so a follow-up "explain
    # that" still has the content to work from.
    "read_file", "find_files", "grep", "list_dir", "project_overview",
    "edit_file", "write_file", "run_command", "restore_backup",
}


class _FakeCall:
    """Adapter so a salvaged JSON tool call walks like an Ollama one."""

    class _Fn:
        def __init__(self, name, arguments):
            self.name = name
            self.arguments = arguments

    def __init__(self, name, arguments):
        self.function = self._Fn(name, arguments)


def _salvage_tool_calls(text: str) -> list:
    """Recover tool calls a small model wrote into the message body as JSON.

    llama3.2:3b emits things like
        {"name":"open_application","parameters\\":{\\"app_name":"settings"}}
    — note the stray backslashes — instead of using the tool-call channel.
    Left unhandled the request just evaporates, so accept the drift.
    """
    if not text or "{" not in text or '"name"' not in text:
        return []

    cleaned = text.replace('\\"', '"').replace("\\", "")
    out = []
    for blob in re.findall(r"\{.*?\}\s*\}|\{[^{}]*\}", cleaned, re.S):
        try:
            obj = json.loads(blob)
        except Exception:
            continue
        name = obj.get("name") or obj.get("tool") or obj.get("function")
        if not isinstance(name, str) or name not in SKILL_NAMES:
            continue
        args = obj.get("parameters") or obj.get("arguments") or obj.get("args") or {}
        if not isinstance(args, dict):
            args = {}
        out.append(_FakeCall(name, args))
    return out[:3]


# "Remember X" is an unambiguous instruction, and letting a 3B model decide
# whether to honour it does not work: asked to remember a dark-mode preference
# it reached for open_application("settings") instead, and the preference was
# lost without anyone noticing. Storing and recalling are handled here, before
# the model is consulted at all.
_REMEMBER_RE = re.compile(
    r"^\s*(?:please\s+)?(?:remember|note|store|save|memorise|memorize|"
    r"keep in mind|don'?t forget)\b[\s:,]*(?:that\s+|this[\s:,]+)?(?P<fact>.+)$",
    re.I | re.S)

_RECALL_RE = re.compile(
    r"^\s*(?:what\s+(?:do|can)\s+you\s+(?:know|remember|recall)|"
    r"what\s+have\s+you\s+(?:stored|saved|remembered)|"
    r"tell\s+me\s+what\s+you\s+(?:know|remember)|"
    r"recall|do\s+you\s+remember|what\s+do\s+you\s+have)\b"
    r"[\s:,]*(?:about\s+)?(?P<topic>.*)$", re.I | re.S)


# Direct file commands. Same reasoning as the memory intents: these are
# unambiguous instructions, and routing them through a 3B model's tool choice
# turns "read config.py" into a coin flip.
_CODE_CMDS = {
    "/read":     ("read_file",        1),
    "/cat":      ("read_file",        1),
    "/find":     ("find_files",       1),
    "/grep":     ("grep",             1),
    "/search":   ("grep",             1),
    "/ls":       ("list_dir",         1),
    "/tree":     ("project_overview", 0),
    "/project":  ("project_overview", 0),
    "/backups":  ("restore_backup",   1),
    "/sh":       ("run_command",      1),
    "/coverage": ("map_coverage",     0),
    "/metrics":  ("session_metrics",  0),
    "/stats":    ("session_metrics",  0),
    "/complexity": ("complexity",     0),
    "/pin":      ("pin_model",        1),
    "/unpin":    ("unpin_model",      0),
    "/map":      ("map_coverage",     0),
}


def _code_intent(text: str):
    """Returns (tool_name, args) for a slash file command, else None."""
    t = (text or "").strip()
    if not t.startswith("/"):
        return None
    head, _, rest = t.partition(" ")
    entry = _CODE_CMDS.get(head.lower())
    if entry is None:
        return None
    tool, arity = entry
    rest = rest.strip()

    if arity == 0:
        return tool, {}
    if tool == "read_file":
        # "/read app.py 100 140" reads a line range.
        parts = rest.split()
        args = {"path": parts[0] if parts else ""}
        if len(parts) >= 2 and parts[1].isdigit():
            args["start_line"] = int(parts[1])
        if len(parts) >= 3 and parts[2].isdigit():
            args["end_line"] = int(parts[2])
        return tool, args
    if tool == "grep":
        # "/grep <pattern> [file_glob]" — the glob is optional and trailing.
        parts = rest.rsplit(" ", 1)
        if len(parts) == 2 and ("*" in parts[1] or parts[1].startswith(".")):
            return tool, {"pattern": parts[0], "file_glob": parts[1]}
        return tool, {"pattern": rest}
    if tool == "find_files":
        return tool, {"pattern": rest or "*"}
    if tool == "list_dir":
        return tool, {"path": rest or "."}
    if tool == "restore_backup":
        return tool, {"name": rest}
    if tool == "pin_model":
        return tool, {"model": rest}
    return tool, {"command": rest}



# "I can see the fort 2 km southwest" / "I am near Katpadi" — a lost user's
# only way to give a position. Handled here so it always lands, and so the
# estimate is stored with its uncertainty rather than as a hard fix.
_NEAR_RE = re.compile(
    r"\b(?:i(?:'m| am)?\s+)?(?:somewhere\s+)?near\s+(?P<place>[A-Za-z][\w' .-]{2,40})",
    re.I)


def _locate_intent(text, position):
    """Try to establish a position from a description. Returns
    (Position, uncertainty_m, notes) or None if nothing usable was said."""
    near = position.as_tuple() if position else None

    sightings = survival.parse_sightings(text)
    if sightings:
        pos, unc, notes = survival.locate_by_sightings(sightings, near)
        if pos is not None:
            return pos, unc, notes

    m = _NEAR_RE.search(text or "")
    if m:
        place = m.group("place").strip(" ,.;:")
        pos, unc, notes = survival.locate_near(place, near)
        if pos is not None:
            return pos, unc, notes
    return None


def _memory_intent(text: str):
    """Returns ('save', fact) or ('recall', topic), or None."""
    t = (text or "").strip()
    if not t:
        return None

    m = _RECALL_RE.match(t)
    if m:
        topic = m.group("topic").strip(" ?.!,'\"")
        topic = re.sub(r"^(my|the|our)\s+", "", topic, flags=re.I)
        return ("recall", topic or "everything")

    m = _REMEMBER_RE.match(t)
    if m:
        fact = m.group("fact").strip(" ?.!,")
        # "remember to buy milk" is a reminder, not a durable fact about the
        # user; storing it as one pollutes future context.
        if fact and not fact.lower().startswith("to "):
            return ("save", fact)
    return None


# Per-message overrides, so the user can borrow a mode without switching.
_MODE_PREFIXES = {
    "/ask":       "assistant",
    "/maverick":  "assistant",
    "/diogenes":  "diogenes",
    "/debate":    "diogenes",
    "/challenge": "diogenes",
    "/survival":  "survival",
    "/sos":       "survival",
}


class MaverickBrain:
    def __init__(self, mode: str = DEFAULT_MODE):
        self.memory  = MaverickMemory()
        self.engine  = DiogenesEngine(memory=self.memory)
        self.history = {m: [] for m in MODES}
        self.mode    = mode if mode in MODES else DEFAULT_MODE
        self.last    = None            # last Deliberation, for the UI

    # ── Mode control ─────────────────────────────────────────────────────────

    def set_mode(self, mode: str) -> str:
        if mode in MODES:
            self.mode = mode
        return self.mode

    @property
    def mode_config(self) -> dict:
        return MODES[self.mode]

    def resolve(self, text: str) -> tuple[str, str]:
        """Apply any per-message mode prefix. Returns (mode, cleaned_text)."""
        low = text.strip().lower()
        for prefix, mode in _MODE_PREFIXES.items():
            if low == prefix or low.startswith(prefix + " ") or low.startswith(prefix + ":"):
                return mode, text.strip()[len(prefix):].strip(" :")
        return self.mode, text

    # ── Main entry point ─────────────────────────────────────────────────────

    def deliberate(self, user_input: str, on_event=None,
                   mode: str | None = None) -> Deliberation:
        """Always returns a Deliberation, whichever mode handled it."""
        chosen, text = self.resolve(user_input)
        if mode in MODES:
            chosen, text = mode, user_input
        if not text.strip():
            text = user_input

        if chosen == "diogenes":
            delib = self.engine.deliberate(text, history=self._recent(chosen),
                                           on_event=on_event)
        elif chosen == "survival":
            delib = self._survival(text, on_event=on_event)
        else:
            delib = self._assistant(text, on_event=on_event)

        delib.mode = chosen
        self._remember(chosen, user_input, delib.answer)
        metrics.TELEMETRY.record(delib)
        self.last = delib
        return delib

    def think(self, user_input: str) -> str:
        """Back-compatible string interface used by the CLI and web server."""
        return self.deliberate(user_input).answer

    # ── Survival: grounded, not debated ──────────────────────────────────────

    def _survival(self, user_input: str, on_event=None) -> Deliberation:
        t0 = time.time()
        delib = Deliberation(query=user_input, route=ROUTER.evaluate(),
                             escalated=False, mode="survival")

        def emit(stage):
            delib.stages.append(stage)
            if on_event:
                try:
                    on_event(stage)
                except Exception:
                    pass

        here = survival.POSITION.here

        # A lost user describing what they can see is giving a position, and
        # it should be used rather than met with "drop a pin".
        located = _locate_intent(user_input, here)
        if located is not None:
            pos, unc, notes = located
            here = survival.POSITION.set_here(
                pos.lon, pos.lat, pos.label, "estimate", unc)
            emit(Stage(kind="note", role="system", model="—",
                       text="position estimated: " + " ".join(notes)))

        context = survival.build_context(user_input, here)
        reasons = []
        if located is not None:
            reasons.append("position estimated from description")

        # A routing request is answered by the map, not by the model. The model
        # only gets to explain the route it was handed.
        intent = survival.route_intent(user_input)
        route_block = ""
        if intent:
            route, origin, dest, err = survival.resolve_route(intent, here)
            if err:
                emit(Stage(kind="note", role="system", model="—",
                           text=f"routing: {err}"))
                context += f"\n\nROUTE REQUEST FAILED: {err}"
                reasons.append("route request could not be resolved")
            else:
                context += "\n\n" + survival.route_context(route, origin, dest)
                context += ("\n\nThe route above is already computed and will be "
                            "shown to the user verbatim. Do not restate the "
                            "distances or street names. Give only the judgement "
                            "that goes around it: whether to travel at all, what "
                            "to carry or check first, and what would make you "
                            "turn back.")
                route_block = survival.render_route_answer(route, origin, dest)
                delib.route_result = route
                delib.route_origin = origin
                delib.route_dest = dest
                emit(Stage(kind="note", role="system", model="—",
                           text=("routing: " + (route.summary() if route.found
                                                else route.note))))
                reasons.append(f"routed to {dest.label or 'destination'}")

        reasons.append("position set" if here else "no position set")

        system = survival.SYSTEM_PROMPT + "\n\n" + context
        facts = self.memory.get_relevant_facts(user_input, n=2)
        if facts:
            system += (f"\n\nKnown about {USER_NAME}:\n"
                       + "\n".join(f"- {f}" for f in facts))

        messages = [{"role": "system", "content": system}]
        messages += self._recent("survival")
        messages.append({"role": "user", "content": user_input})

        try:
            response, model = self.engine.quick(messages)
            reply = (response.message.content or "").strip()
        except Exception as e:
            reply = (f"LLM error: {e}. Make sure Ollama is running "
                     f"(ollama serve).")
            model = "—"

        emit(Stage(kind="propose", role="proposer", model=model,
                   text=reply or "(no answer)", seconds=time.time() - t0))

        # The computed route leads. It is the part that is actually reliable.
        if route_block:
            reply = route_block + "\n\n" + reply if reply else route_block

        delib.answer     = reply or "I could not produce guidance for that."
        delib.elapsed    = time.time() - t0
        delib.confidence = "—"
        delib.reasons    = reasons
        return delib

    # ── Assistant: one model, with tools ─────────────────────────────────────

    def _assistant(self, user_input: str, on_event=None) -> Deliberation:
        t0 = time.time()
        delib = Deliberation(query=user_input, route=ROUTER.evaluate(),
                             escalated=False, mode="assistant")

        def emit(stage):
            delib.stages.append(stage)
            if on_event:
                try:
                    on_event(stage)
                except Exception:
                    pass

        # Explicit file commands run straight through, no model involved.
        code = _code_intent(user_input)
        if code:
            tool, args = code
            result = execute_skill(tool, args)
            emit(Stage(kind="note", role="system", model="—",
                       text=f"tool: {tool}({args})"))
            emit(Stage(kind="propose", role="proposer", model="—", text=result,
                       seconds=time.time() - t0))
            delib.answer     = result
            delib.elapsed    = time.time() - t0
            delib.confidence = "—"
            delib.reasons    = [tool]
            return delib

        # Memory operations are deterministic — never a model's judgement call.
        intent = _memory_intent(user_input)
        if intent:
            kind, payload = intent
            if kind == "save":
                answer = self.memory.save_fact(payload)
            else:
                answer = self.memory.recall_facts(payload)
            emit(Stage(kind="note", role="system", model="—",
                       text=f"memory: {kind}({payload!r})"))
            emit(Stage(kind="propose", role="proposer", model="—", text=answer,
                       seconds=time.time() - t0))
            delib.answer     = answer
            delib.elapsed    = time.time() - t0
            delib.confidence = "—"
            delib.reasons    = [f"memory {kind}"]
            return delib

        system = CHAT_SYSTEM_PROMPT
        facts = self.memory.get_relevant_facts(user_input, n=3)
        past  = self.memory.get_relevant_conversations(user_input, n=2)
        if facts:
            system += f"\n\nThings you know about {USER_NAME}:\n" + \
                      "\n".join(f"- {f}" for f in facts)
        if past:
            system += "\n\nRelevant past context:\n" + \
                      "\n".join(f"- {p}" for p in past)

        messages = [{"role": "system", "content": system}]
        messages += self._recent("assistant")
        messages.append({"role": "user", "content": user_input})

        try:
            response, model = self.engine.quick(messages, tools=TOOL_DEFINITIONS)
        except Exception as e:
            delib.answer = (f"LLM error: {e}. Make sure Ollama is running "
                            f"(ollama serve).")
            delib.elapsed = time.time() - t0
            return delib

        # ── Tool execution loop ──────────────────────────────────────────────
        calls = list(response.message.tool_calls or [])
        if not calls:
            # Small models regularly emit a tool call as raw JSON in the message
            # body instead of through the tool_calls field. Ignoring that means
            # the request silently does nothing, so parse it back out.
            calls = _salvage_tool_calls(response.message.content or "")

        if calls:
            messages.append(response.message)
            results = []
            for tc in calls:
                name = tc.function.name
                args = tc.function.arguments if isinstance(tc.function.arguments, dict) else {}

                if name == "remember_fact":
                    result = self.memory.save_fact(args.get("fact", ""))
                elif name == "recall_facts":
                    result = self.memory.recall_facts(args.get("query", ""))
                else:
                    result = execute_skill(name, args)

                results.append((name, str(result)))
                emit(Stage(kind="note", role="system", model=model,
                           text=f"tool: {name}({args})\n{str(result)[:400]}"))
                messages.append({"role": "tool", "content": str(result),
                                 "tool_name": name})

            # Most of these tools already return a finished sentence. Asking a
            # 3B model to restate "The current time is 02:48 PM" costs a second
            # round-trip and, in practice, loses the answer altogether — it
            # replies with pleasantries and drops the fact. So when every tool
            # that ran is self-contained, its output *is* the reply.
            if all(n in SELF_CONTAINED_TOOLS for n, _ in results):
                reply = "\n".join(r for _, r in results).strip()
                emit(Stage(kind="propose", role="proposer", model=model,
                           text=reply, seconds=time.time() - t0))
                delib.answer     = reply
                delib.elapsed    = time.time() - t0
                delib.confidence = "—"
                return delib

            try:
                response, model = self.engine.quick(messages)
            except Exception as e:
                delib.answer = f"LLM follow-up error: {e}"
                delib.elapsed = time.time() - t0
                return delib

        reply = (response.message.content or "").strip() or \
                "I'm not sure how to respond to that."

        emit(Stage(kind="propose", role="proposer", model=model, text=reply,
                   seconds=time.time() - t0))

        delib.answer     = reply
        delib.elapsed    = time.time() - t0
        delib.confidence = "—"
        delib.robustness = 0.0
        return delib

    # ── History, kept per mode ───────────────────────────────────────────────
    # A survival exchange has no business bleeding into a Diogenes debate, and
    # vice versa — they are different conversations with different stakes.

    def _recent(self, mode: str) -> list:
        return self.history.get(mode, [])[-(CONVERSATION_WINDOW * 2):]

    def _remember(self, mode: str, user_input: str, reply: str):
        hist = self.history.setdefault(mode, [])
        hist.append({"role": "user",      "content": user_input})
        hist.append({"role": "assistant", "content": reply})
        max_len = CONVERSATION_WINDOW * 2
        if len(hist) > max_len:
            self.history[mode] = hist[-max_len:]

    # ── Preview, for UIs that want to warn before a slow call ────────────────

    def preview(self, text: str) -> dict:
        mode, cleaned = self.resolve(text)
        info = {"mode": mode, "slow": mode == "diogenes"}
        if mode == "diogenes":
            info["stance"] = detect_stance(cleaned or text)
        if mode == "survival":
            here = survival.POSITION.here
            info["has_position"] = here is not None
            info["route"] = survival.route_intent(cleaned or text) is not None
        return info


# Back-compat alias for anything still importing the old name.
JarvisBrain = MaverickBrain
