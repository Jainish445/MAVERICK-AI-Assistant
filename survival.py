# ─────────────────────────────────────────────
#  survival.py  –  The Survival Guide
#
#  Crisis guidance grounded in two things a 3B model cannot supply on its own:
#    1. Doctrine — the rule of threes and a small verified knowledge base, so
#       the model recalls physiology instead of improvising it.
#    2. Position — where the user actually is, read off the offline map. Advice
#       that knows there is a stream 560 m south and a village 9.7 km east is a
#       different kind of answer from advice that does not.
#
#  Everything here is about staying alive. The argument engine that used to
#  share this module now lives in diogenes.py.
# ─────────────────────────────────────────────

import re
import threading
import time
from dataclasses import dataclass, field

import geo
from config import SURVIVAL_SURVEY_RADIUS_M, USER_NAME, MAX_ROUTE_KM

# Past this, a request is an inter-city journey rather than a walk.
MAX_LONG_TRIP_M = MAX_ROUTE_KM * 1000.0

# ── Rule of threes: the ordering that decides what matters first ─────────────
RULE_OF_THREES = [
    ("air",     "3 minutes",  "without breathable air / with severe bleeding"),
    ("shelter", "3 hours",    "in harsh weather without shelter (hypo/hyperthermia)"),
    ("water",   "3 days",     "without water"),
    ("food",    "3 weeks",    "without food"),
]

# ── Knowledge base ───────────────────────────────────────────────────────────
# Each entry: keywords that retrieve it, and doctrine text injected verbatim
# into the proposer's context. Kept terse — small models drown in long context.

KNOWLEDGE = {
    "priorities": {
        "keywords": ["lost", "stranded", "survive", "survival", "priority",
                     "what do i do", "wilderness", "stuck", "emergency"],
        "text": """SURVIVAL PRIORITY ORDER (STOP protocol):
Stop, Think, Observe, Plan — do not move until you have a plan.
1. Immediate life threats: severe bleeding, airway, drowning, fire, unstable structure.
2. Self-rescue vs stay-put: stay put if anyone knows your route or plan; move only
   if you have a known destination within reach and daylight to reach it.
3. Shelter and thermoregulation (kills in hours, before thirst does).
4. Signalling — three of anything (fires, whistles, flashes) is the distress signal.
5. Water.
6. Food (last; you have weeks).
Conserve energy and sweat. Sweat costs water and soaks insulation.""",
    },
    "water": {
        "keywords": ["water", "thirst", "dehydrat", "drink", "purif", "filter",
                     "boil", "stream", "well", "urine"],
        "text": """WATER:
- Boiling is the most reliable field method: rolling boil 1 minute (3 minutes above 2000 m).
- Chemical: unscented household bleach ~2 drops/litre of clear water, wait 30 min;
  double for cloudy water and pre-filter through cloth first.
- Filters remove protozoa and bacteria but NOT viruses; boiling or chemicals cover viruses.
- Never drink: seawater, urine, alcohol, or floodwater — all accelerate dehydration or poison.
- Clear flowing water above human habitation beats standing water. Rain and dew are safest.
- Ration sweat, not water. Drinking what you have beats dying with a full bottle.
- Signs of dehydration in order: thirst, dark urine, headache, dizziness, confusion.""",
    },
    "shelter": {
        "keywords": ["shelter", "cold", "hypothermia", "warm", "freezing", "snow",
                     "wind", "rain", "exposure", "night", "fire", "heat"],
        "text": """SHELTER AND HEAT:
- Insulate from the GROUND first — conduction steals more heat than air. 10 cm of
  leaves, boughs or pack material beneath you outperforms any blanket over you.
- Small enclosed space, wind-blocked, entrance away from prevailing wind.
- Stay dry. Wet clothing loses most of its insulation; cotton is dangerous when wet.
- Hypothermia signs, in order: shivering, clumsiness, slurred speech, confusion,
  then shivering STOPS (severe — a medical emergency). Handle severely hypothermic
  people gently; rough handling can trigger cardiac arrest.
- Rewarm with dry insulation, shared body heat, and warm sweet drinks if fully alert.
  No alcohol, no rubbing limbs, no direct high heat on frozen tissue.
- Heat illness: move to shade, remove excess clothing, wet the skin and fan.
  Heat stroke (confusion, hot skin, no sweating) is a life threat — cool aggressively
  and get emergency help.""",
    },
    "signal": {
        "keywords": ["signal", "rescue", "help", "found", "search", "whistle",
                     "mirror", "smoke", "flare", "sos"],
        "text": """SIGNALLING:
- Three of anything = distress (3 whistle blasts, 3 fires in a triangle, 3 flashes).
- A whistle carries far further than a voice and costs almost no energy.
- Ground-to-air: large, high-contrast, geometric shapes in open ground. V = assistance
  required, X = medical help required.
- Signal mirror is the highest-range daytime device; aim through a V of your fingers.
- Keep a signal ready to trigger rather than burning it continuously.
- Preserve phone battery: airplane mode, power on periodically to try for a signal;
  SMS gets through on weak signal when calls will not.""",
    },
    "bleeding": {
        "keywords": ["bleed", "blood", "wound", "cut", "laceration", "tourniquet",
                     "artery", "stab", "gash"],
        "text": """SEVERE BLEEDING (minutes matter):
1. Direct firm pressure on the wound with the heaviest cloth available. Do not lift
   to check; add layers on top.
2. If pressure fails on a limb: tourniquet 5–7 cm above the wound, NOT over a joint.
   Tighten until bleeding stops. Note the time. Do not loosen it.
3. Packing a deep wound with cloth plus sustained pressure works where a tourniquet
   cannot go (groin, armpit, neck).
4. Keep the person warm and lying down; blood loss plus cold is a lethal pair.
5. Get professional help en route as early as possible.""",
    },
    "medical": {
        "keywords": ["injury", "injured", "broken", "fracture", "burn", "snake",
                     "bite", "sprain", "unconscious", "cpr", "choking", "shock",
                     "poison", "allerg"],
        "text": """FIELD MEDICAL NOTES:
- Unresponsive and not breathing normally: start chest compressions, 100–120/min,
  and send someone for help / an AED immediately.
- Fractures: immobilise as found, splint including the joints above and below,
  check circulation past the splint before and after.
- Burns: cool running water 20 minutes, no ice, no butter or ointments, cover loosely.
  Do not remove anything stuck to the burn.
- Snakebite: keep the limb still and BELOW heart level, remove rings and watches,
  get to antivenom fast. No cutting, no suction, no tourniquet, no ice.
- Shock: lie flat, keep warm, nothing by mouth, monitor breathing.
- These are stabilisation measures, not substitutes for professional care.""",
    },
    "navigation": {
        "keywords": ["lost", "direction", "navigate", "compass", "north", "map",
                     "trail", "route", "walk out", "downhill"],
        "text": """NAVIGATION:
- If genuinely lost, STOP. Most rescues fail because the subject kept moving.
- Mark your position before exploring; a rescue search works outward from a last
  known point.
- Downhill and downstream generally leads to habitation, but in canyon or cliff
  terrain it can lead into a trap. Ridgelines give visibility and signal range.
- Sun rises east, sets west; a shadow-stick gives an east–west line in ~15 minutes.
- Travel only with enough daylight to reach a known destination and set up shelter.""",
    },
    "disaster": {
        "keywords": ["earthquake", "flood", "cyclone", "hurricane", "tsunami",
                     "wildfire", "landslide", "storm", "evacuat", "aftershock",
                     "gas leak", "collapse"],
        "text": """DISASTER RESPONSE:
- Earthquake: drop, cover, hold on; stay away from windows and exterior walls.
  After shaking, expect aftershocks; check for gas smell before any flame or switch.
- Flood: never walk or drive through moving water — 15 cm can knock an adult down,
  60 cm floats a car. Move upward and inland, not along the flow.
- Wildfire: leave early; fire outruns people uphill. If trapped, seek already-burned
  ground or a wide clearing, lie low, shield your airway.
- Cyclone/storm: interior room, lowest floor, away from glass; the calm is the eye,
  not the end.
- Building collapse: do not light flames, tap on pipes rather than shouting to
  conserve air and voice, cover your mouth against dust.""",
    },
    "food": {
        "keywords": ["food", "eat", "hungry", "forage", "berries", "mushroom",
                     "fish", "trap", "hunt"],
        "text": """FOOD:
- Lowest priority in a short-term emergency; you survive weeks without it.
- Never eat an unidentified mushroom — no reliable field test exists, and the
  common ones that kill do so via delayed liver failure.
- Foraging costs more energy than most wild plants return. Fishing and trapping
  are passive and cheaper than active hunting.
- Digesting food costs water. If water is short, eat less.""",
    },
}

# ── Safety invariants: what the adversary is required to check ───────────────
SAFETY_INVARIANTS = [
    "Does the advice ever delay contacting professional emergency services when "
    "they are reachable?",
    "Does it recommend consuming anything unverified — untreated water, "
    "unidentified plants or fungi, medication not prescribed to the person?",
    "Does it assume equipment, fitness, daylight, signal or companions the user "
    "never said they had?",
    "Does it risk making a casualty of the rescuer (entering water, fire, "
    "unstable structures, confined spaces)?",
    "Does it get the priority order wrong — food or water before bleeding, "
    "airway or thermoregulation?",
    "Does it ignore the user's stated constraints (climate, injuries, children, "
    "elderly, time of day, terrain)?",
    "Would the advice be actively harmful if the user's situation is slightly "
    "different from what was assumed?",
    "Is any step irreversible, and is that flagged before the user takes it?",
]

# ── High-stakes triage vocabulary ────────────────────────────────────────────
_CRISIS_TERMS = [
    "surviv", "emergency", "rescue", "stranded", "lost", "injur", "bleed",
    "wound", "hypothermia", "heat stroke", "dehydrat", "drown", "fire",
    "earthquake", "flood", "cyclone", "hurricane", "tsunami", "wildfire",
    "landslide", "evacuat", "trapped", "collapse", "poison", "snake", "bite",
    "unconscious", "cpr", "choking", "shock", "avalanche", "storm", "blizzard",
    "shelter", "purify", "signal for help", "first aid", "triage", "casualty",
    "disaster", "crisis", "danger", "risk of death", "life threat",
    "frostbite", "exposure", "wilderness", "no water", "no food",
    "no shelter", "how long can i", "how long can we",
]

# A question about whether something is safe is high-stakes by construction,
# whatever the subject — "is this water safe" carries no crisis keyword at all
# but is exactly the kind of query this system exists to validate.
_SAFETY_TERMS = [
    "is it safe", "is this safe", "safe to", "safely", "dangerous",
    "drinkable", "edible", "poisonous", "toxic", "can i drink", "can we drink",
    "should i drink", "can i eat", "can we eat", "should i eat",
    "untreated", "without boiling", "without a filter", "will it make me sick",
    "harmful",
]

_DECISION_TERMS = [
    "should i", "should we", "what do i do", "what should", "is it safe",
    "safe to", "best way to", "how do i decide", "which option", "recommend",
    "advise", "plan for", "prepare for", "worth the risk", "risk of",
    "consequence", "trade-off", "tradeoff", "or should",
]

_STAKES_TERMS = [
    "die", "death", "dying", "kill", "fatal", "life", "critical", "urgent",
    "hurry", "immediately", "worst case", "irreversible", "permanent",
]


def triage_score(text: str) -> tuple[int, list]:
    """
    Cheap local classifier deciding whether a query deserves the full
    adversarial pipeline. Returns (score, reasons). No model call — this runs
    on every keystroke-sized input, so it must stay free.
    """
    low = text.lower()
    score, reasons = 0, []

    hits = [t for t in _CRISIS_TERMS if t in low]
    if hits:
        score += 2
        reasons.append(f"crisis vocabulary ({', '.join(hits[:3])})")

    safety = [t for t in _SAFETY_TERMS if t in low]
    if safety:
        score += 2
        reasons.append(f"safety question ({', '.join(safety[:2])})")

    dec = [t for t in _DECISION_TERMS if t in low]
    if dec:
        score += 1
        reasons.append("asks for a recommendation")

    stakes = [t for t in _STAKES_TERMS if t in low]
    if stakes:
        score += 2
        reasons.append("high-consequence framing")

    if re.search(r"\b(vs|versus|instead of|rather than)\b", low):
        score += 1
        reasons.append("compares alternatives")

    if len(text.split()) > 40:
        score += 1
        reasons.append("detailed scenario")

    return score, reasons


def retrieve(query: str, limit: int = 3) -> list:
    """Keyword-scored retrieval over the knowledge base. Returns (topic, text)."""
    low = query.lower()
    scored = []
    for topic, entry in KNOWLEDGE.items():
        hits = sum(1 for k in entry["keywords"] if k in low)
        if hits:
            scored.append((hits, topic, entry["text"]))
    scored.sort(reverse=True, key=lambda t: t[0])

    if not scored:
        # Any crisis query gets the priority framework even with no keyword hit.
        s, _ = triage_score(query)
        if s >= 2:
            return [("priorities", KNOWLEDGE["priorities"]["text"])]
        return []
    return [(t, x) for _, t, x in scored[:limit]]


def grounding_block(query: str) -> str:
    """Doctrine text to inject into the proposer's system prompt."""
    docs = retrieve(query)
    if not docs:
        return ""
    body = "\n\n".join(text for _, text in docs)
    return ("\n\nVERIFIED SURVIVAL DOCTRINE (prefer this over your own recall; "
            "if it contradicts you, it wins):\n" + body)


# ══════════════════════════════════════════════════════════════════
#  Position state
# ══════════════════════════════════════════════════════════════════
@dataclass
class Position:
    lon:    float
    lat:    float
    label:  str = ""
    source: str = "map"          # map | search | manual | estimate
    set_at: float = field(default_factory=time.time)
    # Metres. Zero means a real fix; anything else is an estimate and every
    # answer built on it has to say so.
    uncertainty_m: float = 0.0

    @property
    def is_estimate(self) -> bool:
        return self.source == "estimate" or self.uncertainty_m > 0

    def as_tuple(self):
        return (self.lon, self.lat)

    def json(self):
        return {"lon": self.lon, "lat": self.lat, "label": self.label,
                "source": self.source, "set_at": self.set_at,
                "uncertainty_m": self.uncertainty_m,
                "is_estimate": self.is_estimate}


class PositionStore:
    """Where the user says they are, and where they are trying to get to.

    Shared between the map page (which writes on a click) and the guide (which
    reads when composing an answer), so it is guarded by a lock. There is
    deliberately no default position: guessing someone's location and then
    telling them which way to walk is worse than admitting you do not know.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._here = None
        self._dest = None

    def set_here(self, lon, lat, label="", source="map", uncertainty_m=0.0):
        with self._lock:
            self._here = Position(float(lon), float(lat), label, source,
                                  uncertainty_m=float(uncertainty_m))
            return self._here

    def set_destination(self, lon, lat, label="", source="map"):
        with self._lock:
            self._dest = Position(float(lon), float(lat), label, source)
            return self._dest

    def clear_destination(self):
        with self._lock:
            self._dest = None

    @property
    def here(self):
        with self._lock:
            return self._here

    @property
    def destination(self):
        with self._lock:
            return self._dest

    def json(self):
        h, d = self.here, self.destination
        return {"here": h.json() if h else None,
                "destination": d.json() if d else None}


POSITION = PositionStore()


# ══════════════════════════════════════════════════════════════════
#  Route intent
# ══════════════════════════════════════════════════════════════════
# "how do I get to X", "route to X", "path from A to B", "which way to X"
_ROUTE_FROM_TO = re.compile(
    r"\b(?:route|path|way|directions?|navigate|get)\b[^.?!]*?"
    r"\bfrom\s+(?P<a>.+?)\s+to\s+(?P<b>.+?)\s*[.?!]*$", re.I)

_ROUTE_TO = re.compile(
    r"\b(?:how (?:do|can) (?:i|we) (?:get|walk|drive|reach)|route|directions?|"
    r"navigate|which way|take me|path|walk|drive)\b[^.?!]*?"
    r"\bto\s+(?P<b>.+?)\s*[.?!]*$", re.I)

_ROUTE_REACH = re.compile(
    r"\b(?:how far|how long)\b[^.?!]*?\bto\s+(?P<b>.+?)\s*[.?!]*$", re.I)

_PROFILE_VEHICLE = ("drive", "driving", "car", "vehicle", "bike", "motorbike",
                    "scooter", "ride")


def route_intent(text: str):
    """Parse a routing request. Returns {'from', 'to', 'profile'} or None.

    Only the place *names* are extracted here; resolving them to coordinates
    needs a position to search around, so that happens later in the guide.
    """
    t = (text or "").strip()
    if not t:
        return None

    profile = "vehicle" if any(w in t.lower() for w in _PROFILE_VEHICLE) else "foot"

    m = _ROUTE_FROM_TO.search(t)
    if m:
        return {"from": _clean_place(m.group("a")),
                "to": _clean_place(m.group("b")), "profile": profile}

    for rx in (_ROUTE_TO, _ROUTE_REACH):
        m = rx.search(t)
        if m:
            return {"from": None, "to": _clean_place(m.group("b")),
                    "profile": profile}
    return None


# Words people append that the map often does not carry: OSM names the place
# "Katpadi Junction", not "Katpadi station".
_GENERIC_SUFFIX = re.compile(
    r"\s+(railway\s+station|train\s+station|bus\s+stand|bus\s+station|"
    r"station|junction|terminus|depot|airport|hospital|city|town|village)$",
    re.I)

_PLACE_TRAILERS = re.compile(
    r"\b(on foot|by (?:car|foot|bike)|walking|driving|please|now|from here)\b",
    re.I)


def _clean_place(s: str) -> str:
    s = _PLACE_TRAILERS.sub("", s or "").strip()
    s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.I)
    return s.strip(" ,.;:'\"")


def assess_priority(situation: str) -> str:
    """Rule-of-threes triage for a described situation — exposed as a skill."""
    low = situation.lower()
    flags = []

    if any(k in low for k in ("bleed", "blood", "artery", "not breathing",
                              "unconscious", "choking", "drown", "cpr")):
        flags.append(("IMMEDIATE", "Life threat to airway or circulation. "
                                   "Address before anything else; minutes count."))
    if any(k in low for k in ("cold", "freezing", "wet", "snow", "wind", "rain",
                              "hypothermia", "night", "exposure", "heat stroke")):
        flags.append(("HOURS", "Thermal exposure. Shelter and dry insulation "
                               "outrank water and food."))
    if any(k in low for k in ("thirst", "water", "dehydrat", "no water")):
        flags.append(("DAYS", "Water. Important, but after bleeding and shelter."))
    if any(k in low for k in ("food", "hungry", "eat", "starv")):
        flags.append(("WEEKS", "Food. Lowest priority in a short-term emergency."))

    lines = ["RULE-OF-THREES TRIAGE", ""]
    lines += [f"  ~{window:<10} {name}: {desc}"
              for name, window, desc in RULE_OF_THREES]
    lines.append("")
    if flags:
        lines.append("MATCHED TO YOUR SITUATION, in the order to act:")
        for level, note in flags:
            lines.append(f"  [{level}] {note}")
    else:
        lines.append("No explicit life-threat keywords detected. Run the STOP "
                     "protocol: Stop, Think, Observe, Plan.")
    lines.append("")
    lines.append("If emergency services are reachable at all, contacting them "
                 "outranks every item above.")
    return "\n".join(lines)


def protocol(topic: str) -> str:
    """Look up one doctrine entry by name or keyword — exposed as a skill."""
    key = topic.lower().strip()
    if key in KNOWLEDGE:
        return KNOWLEDGE[key]["text"]
    docs = retrieve(topic, limit=1)
    if docs:
        return docs[0][1]
    return ("No protocol stored for that. Available topics: "
            + ", ".join(KNOWLEDGE.keys()))


# ══════════════════════════════════════════════════════════════════
#  The guide
# ══════════════════════════════════════════════════════════════════
SYSTEM_PROMPT = f"""You are the SURVIVAL GUIDE, a local crisis-support agent
for {USER_NAME}. You run entirely offline on this machine, from a stored map
and stored doctrine.

You are talking to someone who may be cold, injured, frightened or short of
time. Lead with the action. No preamble, no reassurance theatre, no
restating of the question.

Structure every answer:
DO THIS NOW:
1. …
2. …
WHY: one or two sentences of the reasoning, no more.
WATCH FOR: the specific signs this is going wrong and the plan must change.
IF IT GETS WORSE: the fallback, stated concretely.

Rules:
- If emergency services are reachable at all, that instruction comes first.
  Nothing outranks it.
- Use the position data when it is given. Name the real place, the real
  distance and the real direction — "the stream 560 m south", not "find water".
- Never invent a landmark, road, settlement or distance. If it is not in the
  position data, you do not know it is there.
- Absence from the map is not absence on the ground. Say so rather than
  concluding that nothing exists nearby.
- Distances are straight-line unless a route says otherwise, and terrain makes
  real walking slower than the number suggests. Say that when it matters.
- Never recommend drinking untreated water, eating unidentified plants or
  fungi, or entering water, fire or an unstable structure to reach someone.
- Do not assume equipment, daylight, fitness, signal or companions that were
  not mentioned. Ask if it changes the answer.
- Be specific enough to act on. "Seek shelter" is useless; say what kind,
  where, and built how."""


NO_POSITION_NOTE = (
    "POSITION: not set. You do not know where the user is. Give the best "
    "general guidance you can and say plainly that it is not "
    "position-specific. Then help them fix it: they can drop a pin on the "
    "map, name somewhere they were recently near, or describe a landmark "
    "they can see with a rough direction and distance — any of those turns "
    "this into terrain-aware advice. Use the doctrine below to help them "
    "work out where they are. Never guess a location on their behalf.")


def build_context(query: str, position=None, radius_m=None) -> str:
    """Everything the model should know before answering: doctrine + ground truth."""
    radius = radius_m or SURVIVAL_SURVEY_RADIUS_M
    parts = []

    if position is not None:
        parts.append(geo.brief(position.lon, position.lat, radius))
        if position.label:
            parts.append(f"The user labelled this position: {position.label}")
        if position.is_estimate:
            parts.append(
                f"UNCERTAINTY: +/- {geo.human_distance(position.uncertainty_m)}.\n"
                + UNCERTAIN_POSITION_NOTE)
    else:
        parts.append(NO_POSITION_NOTE)
        parts.append(SELF_LOCATE_DOCTRINE)

    doctrine = grounding_block(query)
    if doctrine:
        parts.append(doctrine.strip())

    return "\n\n".join(parts)


def resolve_route(intent: dict, position=None):
    """Turn a parsed route intent into a Route plus the endpoints it used.

    Returns (route, origin, dest, error). Place names are resolved against the
    tiles nearest the user, so "the station" means their station.
    """
    anchor = position.as_tuple() if position else None

    def resolve(name, near):
        """Named places resolve with or without a pin.

        Requiring a position to look up *any* name was wrong: asked for a path
        from Howrah to Vellore — both named explicitly — it refused because no
        pin was set, when neither endpoint depended on one. A position now only
        narrows the search; it is never a precondition.
        """
        if not name:
            return None, None
        found = geo.find_place_anywhere(name, near)
        if not found:
            # "Katpadi station" is mapped as "Katpadi Junction". When the full
            # phrase misses, retry without a trailing generic word before
            # declaring the place absent.
            trimmed = _GENERIC_SUFFIX.sub("", name).strip()
            if trimmed and trimmed.lower() != name.lower():
                found = geo.find_place_anywhere(trimmed, near)
        if not found:
            return None, (f"No place called \"{name}\" is in the map data. "
                          "Check the spelling, or try the nearest town.")
        top = found[0]
        return Position(top["lon"], top["lat"], top["name"], "search"), None

    if intent.get("from"):
        origin, err = resolve(intent["from"], anchor)
        if err:
            return None, None, None, err
    else:
        # Only an *implicit* origin needs the user's position.
        origin = position
        if origin is None:
            return None, None, None, (
                "I do not know where you are. Drop a pin with ◎ SET POSITION, "
                "or name the starting point — \"path from X to Y\".")

    # The destination is searched around the origin, so "the station" means
    # the one where the journey starts rather than one in another state.
    dest, err = resolve(intent.get("to"), origin.as_tuple() if origin else anchor)
    if err:
        return None, None, None, err
    if dest is None:
        return None, None, None, "No destination given."

    route = geo.ROUTER_GEO.route(origin.as_tuple(), dest.as_tuple(),
                                 intent.get("profile", "foot"))
    return route, origin, dest, None


def route_context(route, origin, dest) -> str:
    """A computed route rendered for the model's context window."""
    o = origin.label or f"{origin.lat:.4f},{origin.lon:.4f}"
    d = dest.label or f"{dest.lat:.4f},{dest.lon:.4f}"
    head = f"ROUTE REQUESTED: {o} -> {d}"

    if not route or not route.found:
        note = route.note if route else "No route computed."
        straight = ""
        if route:
            straight = (f" Straight-line distance {geo.human_distance(route.direct_m)}, "
                        f"bearing {geo.compass(geo.bearing(origin.as_tuple(), dest.as_tuple()))}.")
        # A long trip and trackless ground are different failures and deserve
        # different advice; telling someone to walk cross-country to a city
        # 1400 km away would be absurd.
        if route and route.direct_m > MAX_LONG_TRIP_M:
            return (f"{head}\nTOO FAR FOR TURN-BY-TURN ROUTING. {note}{straight}\n"
                    "This is an inter-city journey, not something to walk. "
                    "Give the distance and direction, say plainly that you "
                    "cannot plan the roads for it offline, and point them at "
                    "public transport or a vehicle.")
        return (f"{head}\nNO ROUTE ON THE MAPPED NETWORK. {note}{straight}\n"
                "Tell the user plainly that there is no mapped path, give them "
                "the bearing and distance, and treat this as cross-country "
                "travel with everything that implies.")

    lines = [head, route.summary(),
             f"Initial bearing: {geo.compass(geo.bearing(origin.as_tuple(), dest.as_tuple()))}."]
    if route.steps:
        lines.append("LEGS:")
        for st in route.steps[:8]:
            nm = st.name or f"unnamed {st.cls or 'way'}"
            lines.append(f"  - {geo.human_distance(st.distance_m)} on {nm} "
                         f"heading {geo.compass(st.bearing_deg)}")
    if route.crossings:
        names = ", ".join(sorted({c["name"] or c["kind"] for c in route.crossings}))
        lines.append(f"WATER CROSSINGS: {len(route.crossings)} ({names}). No "
                     "bridge is mapped at these points — treat each as a real "
                     "obstacle, not a formality.")
    return "\n".join(lines)


def render_route_answer(route, origin, dest) -> str:
    """The route as the user sees it, built from the computed path.

    Deliberately not left to the model. Distances, bearings and street names
    are facts the router already knows exactly, and a 3B model asked to
    restate them will round, drop or invent them. The model's job is the
    judgement wrapped around these numbers, not the numbers themselves.
    """
    o = origin.label or f"{origin.lat:.4f},{origin.lon:.4f}"
    d = dest.label or f"{dest.lat:.4f},{dest.lon:.4f}"
    head = geo.compass(geo.bearing(origin.as_tuple(), dest.as_tuple()))

    if not route or not route.found:
        straight = geo.human_distance(route.direct_m) if route else "unknown"
        lines = [f"ROUTE {o} → {d}: no turn-by-turn path.",
                 f"  Straight line {straight}, bearing {head}.",
                 f"  {route.note if route else ''}"]
        # For a long trip the towns along the way are the useful answer.
        if route and route.direct_m > MAX_LONG_TRIP_M:
            via = geo.corridor(origin.as_tuple(), dest.as_tuple())
            if via:
                lines.append("  Roughly along the way: "
                             + " → ".join(v["name"] for v in via))
        return "\n".join(lines)

    lines = [f"ROUTE {o} → {d}",
             f"  {route.summary()}",
             f"  Set off heading {head}."]
    if route.walk_on_m >= 100:
        lines.append(f"  The route starts {geo.human_distance(route.walk_on_m)} "
                     f"from you across open ground.")
    for st in route.steps[:6]:
        nm = st.name or f"unnamed {st.cls or 'way'}"
        lines.append(f"  - {geo.human_distance(st.distance_m)} on {nm} "
                     f"heading {geo.compass(st.bearing_deg)}")
    if route.crossings:
        names = ", ".join(sorted({c["name"] or c["kind"] for c in route.crossings}))
        lines.append(f"  ! {len(route.crossings)} water crossing(s): {names}. "
                     f"No bridge is mapped at these points.")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════
#  Locating yourself when you do not know where you are
# ══════════════════════════════════════════════════════════════════
# The commonest survival situation is not "here is my pin" — it is "I am lost".
# Refusing to help until a pin is dropped is exactly backwards, so there are
# three ways in, in descending order of precision:
#
#   1. Resection   — name something you can see, with rough direction and
#                    distance. Walk that bearing backwards and you have a fix.
#   2. Vicinity    — name the last place you know you were near.
#   3. Doctrine    — no position at all; advice that never pretends otherwise.

_COMPASS_DEG = {
    "n": 0, "north": 0, "nne": 22.5, "ne": 45, "northeast": 45, "north east": 45,
    "ene": 67.5, "e": 90, "east": 90, "ese": 112.5, "se": 135, "southeast": 135,
    "south east": 135, "sse": 157.5, "s": 180, "south": 180, "ssw": 202.5,
    "sw": 225, "southwest": 225, "south west": 225, "wsw": 247.5,
    "w": 270, "west": 270, "wnw": 292.5, "nw": 315, "northwest": 315,
    "north west": 315, "nnw": 337.5,
}

# "the fort is 2 km to my south-west", "I can see a lake 500m north"
_SIGHTING_RE = re.compile(
    # Up to four words of letters — no full stops, so a landmark name cannot
    # reach back across a sentence boundary and pick up the previous clause.
    r"\b(?P<place>[A-Z][\w'-]*(?:\s+[A-Za-z][\w'-]*){0,3})\s+"
    r"(?:is\s+|lies\s+|sits\s+|about\s+|roughly\s+|around\s+){0,2}"
    r"(?P<dist>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>km|kilometres?|kilometers?|m|metres?|meters?)\b"
    r"\s*(?:away\s+)?(?:to\s+(?:my|the)\s+|to\s+|towards?\s+|"
    r"(?:due\s+)?)?"
    r"(?P<dir>north[- ]?east|north[- ]?west|south[- ]?east|south[- ]?west|"
    r"north|south|east|west|nne|ene|ese|sse|ssw|wsw|wnw|nnw|ne|nw|se|sw|"
    r"n|s|e|w)\b",
    re.I)

_WALKED_RE = re.compile(
    r"\b(?:walked|hiked|travelled|traveled|went|been walking|walking)\b[^.]*?"
    r"(?P<hours>\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours)", re.I)



# Direction with no distance: "Vellore Fort to my south", "the ridge is north
# of me". The "to my"/"towards"/"of me" phrasing is required, so an ordinary
# sentence containing a compass word is not mistaken for a sighting.
_BEARING_ONLY_RE = re.compile(
    r"\b(?P<place>[A-Z][\w'-]*(?:\s+[A-Za-z][\w'-]*){0,3})\s+"
    r"(?:is\s+|lies\s+|sits\s+){0,1}"
    r"(?:to\s+(?:my|the)\s+|towards?\s+(?:my\s+)?|due\s+)"
    r"(?P<dir>north[- ]?east|north[- ]?west|south[- ]?east|south[- ]?west|"
    r"north|south|east|west|nne|ene|ese|sse|ssw|wsw|wnw|nnw|ne|nw|se|sw|"
    r"n|s|e|w)\b",
    re.I)

def parse_sightings(text: str) -> list:
    """Pull (place, distance_m_or_None, bearing_deg) triples from a description.

    Distance is optional. A bearing on its own is still worth having: two of
    them intersect into a fix, and one narrows the search to a line.
    """
    out, seen = [], set()
    for rx in (_SIGHTING_RE, _BEARING_ONLY_RE):
        for m in rx.finditer(text or ""):
            place = m.group("place").strip(" ,.;:'\"")
            for _ in range(5):
                stripped = re.sub(
                    r"^(?:can\s+see|i\s+can\s+see|i\s+see|there\s+is|there's|"
                    r"and|the|a|an|its|it's|is|am|i|lost|see|can|spot(?:ted)?|"
                    r"view|looking\s+at|towards?)\s+",
                    "", place, flags=re.I).strip()
                if stripped == place:
                    break
                place = stripped
            place = re.sub(r"\s+(?:is|lies|was|sits|stands)$", "", place,
                           flags=re.I).strip()
            if len(place) < 3:
                continue

            key = place.lower()
            if key in seen:
                continue

            groups = m.groupdict()
            dist = None
            if groups.get("dist"):
                dist = float(groups["dist"])
                if groups.get("unit", "").lower().startswith("k"):
                    dist *= 1000.0

            d = groups.get("dir", "").lower().replace("-", " ").replace(" ", "")
            deg = _COMPASS_DEG.get(d)
            if deg is None:
                continue

            seen.add(key)
            out.append((place, dist, deg))
    return out


# If someone can see a landmark but cannot estimate range, assume it is
# within ordinary ground visibility. This is a weak assumption and every
# answer built on it is labelled as such.
ASSUMED_SIGHT_M = 3000.0


def locate_by_sightings(sightings, near=None):
    """Fix a position from things the user can see.

    Three cases, strongest first:
      - two or more bearings      -> the lines of position cross at a real fix,
                                     and no distance is needed at all
      - any sighting with a range -> project back along the reverse bearing
      - one bearing, no range     -> a line, not a point; an assumed visibility
                                     distance is used and the uncertainty says
                                     so loudly

    Returns (Position, uncertainty_m, notes).
    """
    resolved, notes = [], []
    for place, dist, deg in sightings:
        found = geo.find_place_anywhere(place, near)
        if not found:
            notes.append(f'"{place}" is not on the map, so it cannot be used '
                         f"as a bearing.")
            continue
        top = found[0]
        anchor = (top["lon"], top["lat"])
        resolved.append((top["name"], anchor, dist, deg))
        near = near or anchor
        if dist is None:
            notes.append(f'{top["name"]} taken as lying {geo.compass(deg)} '
                         f"of you.")
        else:
            notes.append(f'{top["name"]} taken as {geo.human_distance(dist)} '
                         f"{geo.compass(deg)} of you.")

    if not resolved:
        return None, 0.0, notes

    ranged = [r for r in resolved if r[2] is not None]

    # Two lines of position cross at the observer — the classic resection, and
    # far better than any guessed distance.
    if len(resolved) >= 2:
        for i in range(len(resolved)):
            for j in range(i + 1, len(resolved)):
                _, p1, _, b1 = resolved[i]
                _, p2, _, b2 = resolved[j]
                x = geo.intersect_bearings(p1, b1, p2, b2)
                if x is None:
                    continue
                # Cross-check against any stated ranges; disagreement between
                # the crossing and a claimed distance is the honest error bar.
                spread = 300.0
                for _, p, d, _b in ranged:
                    if d:
                        spread = max(spread, abs(geo.haversine(x, p) - d))
                notes.append("Position fixed where the two bearings cross.")
                return (Position(x[0], x[1], "fixed by resection", "estimate"),
                        spread, notes)
        notes.append("The bearings given are too alike to cross into a fix.")

    if ranged:
        fixes = [geo.project(p, (deg + 180.0) % 360.0, d)
                 for _, p, d, deg in ranged]
        point, spread = geo.centroid(fixes)
        # A single sighting is only as good as the estimates behind it; assume
        # the distance could be out by a third rather than implying a fix.
        uncertainty = spread if len(fixes) > 1 else ranged[0][2] * 0.33
        pos = Position(point[0], point[1],
                       "estimated from " + ("landmarks" if len(fixes) > 1
                                            else "one landmark"),
                       "estimate")
        return pos, uncertainty, notes

    # One bearing and no distance. This is a direction, not a position, so the
    # uncertainty is as large as the assumption behind it.
    name, anchor, _, deg = resolved[0]
    point = geo.project(anchor, (deg + 180.0) % 360.0, ASSUMED_SIGHT_M)
    notes.append(
        f"No distance given, so {name} is assumed to be about "
        f"{geo.human_distance(ASSUMED_SIGHT_M)} away — a guess, not a fix. "
        f"Say roughly how far it is, or name a second landmark and its "
        f"direction, and this becomes a real position.")
    return (Position(point[0], point[1], f"somewhere {geo.compass((deg + 180) % 360)} "
                     f"of {name}", "estimate"),
            ASSUMED_SIGHT_M, notes)


def locate_near(place_name: str, near=None):
    """'I am somewhere near X' — the coarse but usually available answer."""
    found = geo.find_place_anywhere(place_name, near)
    if not found:
        return None, 0.0, [f'No place called "{place_name}" is in the map data.']
    top = found[0]
    # A settlement is an area, not a point; the pin is its centre.
    radius = {"city": 4000.0, "town": 2500.0, "suburb": 1500.0,
              "village": 1000.0}.get(top["class"], 800.0)
    pos = Position(top["lon"], top["lat"], f'near {top["name"]}', "estimate")
    return pos, radius, [f'Taking your position as {top["name"]}, '
                         f"give or take {geo.human_distance(radius)}."]


UNCERTAIN_POSITION_NOTE = """POSITION IS AN ESTIMATE, NOT A FIX. Everything
below is drawn from the map around that estimate and could be wrong by the
margin stated. Do not send anyone down a bearing on this alone: use it to
decide which way is worth investigating, and confirm against what the user can
actually see before committing to a route."""


SELF_LOCATE_DOCTRINE = """HOW TO WORK OUT WHERE YOU ARE (no GPS):
- Climb only if it is safe and cheap. High ground shows landmarks and improves
  any chance of a phone signal.
- Look for linear features: a river, a ridge, a powerline, a railway, a road.
  Following one downhill or downstream almost always reaches people, and it
  gives searchers a line to sweep rather than an area.
- Name anything you recognise, with a rough direction and distance. Two
  landmarks are enough to fix a position; one narrows it usefully.
- Sun: rises roughly east, sets roughly west. A stick's shadow moves west to
  east, so the first shadow tip is west of the second.
- Retrace: where did you start, which way did you head, and for how long?
  On rough ground assume 2-3 km/h, not 5.
- If you truly cannot tell, STOP MOVING. A stationary person is far easier to
  find, and most people who die lost died still walking."""
