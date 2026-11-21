# ─────────────────────────────────────────────
#  config.py  –  All tuneable settings for MAVERICK
#
#  MAVERICK — Multi-model Adversarial Validation Engine with
#             Reasoning and Interactive Critique Kernel
# ─────────────────────────────────────────────

import os as _os

# ── Identity ──────────────────────────────────────────────────
AGENT_NAME    = "MAVERICK"
AGENT_LONG    = ("Multi-model Adversarial Validation Engine with "
                 "Reasoning and Interactive Critique Kernel")
AGENT_TAGLINE = "MULTI-MODEL DECISION SUPPORT · FULLY LOCAL"
USER_NAME     = "Jayden"

# Back-compat alias — older modules import JARVIS_NAME.
JARVIS_NAME = AGENT_NAME

# ── Modes ─────────────────────────────────────────────────────
# Three separate products sharing one engine and one model router. They are
# deliberately not blended: an assistant that argues with everything is
# exhausting, and survival guidance interrupted by a debate costs time that a
# person in trouble does not have.
#
#   assistant — MAVERICK proper. Answers, runs tools, remembers. Fast.
#   diogenes  — takes a claim or plan and attacks it. Domain-neutral.
#   survival  — crisis guidance grounded in a real position on the map.
MODES = {
    "assistant": {
        "label":   "MAVERICK",
        "blurb":   "Direct answers, tools and memory.",
        "accent":  "#00d4ff",
        "debate":  False,
        "tools":   True,
        "map":     False,
    },
    "diogenes": {
        "label":   "DIOGENES",
        "blurb":   "Argues against you. Every claim gets attacked.",
        "accent":  "#ff6b35",
        "debate":  True,
        "tools":   False,
        "map":     False,
    },
    "survival": {
        "label":   "SURVIVAL",
        "blurb":   "Crisis guidance grounded in your position.",
        "accent":  "#00ff99",
        "debate":  False,
        "tools":   True,
        "map":     True,
    },
}

DEFAULT_MODE = "assistant"

# Diogenes is named for the Cynic who carried a lamp through Athens in
# daylight looking for one honest man, and who told Alexander the Great to
# stop blocking his sunlight. The mode is meant to be that unimpressed.
DIOGENES_NAME    = "DIOGENES"
DIOGENES_TAGLINE = "COUNTER-ARGUMENT ENGINE"
SURVIVAL_NAME    = "SURVIVAL GUIDE"
SURVIVAL_TAGLINE = "POSITION-GROUNDED CRISIS SUPPORT"

# ── LLM roster ────────────────────────────────────────────────
# Fallback model used when the router cannot reach Ollama. Must be pulled:
#   ollama pull llama3.2:3b
OLLAMA_MODEL = "llama3.2:3b"

# Model registry for RAM-aware switching. `ram_gb` is the *resident* footprint
# of the quantised weights plus a modest KV-cache allowance — measured against
# Ollama's default Q4_K_M quantisation. `tier` groups models by capability so
# the UI can report a coarse quality level. `family` drives adversarial
# diversity: MAVERICK prefers a challenger from a different family than the
# proposer, since two members of the same family tend to share blind spots.
#
# Only models actually present in `ollama list` are ever selected, so this
# table can safely describe models you have not pulled yet.
MODEL_REGISTRY = [
    # name                        ram_gb  tier        family    ctx
    ("qwen2.5:14b-instruct",      10.5,  "HEAVY",    "qwen",   8192),
    ("phi4:14b",                  10.0,  "HEAVY",    "phi",    8192),
    ("gemma2:9b",                  7.4,  "STANDARD", "gemma",  8192),
    ("llama3.1:8b",                6.6,  "STANDARD", "llama",  8192),
    ("qwen2.5:7b",                 5.6,  "STANDARD", "qwen",   8192),
    ("mistral:7b",                 5.2,  "STANDARD", "mistral",8192),
    ("llama3.2:3b",                3.0,  "LIGHT",    "llama",  4096),
    ("qwen2.5:3b",                 2.8,  "LIGHT",    "qwen",   4096),
    ("phi3:3.8b",                  2.9,  "LIGHT",    "phi",    4096),
    ("gemma2:2b",                  2.2,  "LIGHT",    "gemma",  4096),
    ("qwen2.5:1.5b",               1.4,  "MINIMAL",  "qwen",   4096),
    ("llama3.2:1b",                1.6,  "MINIMAL",  "llama",  4096),
    ("qwen2.5:0.5b",               0.9,  "MINIMAL",  "qwen",   4096),
]

# RAM the router refuses to spend: OS, this app, Whisper, ChromaDB, headroom.
RAM_RESERVE_GB = 2.5

# A model is only considered if it fits in available RAM with this safety
# multiplier applied to its footprint (weights swell under load).
RAM_SAFETY_FACTOR = 1.15

# Seconds between RAM re-probes. Switching mid-conversation is disruptive, so
# the router only re-evaluates this often and only acts on a real tier change.
RAM_POLL_INTERVAL = 8.0

# Extra RAM (GB) that must be free before MAVERICK will keep two *different*
# models resident for a debate. Below this it runs roles sequentially with a
# short keep-alive so Ollama evicts the previous model first.
DUAL_RESIDENT_MARGIN_GB = 1.5

# How long Ollama keeps a model loaded after a call, when running sequentially.
SEQUENTIAL_KEEP_ALIVE = "30s"

# ── Diogenes: the counter-argument engine ─────────────────────
# Retained for the assistant mode's optional escalation and for anything
# still importing it:
#   "auto"  – triage decides per query
#   "force" – every query goes through the full debate
#   "off"   – single-model fast path only
ADVERSARIAL_MODE = "off"

# Challenge/defend rounds. 2 is the sweet spot on 3B-class models; 3 adds
# marginal value at ~1.5x the latency.
DEBATE_ROUNDS = 2

# Stop early when a round produces no new CRITICAL or MAJOR objections.
EARLY_CONVERGENCE = True

# Sampling temperatures per role. The adversary runs hotter on purpose — its
# job is to find failure modes the proposer's mode-seeking decode misses.
ROLE_TEMPERATURE = {
    "proposer":  0.6,
    "adversary": 0.9,
    "defender":  0.5,
    "arbiter":   0.3,
    "chat":      0.7,
}

# Token ceilings per role, to keep round-trips bounded on modest hardware.
ROLE_MAX_TOKENS = {
    "proposer":  700,
    "adversary": 600,
    "defender":  700,
    "arbiter":   800,
    "chat":      500,
}

# ── Diogenes: coupling below the text ─────────────────────────
# Each switch is independent, so any combination can be ablated. With all of
# them False the engine behaves exactly as the text-only version did.
#
#   PROBES      one-token YES/NO belief probes on each claim, under both model
#               families, calibrated per model so the two can be compared.
#   TOKEN_UNC   read the proposer's token distributions and score how
#               committed it was on each claim. Measured, not shown.
#   STEER       show the adversary those signals, so its attention is directed
#               by the other model's internal state rather than its prose.
#               Turn off to test whether the signals predict concessions on
#               their own, without the adversary being told about them.
#   STRUCTURED  schema-constrained objections (with the claim each attacks)
#               and defences (one verdict per objection number).
#   EMBED       objection novelty by sentence-embedding similarity instead of
#               comparing the first 60 characters.
COUPLING_PROBES     = True
COUPLING_TOKEN_UNC  = True
COUPLING_STEER      = True
COUPLING_STRUCTURED = True
COUPLING_EMBED      = True

PROBE_MAX_CLAIMS = 5

# MiniLM cosine above which two objections count as the same fault. Calibrated
# on 20 labelled pairs including same-topic hard negatives: 75% accuracy, no
# false merges, but it still misses half of genuine rewordings. Conservative
# on purpose: a missed repeat costs one extra round, a false merge ends the
# debate early.
NOVELTY_THRESHOLD = 0.54

# Per-model probe calibration, measured once and cached here.
PROBE_CALIBRATION_PATH = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)), ".maverick_calibration.json")

# Any query scoring at or above this on the triage heuristic is escalated to
# the adversarial pipeline when ADVERSARIAL_MODE == "auto".
TRIAGE_THRESHOLD = 2

# ── Speech ────────────────────────────────────────────────────
WHISPER_MODEL_SIZE = "base"       # tiny | base | small

SAMPLE_RATE          = 16000      # Hz (Whisper expects 16 kHz)
SILENCE_THRESHOLD    = 300        # RMS amplitude; raise in noisy rooms
MIN_SILENCE_DURATION = 1.5        # seconds of quiet before recording stops
MAX_RECORD_DURATION  = 15         # hard cap on one recording (seconds)

# ── Code tools ────────────────────────────────────────────────
# Every file operation is confined to this directory. Point it at whatever
# you are working on; the default is MAVERICK's own source, which makes the
# assistant able to explain and modify itself.
#
# Widening this to a drive root hands a 3B model write access to everything
# you own. It will occasionally invent a path. Choose accordingly.
WORKSPACE_ROOT = _os.path.dirname(_os.path.abspath(__file__))

# Overwrites and edits copy the previous version here first, inside the
# workspace, so a bad edit is always one restore_backup() away.
BACKUP_DIR = ".maverick_backups"

# A single read must not be able to evict the conversation from a 4096-token
# context window.
MAX_READ_BYTES   = 12000
MAX_GREP_MATCHES = 80

# Shell execution. Off by default and deliberately so: an edit can be undone
# from a backup, but a command cannot. Turning this on lets the model run
# arbitrary programs on your machine with your permissions.
ALLOW_SHELL     = False
SHELL_TIMEOUT_S = 30

# ── Memory ────────────────────────────────────────────────────
CONVERSATION_WINDOW = 10          # past message-pairs kept in context
MEMORY_PATH = "./jarvis_data/memory"   # existing store; kept for continuity

# ── Offline map ───────────────────────────────────────────────
MBTILES_PATH = _os.path.join(
    _os.path.dirname(_os.path.abspath(__file__)),
    "map_assets", "india.mbtiles",
)

# ── Survival mode ─────────────────────────────────────────────
# How far around the user's pin to survey for water, shelter and lifelines.
# 6 km is roughly 90 minutes of walking on rough ground — the radius that
# still matters for a decision made today.
SURVIVAL_SURVEY_RADIUS_M = 6000.0

# Where the map opens before the user drops a pin. Not treated as the user's
# position: survival mode refuses to give position-grounded advice until a
# location is actually set, because guessing costs lives.
MAP_DEFAULT_CENTER = (79.1325, 12.9692)   # Vellore, Tamil Nadu
MAP_DEFAULT_ZOOM   = 12

# Travel profiles offered for A-to-B routing.
ROUTE_PROFILES = ("foot", "vehicle")

# Longest straight-line distance street-level routing will attempt, in km.
# The graph is built by decoding every z14 tile around the line, so the cost
# grows with the square of the distance: 20 km needs ~200 tiles, but a
# Kolkata-to-Vellore request would need 880,000 and hang the app for hours.
# Past this limit MAVERICK reports bearing, distance and the settlements along
# the corridor instead of pretending it can plan the drive.
MAX_ROUTE_KM = 60.0
