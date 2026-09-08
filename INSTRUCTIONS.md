# MAVERICK
### Multi-model Adversarial Validation Engine with Reasoning and Interactive Critique Kernel
Complete setup & run guide (Windows, no GPU, 16 GB RAM)

---

## THREE MODES, ONE ENGINE

MAVERICK is three products sharing one model router and one machine. You pick
the mode; it is never guessed for you.

| Mode | What it does | Speed |
|---|---|---|
| **MAVERICK** | Direct answers, tools, memory. The everyday assistant. | seconds |
| **DIOGENES** | Attacks a claim or plan until it breaks or holds. | minutes |
| **SURVIVAL GUIDE** | Crisis guidance grounded in your real position on an offline map. | seconds |

They were deliberately separated. An assistant that argues with everything is
exhausting, and survival guidance interrupted by a two-model debate costs time
that someone in trouble does not have. Survival mode is fast **because** it is
grounded rather than debated; Diogenes is slow because being slow is the point.

Everything runs on your machine. Nothing leaves it.

---

## WHAT YOU NEED BEFORE STARTING

- Windows 10 or 11
- Python 3.10, 3.11, or 3.12 -> https://www.python.org/downloads/
  (During install: CHECK "Add Python to PATH")
- A working microphone (voice mode only)
- ~6 GB free disk space, plus ~3 GB if you build the offline map

---

## STEP 1 — Install Ollama

1. Go to https://ollama.com/download
2. Run the Windows installer.
3. Open a **new** Command Prompt and verify:

   ```
   ollama --version
   ```

---

## STEP 2 — Download the models

```
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
```

The second model matters **for Diogenes only**. With one model installed, the
adversary runs as a separate *persona* on the same weights — it still finds real
faults, but two personas of one model share the same blind spots. A model from a
different family disagrees for genuinely different reasons. The left panel shows
`⟲` next to the adversary when it is falling back to same-weights mode.

On a machine with under ~6 GB free, use `gemma2:2b` as the second model instead.
The router picks whatever fits.

---

## STEP 3 — Create the virtual environment

```
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

**If faster-whisper fails:** install the Microsoft Visual C++ Redistributable
(https://aka.ms/vs/17/release/vc_redist.x64.exe), then retry.

---

## STEP 4 — Start Ollama

```
ollama serve
```

Leave it running. On many machines Ollama already starts with Windows — check
the system tray first.

---

## STEP 5 — Build the offline map (survival mode only)

Survival mode needs `map_assets/india.mbtiles`. It is ~2.3 GB of vector tiles
built once from OpenStreetMap — see **MAP_SETUP.md** for the single command.

Everything else works without it. Survival mode without the map still gives
doctrine-based advice; it just cannot tell you what is around you.

---

## STEP 6 — Run it

```
python app.py        # Desktop app (recommended) — embedded map in survival mode
python server.py     # Web UI at http://localhost:8000
python main.py       # Terminal — text or voice
```

Switch modes with the three tabs at the top, the mode button (◉ ⚔ ✦), or per
message with a prefix.

---

## MODE 1 — MAVERICK (the assistant)

Ordinary work. Answers questions, runs tools on this machine, remembers things.

```
What time is it?
Open notepad
Calculate sqrt(1764)
Remember that I prefer dark mode
Show me the map of Mumbai
```

---

### Working with code

MAVERICK can read, search and change files — confined to `WORKSPACE_ROOT`,
which defaults to its own source folder.

Ask in plain language:

```
what files are in this project?
find where score_robustness is defined
show me the first 20 lines of memory.py
in config.py change DEBATE_ROUNDS = 2 to DEBATE_ROUNDS = 1
```

Or use the direct commands, which skip the model entirely and always work:

| Command | Does |
|---|---|
| `/project` | Summarise the workspace |
| `/ls [dir]` | List a directory |
| `/find <glob>` | Locate files, e.g. `/find *.py` |
| `/grep <regex> [glob]` | Search contents, e.g. `/grep def route_ *.py` |
| `/read <file> [start] [end]` | Show a file with line numbers |
| `/backups [name]` | List backups, or restore one |
| `/sh <command>` | Run a shell command (disabled by default) |

**The safety rules, and why they exist.** These tools are driven by a 3B model
that will sometimes invent a path, so each is written assuming its caller is
occasionally wrong:

- **Everything is confined to `WORKSPACE_ROOT`.** Paths that escape it — via
  `..`, an absolute path, or a symlink — are refused, not clamped. The check
  resolves symlinks *before* comparing, because a link inside the workspace
  pointing at `C:\Windows` would pass a naive prefix test.
- **Overwrites and edits back up first**, into `.maverick_backups/`. Recover
  with `/backups` then `/backups <name>`.
- **Edits must match exactly once.** Asked to change "the timeout", a model
  will hand over a string that occurs six times; refusing is the only way to
  avoid silently rewriting the other five.
- **Reads are capped** at `MAX_READ_BYTES`, so one `read_file` on a large log
  cannot evict the conversation from a 4096-token context.
- **Shell execution is off** (`ALLOW_SHELL = False`). An edit can be undone
  from a backup; a command cannot. Destructive and network commands stay
  blocked even when it is enabled.
- **Noise directories are never walked** — `venv`, `node_modules`, `.git`,
  `map_assets` and friends, so searches return signal rather than a tile cache.

To work on a different project, point `WORKSPACE_ROOT` in `config.py` at it.

---

## MODE 2 — DIOGENES (the counter-argument engine)

Named for the Cynic who told Alexander the Great to stop blocking his sunlight.
It is meant to be that unimpressed.

It reads what you wrote and picks one of two paths:

**You state a claim** → your own words go under attack.
```
POSITION → CHALLENGE → STEELMAN → (loop) → ARBITRATE
 your words   adversary   defender            arbiter
```

**You ask a question** → it answers, then attacks its own answer.
```
PROPOSE → CHALLENGE → DEFEND → (loop) → ARBITRATE
proposer   adversary   proposer          arbiter
```

The difference matters. If you assert something and the engine generated a
fresh answer to attack instead, it would be critiquing its own argument rather
than yours. In claim mode the defender's job flips: it **steelmans** your
position — gives it the best case it can honestly bear — so you hear both the
strongest attack and the strongest defence.

```
We should rewrite the backend in Rust, it'll be faster and safer
Microservices are overrated
Change my mind about tabs vs spaces
Should we migrate to Postgres?
```

### Reading a Diogenes verdict

```
VERDICT:          stands, stands narrowed, or fails
WHAT SURVIVED:    the parts that held up
WHAT DID NOT:     the objections that stuck
IF YOU ACT ON THIS: the practical upshot
UNRESOLVED:       what the debate could not settle
CONFIDENCE:       HIGH / MODERATE / LOW
ROBUSTNESS:       0–100
```

**Robustness is a scrutiny score, not a quality score.** It rises when
objections were raised and genuinely resolved across rounds, and falls for
unresolved critical faults, for a heavily-repaired argument, and when the
adversary was the same model as the proposer. A position that drew no objections
at all is capped at 55: untested is not the same as validated.

The arbiter can never claim more confidence than the evidence supports — an
unresolved CRITICAL caps it regardless of what the model writes.

---

## MODE 3 — SURVIVAL GUIDE

Crisis guidance that knows where you are.

### Set your position

Click **◎ SET POSITION** on the map, then click where you are. That single act
changes what every answer contains: instead of "find water", you get "the stream
560 m south". Until a pin is dropped, the guide says plainly that its advice is
not position-specific — it will not guess your location.

The survey around your pin reports settlements, hospitals, police, shelter,
water, named roads, terrain cover and landmarks, each with a real distance and
bearing.

### Ask for a route

```
how do i get to Katpadi station
route from Vellore to Arcot by car
how far to the river
```

Or click **◈ DESTINATION** and pick a point. Either way you get a real path over
the road and footpath network, drawn on the map:

```
ROUTE VIT → Katpadi
  3.4 km by foot (2.3 km straight line, 1.5x detour) — about 51 min on foot.
  Set off heading WNW.
  - 140 m on unnamed path heading NW
  - 780 m on Tiruvalam - Katpadi - Venkatagirikottah Road heading W
  ! 1 water crossing: Palar. No bridge is mapped at this point.
```

**The route block is computed, not written by the model.** Distances, bearings
and street names come from the router and are inserted verbatim; the model only
supplies the judgement wrapped around them. Small models round, drop and invent
numbers, and a wrong distance in an emergency is worse than no distance.

Routing refuses honestly. Off the network you get bearing and distance and a
plain statement that this is cross-country travel. Unrouteable classes — railway
lines, ferries, aerialways — are never routed over.

### What it will not do

- Recommend untreated water, unidentified plants, or entering water, fire or
  unstable structures to reach someone.
- Invent a landmark, road or distance that is not in the map data.
- Treat absence from the map as absence on the ground.
- Delay contacting emergency services when they are reachable.

---

## PER-MESSAGE MODE PREFIXES

Borrow a mode for one message without switching:

| Prefix | Goes to |
|---|---|
| `/ask`, `/maverick` | the assistant |
| `/diogenes`, `/debate`, `/challenge` | Diogenes |
| `/survival`, `/sos` | the survival guide |

---

## TERMINAL COMMANDS

| Command | Effect |
|---|---|
| `/mode assistant\|diogenes\|survival` | Switch mode |
| `/where <lat> <lon> [label]` | Set position, print the survey |
| `/here` | Print the survey for the current position |
| `/models` | Full routing decision and why |
| `/trace` | Reprint the last Diogenes transcript |
| `quit` | Exit |

---

## HOW MODEL SWITCHING DECIDES

On every deliberation the router:

1. Reads free RAM (`psutil`) and subtracts `RAM_RESERVE_GB` (default 2.5 GB).
2. Filters installed models to those whose footprint × 1.15 fits the budget.
3. Picks the strongest survivor as **proposer**.
4. Picks a **different family** as **adversary** where one fits; otherwise falls
   back to same-weights personas and says so.
5. Picks an independent third model as **arbiter** when one is available.
6. If both debaters cannot be resident at once, runs them sequentially with a
   short `keep_alive` so Ollama evicts rather than swaps.

If nothing fits, it runs the smallest installed model anyway and warns you —
degraded service beats no service in an emergency.

---

## SETTINGS — `config.py`

| Setting | Default | What it does |
|---|---|---|
| `DEFAULT_MODE` | `assistant` | Mode at startup |
| `MODES` | see file | Label, accent colour and capabilities per mode |
| `DEBATE_ROUNDS` | `2` | Diogenes challenge/defend rounds |
| `EARLY_CONVERGENCE` | `True` | Stop when a round finds no new serious fault |
| `SURVIVAL_SURVEY_RADIUS_M` | `6000` | How far around your pin to survey |
| `RAM_RESERVE_GB` | `2.5` | RAM the router refuses to spend |
| `RAM_SAFETY_FACTOR` | `1.15` | Headroom on each model's footprint |
| `MODEL_REGISTRY` | see file | Footprint/tier/family per model |
| `ROLE_TEMPERATURE` | see file | The adversary runs hotter on purpose |
| `WHISPER_MODEL_SIZE` | `base` | `tiny` / `base` / `small` |
| `USER_NAME` | `Jayden` | Used in prompts |

---

## PROJECT STRUCTURE

```
Jarvis/
├── config.py         <- Settings, mode registry, model registry
├── model_router.py   <- RAM-aware dynamic model switching
├── diogenes.py       <- Counter-argument engine + critique kernel + scoring
├── survival.py       <- Doctrine, position state, route intent, guide prompt
├── geo.py            <- Offline vector-tile decoder, routing, place search
├── brain.py          <- Mode dispatch
├── skills.py         <- Tool definitions & implementations
├── memory.py         <- ChromaDB persistent memory
├── voice.py          <- Whisper STT + pyttsx3 TTS
├── app.py            <- PyQt6 desktop app
├── server.py         <- FastAPI backend for the web UI
├── static/index.html <- Web UI
├── main.py           <- Terminal entry point
├── map_server.py     <- Offline map + survival API (position, survey, route)
├── map_window.py     <- Pop-out map window
├── test_geo.py       <- Sanity checks for the geo engine
├── map_assets/       <- india.mbtiles, MapLibre, fonts
├── venv/             <- Virtual environment
└── jarvis_data/      <- Created automatically; your memory DB
```

---

## HOW THE OFFLINE GEO ENGINE WORKS

`geo.py` has no third-party dependencies — no vector-tile library, no geometry
library, no graph library. Pulling those in would break the promise that this
runs on a machine that may never see a package index again, so the Mapbox
Vector Tile format is decoded by hand and Dijkstra is forty lines.

Building a routable graph from tiles has two traps, both fixed here:

- **Grid snapping does not work.** Rounding vertices to a fixed grid splits
  points that are 10 cm apart when they straddle a cell boundary. Measured on
  one 17 km query, that shattered the network into 3540 disconnected pieces.
  Nodes are clustered by real distance against a 3x3 neighbourhood instead.
- **Roads meet at T-junctions, not end-to-end.** A side road ends *on* another
  road, and the tile only has a shared vertex if the source data happened to
  have one. Dangling ends are projected onto nearby segments and the segment is
  split at the projection. This took the largest connected component from 50.6%
  of nodes to 95.4%, and Vellore→Arcot from a 55 km detour to the real 26 km.

Bridge decks never fuse with the road passing underneath, so no route sends you
off a viaduct.

Run `python test_geo.py` to check all of this against your own map build.

---

## TROUBLESHOOTING

**"Ollama is NOT running"**
Open a new terminal, run `ollama serve`, then start MAVERICK again.

**A Diogenes argument takes several minutes**
Expected on CPU-only hardware: a 2-round debate is 5–7 model calls. Set
`DEBATE_ROUNDS = 1`, or use the assistant for anything that does not need
testing. The critique-kernel tab fills in live so you can watch progress.

**Adversary shows `⟲` / "same weights"**
Only one model is installed. `ollama pull qwen2.5:3b`.

**Survival mode says "position not set"**
Click ◎ SET POSITION on the map and click where you are, or use
`/where <lat> <lon>` in the terminal.

**The map pane is blank**
`india.mbtiles` is missing or the build did not finish — see MAP_SETUP.md.

**"No route on the mapped network"**
There genuinely is no mapped road or path between those points, or you are more
than 2.5 km from the nearest one. The bearing and straight-line distance given
alongside are still correct.

**Web UI does not show a change to index.html**
Fixed — `/` now sends `Cache-Control: no-store`. If an old page is still stuck,
hard-reload with Ctrl+F5.

**Voice mode never detects speech**
Lower `SILENCE_THRESHOLD` in `config.py` (try `150`).

**ChromaDB / SQLite error on startup**
`pip install chromadb --upgrade`

---

## ADDING TO IT

- **A tool** — write the function in `skills.py`, add its schema to
  `TOOL_DEFINITIONS`, add it to `SKILL_MAP`. Available in assistant and
  survival modes.
- **Survival doctrine** — add an entry to `KNOWLEDGE` in `survival.py`. It is
  retrieved by keyword and injected into the guide's context.
- **A model** — add a row to `MODEL_REGISTRY` in `config.py`. Only models
  present in `ollama list` are ever selected, so the table can describe models
  you have not pulled yet.

---

## A NOTE ON WHAT THIS IS NOT

MAVERICK is a decision-support prototype, not a substitute for professional
emergency services, medical care, or your own judgement. When help is reachable,
contacting it outranks anything the system says — the survival guide is
instructed to lead with that, and Diogenes is instructed to attack any answer
that forgets it.

The map is a snapshot of OpenStreetMap from the day you built it. Absence from
the map is not evidence of absence on the ground, and presence is not a promise
that something is still there.
