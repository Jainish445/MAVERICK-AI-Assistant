# MAVERICK Offline Map — Setup

The map renders **fully offline** from a single vector-tile file. Everything
else it needs (the MapLibre engine and all font glyphs) is **already bundled**
in `map_assets/lib/` and `map_assets/fonts/`.

So there is exactly **one thing you need to generate yourself**: the India map
data file, `map_assets/india.mbtiles`. You build it once with a free tool called
**Planetiler**. After that, the map works with no internet, forever.

---

## Why you have to generate it

Street-level map data for a whole country is ~1–3 GB. That's too large to ship
inside a code download, and it goes stale, so the standard practice (same as
Organic Maps / OsmAnd) is to build it locally from OpenStreetMap. It's one
command and takes 10–40 minutes.

---

## What you'll end up with

```
map_assets/
├── lib/          ← MapLibre engine        (already bundled ✓)
├── fonts/        ← label glyphs           (already bundled ✓)
└── india.mbtiles ← YOU GENERATE THIS ONCE (step below)
```

---

## STEP 1 — Install Java 21 (needed by Planetiler)

Download the **Temurin JDK 21** Windows `.msi` installer:
https://adoptium.net/temurin/releases/?version=21

Run it. During install, enable **"Add to PATH"** and
**"Set JAVA_HOME"** if offered. Then verify in a **new** PowerShell:

```powershell
java -version
```

You should see `openjdk version "21..."`.

---

## STEP 2 — Download Planetiler

Planetiler is a single `.jar` file. Get the latest `planetiler.jar` from:
https://github.com/onthegomap/planetiler/releases/latest

Save it into your project folder (next to `app.py`) — already done if
`planetiler.jar` is present.

---

## STEP 3 — Build the India map (one command)

Open PowerShell in the project folder and run:

```powershell
java -Xmx4g -jar planetiler.jar --download --area=india --output=map_assets\india.mbtiles
```

What this does:
- `--download` automatically fetches the India OpenStreetMap extract and the
  supporting data (coastlines, water polygons) — this is the only step that
  uses the internet, and only this once.
- `--area=india` limits it to India.
- `--output=...` writes the finished vector tiles to the right place.

**Expect:**
- ~1.2 GB downloaded
- 10–40 minutes of processing (CPU-bound; it'll use all cores)
- ~2–3 GB final `india.mbtiles`
- Keep ~10 GB free disk during the build (temporary working files)

`-Xmx4g` caps Java's heap at 4 GB so it's comfortable on your 16 GB machine —
Planetiler memory-maps the rest, so it won't exhaust RAM.

When it finishes you'll have `map_assets\india.mbtiles`. That's it.

---

## STEP 4 — Use it

Install the map dependency (once):

```powershell
venv\Scripts\activate
pip install PyQt6-WebEngine
```

Then run MAVERICK as usual:

```powershell
python app.py
```

Open the map three ways:
- Click the **🗺 button** in the input bar
- Type or say **"open the map"**
- Type or say **"map of Mumbai"**, **"show me Delhi on the map"**, etc.

Inside the map: scroll to zoom, drag to pan, use the **navigation control**
(top-right), and the **Jump to city** dropdown (top-left).

---

## Want a different or larger region?

`--area=` accepts any Geofabrik region name. Examples:

```powershell
# A single Indian state is smaller & faster:
java -Xmx4g -jar planetiler.jar --download --area=kerala   --output=map_assets\india.mbtiles

# A whole continent (much bigger, slower, needs more disk):
java -Xmx8g -jar planetiler.jar --download --area=asia     --output=map_assets\india.mbtiles
```

The app always reads `map_assets\india.mbtiles` regardless of what's inside it,
so just keep that filename (or change `MBTILES_PATH` in `config.py`).

To cover **several regions at once**, build each to its own `.mbtiles` and merge
them with Planetiler's `--append`, or keep the largest single region that fits
your disk. Whole-planet street detail (~60–100 GB) is possible with Planetiler
but not recommended on a 16 GB laptop.

---

## Notes for your hardware (no GPU)

The map uses WebGL, which normally wants a GPU. JARVIS already starts the map
with a **software-WebGL fallback** (SwiftShader) enabled, so it renders fine on
integrated graphics — panning/zooming is just a little less buttery than on a
gaming rig. No action needed on your part.

---

## Troubleshooting

**Map window is blank / white**
→ `india.mbtiles` isn't in `map_assets\` yet, or the build didn't finish.
  A yellow banner in the map window will tell you if the file is missing.

**"PyQt6-WebEngine is not installed"**
→ Run `pip install PyQt6-WebEngine` inside your activated venv.

**`java` not recognised**
→ Java isn't on PATH. Reinstall Temurin 21 with "Add to PATH", open a new
  terminal.

**Planetiler runs out of memory**
→ Lower the area (build a state instead of the country), or raise `-Xmx` only
  if you have headroom. India at `-Xmx4g` is normally fine.

**Labels show as boxes for some regional-language names**
→ The bundled font covers Latin + common scripts. Most Indian OSM places also
  carry a Latin name; the style prefers `{name}`. This is cosmetic and rare.
