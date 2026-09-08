"""
test_geo.py — sanity checks for the offline geography engine.

Run:  venv\\Scripts\\python.exe test_geo.py

These are self-consistency and plausibility checks, not golden-value tests:
the answers depend on which OSM extract was built into india.mbtiles, so
asserting exact distances would break the moment the map is rebuilt.
"""

import sys
import time

import geo

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


# Vellore, Tamil Nadu — dense enough to exercise every code path.
VIT      = (79.1560, 12.9698)
KATPADI  = (79.1380, 12.9846)
ARCOT    = (79.3200, 12.9050)
FOREST   = (77.0500, 11.5500)     # Western Ghats, off the road network
OFF_MAP  = (65.0000, 15.0000)     # Arabian Sea


def main():
    if not geo.STORE.ok:
        print("india.mbtiles missing — see MAP_SETUP.md")
        return 1

    print("\n[decoder]")
    tx, ty = geo.deg_to_tile(*VIT, geo.DETAIL_Z)
    feats = geo.STORE.features(geo.DETAIL_Z, int(tx), int(ty),
                               ["transportation", "place", "poi"])
    check("tile decodes to features", len(feats) > 20, f"{len(feats)} features")
    check("linestrings dominate transportation",
          sum(1 for f in feats if f.layer == "transportation" and f.kind == 2) > 5)
    check("names decode as text",
          any(isinstance(f.name, str) and f.name for f in feats))

    print("\n[geodesy]")
    d = geo.haversine((0, 0), (0, 1))
    check("1 deg latitude ~111 km", 110_000 < d < 112_000, f"{d:.0f} m")
    check("bearing due north is 0", abs(geo.bearing((0, 0), (0, 1))) < 0.01)
    check("bearing due east is 90", abs(geo.bearing((0, 0), (1, 0)) - 90) < 0.01)
    check("compass rounds correctly", geo.compass(0) == "N" and geo.compass(90) == "E")

    print("\n[graph]")
    t0 = time.time()
    g, idx = geo.ROUTER_GEO._build(79.22, 12.94, 8000, "vehicle")
    build_s = time.time() - t0
    _, sizes = geo.Router._components(g)
    biggest = max(sizes) / len(g)
    check("graph builds under 10 s", build_s < 10, f"{build_s:.1f}s, {len(g)} nodes")
    # Below ~0.8 means T-junction stitching has regressed and the network is
    # shattering into islands again.
    check("network is one connected mass", biggest > 0.8, f"{biggest*100:.1f}% in largest")

    print("\n[routing]")
    r = geo.ROUTER_GEO.route(VIT, KATPADI, "foot")
    check("short foot route found", r.found, r.summary() if r.found else r.note)
    check("short route is plausible", r.found and 1.0 <= r.distance_m / r.direct_m < 3.0,
          f"{r.distance_m/r.direct_m:.2f}x detour" if r.found else "")

    r2 = geo.ROUTER_GEO.route(VIT, ARCOT, "vehicle")
    check("long vehicle route found", r2.found, r2.summary() if r2.found else r2.note)
    # A 21 km straight line that needs 2x+ of road is the signature of a
    # fragmented graph, not of real terrain.
    check("long route is not detouring wildly",
          r2.found and r2.distance_m / r2.direct_m < 1.6,
          f"{r2.distance_m/r2.direct_m:.2f}x detour" if r2.found else "")
    check("vehicle profile reports driving, not walking",
          "driving" in r2.duration_phrase() if r2.found else False)

    print("\n[failure modes]")
    r3 = geo.ROUTER_GEO.route(FOREST, (77.09, 11.59), "foot")
    check("trackless ground fails honestly", not r3.found and "bearing" in r3.note.lower(),
          r3.note)
    r4 = geo.ROUTER_GEO.route(OFF_MAP, (65.2, 15.2), "foot")
    check("off-map fails honestly", not r4.found)

    print("\n[survey]")
    s = geo.survey(*VIT)
    check("urban survey finds settlements", len(s["settlements"]) > 0)
    check("urban survey finds lifelines", len(s["lifelines"]) > 0,
          f"{len(s['lifelines'])} found")
    remote = geo.survey(*FOREST)
    check("remote survey still finds settlements", len(remote["settlements"]) > 0,
          remote["settlements"][0]["name"] if remote["settlements"] else "")
    check("remote survey warns about isolation",
          any("remote" in n or "No named road" in n for n in remote["notes"])
          or remote["settlements"][0]["distance_m"] > 5000)
    b = geo.brief(*VIT)
    check("brief renders position", "POSITION:" in b)
    check("brief admits its own limits", "not evidence of absence" in b)

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        print("failed: " + ", ".join(FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
