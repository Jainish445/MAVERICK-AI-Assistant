# ─────────────────────────────────────────────
#  geo.py  –  Offline geography engine for MAVERICK's survival mode
#
#  Reads the same india.mbtiles the map renders from, and turns it into
#  answerable questions: what is around me, how do I get from here to there,
#  what will I have to cross on the way.
#
#  Deliberately dependency-free. Mapbox Vector Tiles are protobuf, but the
#  schema is small enough to decode by hand, and pulling a decoder + a geometry
#  library + a graph library would break the promise that this runs offline on
#  a machine that may never see a package index again.
# ─────────────────────────────────────────────

import heapq
import gzip
import math
import sqlite3
import threading
import zlib
from dataclasses import dataclass, field

from config import MBTILES_PATH, MAX_ROUTE_KM, MAP_DEFAULT_CENTER

# Zoom level everything is read at. 14 is the tile set's maximum, so it carries
# the full road and path network; lower zooms drop minor ways entirely.
DETAIL_Z = 14

EARTH_R_M = 6371008.8


# ══════════════════════════════════════════════════════════════════
#  Minimal Mapbox Vector Tile decoder
# ══════════════════════════════════════════════════════════════════
# Wire format reference: a Tile holds Layers (field 3); a Layer holds a name
# (1), Features (2), a key table (3), a value table (4) and an extent (5); a
# Feature holds tags (2), a geometry type (3) and a command stream (4).

_GEOM_POINT, _GEOM_LINE, _GEOM_POLY = 1, 2, 3


def _varint(buf, i):
    """Read a base-128 varint. Returns (value, next_index)."""
    result = shift = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7


def _zigzag(n):
    return (n >> 1) ^ (-(n & 1))


def _fields(buf, start, end):
    """Yield (field_number, wire_type, payload_or_value, next_index)."""
    i = start
    while i < end:
        key, i = _varint(buf, i)
        fnum, wtype = key >> 3, key & 0x07
        if wtype == 0:                              # varint
            val, i = _varint(buf, i)
            yield fnum, wtype, val, i
        elif wtype == 2:                            # length-delimited
            ln, i = _varint(buf, i)
            yield fnum, wtype, (i, i + ln), i + ln
            i += ln
        elif wtype == 5:                            # 32-bit
            yield fnum, wtype, (i, i + 4), i + 4
            i += 4
        elif wtype == 1:                            # 64-bit
            yield fnum, wtype, (i, i + 8), i + 8
            i += 8
        else:                                       # groups: not used by MVT
            raise ValueError(f"unsupported wire type {wtype}")


def _decode_value(buf, start, end):
    """A Layer value is a one-of; return whichever field is present."""
    import struct
    for fnum, wtype, payload, _ in _fields(buf, start, end):
        if fnum == 1 and wtype == 2:
            s, e = payload
            return bytes(buf[s:e]).decode("utf-8", "replace")
        if fnum == 2 and wtype == 5:
            s, e = payload
            return struct.unpack("<f", bytes(buf[s:e]))[0]
        if fnum == 3 and wtype == 1:
            s, e = payload
            return struct.unpack("<d", bytes(buf[s:e]))[0]
        if fnum in (4, 5) and wtype == 0:
            return payload
        if fnum == 6 and wtype == 0:
            return _zigzag(payload)
        if fnum == 7 and wtype == 0:
            return bool(payload)
    return None


def _decode_geometry(buf, start, end, extent, z, tx, ty):
    """Decode a command stream into rings of (lon, lat) in degrees."""
    i = start
    x = y = 0
    rings, cur = [], []
    scale = 1.0 / extent

    while i < end:
        cmd_int, i = _varint(buf, i)
        cmd, count = cmd_int & 0x07, cmd_int >> 3

        if cmd == 7:                                # ClosePath
            if cur:
                cur.append(cur[0])
            continue

        for _ in range(count):
            dx, i = _varint(buf, i)
            dy, i = _varint(buf, i)
            x += _zigzag(dx)
            y += _zigzag(dy)

            # Tile-local units -> world mercator fraction -> lon/lat.
            wx = (tx + x * scale) / (1 << z)
            wy = (ty + y * scale) / (1 << z)
            lon = wx * 360.0 - 180.0
            lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * wy))))

            if cmd == 1:                            # MoveTo starts a new ring
                if cur:
                    rings.append(cur)
                cur = [(lon, lat)]
            else:                                   # LineTo extends it
                cur.append((lon, lat))

    if cur:
        rings.append(cur)
    return rings


@dataclass
class Feature:
    layer: str
    kind:  int                       # 1 point, 2 line, 3 polygon
    props: dict
    rings: list                      # list of [(lon, lat), ...]

    @property
    def name(self):
        return self.props.get("name") or self.props.get("name:en") or ""

    @property
    def cls(self):
        return self.props.get("class", "")

    def first_point(self):
        for r in self.rings:
            if r:
                return r[0]
        return None


def decode_tile(raw, z, tx, ty, wanted=None):
    """Decode one tile's bytes into Features. `wanted` filters layer names."""
    if not raw:
        return []
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    elif raw[:1] == b"\x78":
        raw = zlib.decompress(raw)
    buf = memoryview(raw)
    out = []

    for fnum, wtype, payload, _ in _fields(buf, 0, len(buf)):
        if fnum != 3 or wtype != 2:
            continue
        ls, le = payload

        name, extent = "", 4096
        keys, values, feat_spans = [], [], []
        for lf, lw, lp, _ in _fields(buf, ls, le):
            if lf == 1 and lw == 2:
                s, e = lp
                name = bytes(buf[s:e]).decode("utf-8", "replace")
            elif lf == 5 and lw == 0:
                extent = lp
            elif lf == 3 and lw == 2:
                s, e = lp
                keys.append(bytes(buf[s:e]).decode("utf-8", "replace"))
            elif lf == 4 and lw == 2:
                values.append(_decode_value(buf, *lp))
            elif lf == 2 and lw == 2:
                feat_spans.append(lp)

        if wanted and name not in wanted:
            continue

        for fs, fe in feat_spans:
            tags, kind, geom = [], 0, None
            for ff, fw, fp, _ in _fields(buf, fs, fe):
                if ff == 2 and fw == 2:
                    s, e = fp
                    j = s
                    while j < e:
                        v, j = _varint(buf, j)
                        tags.append(v)
                elif ff == 3 and fw == 0:
                    kind = fp
                elif ff == 4 and fw == 2:
                    geom = fp

            props = {}
            for a in range(0, len(tags) - 1, 2):
                ki, vi = tags[a], tags[a + 1]
                if ki < len(keys) and vi < len(values):
                    props[keys[ki]] = values[vi]

            rings = (_decode_geometry(buf, geom[0], geom[1], extent, z, tx, ty)
                     if geom else [])
            out.append(Feature(name, kind, props, rings))

    return out


# ══════════════════════════════════════════════════════════════════
#  Geodesy
# ══════════════════════════════════════════════════════════════════
def haversine(a, b):
    """Great-circle metres between two (lon, lat) points."""
    lon1, lat1 = a
    lon2, lat2 = b
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R_M * math.asin(min(1.0, math.sqrt(h)))


def bearing(a, b):
    """Initial compass bearing in degrees from a to b."""
    lon1, lat1 = a
    lon2, lat2 = b
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


_COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def project(origin, bearing_deg, distance_m):
    """Point reached by travelling `distance_m` on `bearing_deg` from origin.

    The inverse of bearing()/haversine(), which is what turns "the fort is
    2 km to my southwest" into a coordinate: walk the reverse bearing back
    from the fort and you are standing at the answer.
    """
    lon1, lat1 = origin
    d = distance_m / EARTH_R_M
    th = math.radians(bearing_deg)
    p1 = math.radians(lat1)
    l1 = math.radians(lon1)
    p2 = math.asin(math.sin(p1) * math.cos(d) +
                   math.cos(p1) * math.sin(d) * math.cos(th))
    l2 = l1 + math.atan2(math.sin(th) * math.sin(d) * math.cos(p1),
                         math.cos(d) - math.sin(p1) * math.sin(p2))
    return (math.degrees(l2), math.degrees(p2))


def intersect_bearings(p1, bearing1, p2, bearing2, max_km=80.0):
    """Where two lines of position cross.

    Each landmark is seen on a bearing FROM the observer, so the observer lies
    along the reverse bearing from that landmark. Two such rays intersect at
    the observer. Planar maths in a local metric frame is accurate well past
    the distance anyone can see.

    Returns the crossing point, or None if the rays are near-parallel or the
    crossing is behind an observer / implausibly far.
    """
    ref_lat = (p1[1] + p2[1]) / 2.0
    mx = 111320.0 * max(0.05, math.cos(math.radians(ref_lat)))
    my = 110540.0

    def to_xy(p):
        return (p[0] * mx, p[1] * my)

    x1, y1 = to_xy(p1)
    x2, y2 = to_xy(p2)

    # Compass bearing -> unit vector with x east, y north.
    def vec(deg):
        r = math.radians((deg + 180.0) % 360.0)     # reverse: landmark -> user
        return (math.sin(r), math.cos(r))

    dx1, dy1 = vec(bearing1)
    dx2, dy2 = vec(bearing2)

    den = dx1 * dy2 - dy1 * dx2
    if abs(den) < 1e-6:
        return None                                  # bearings too alike

    t = ((x2 - x1) * dy2 - (y2 - y1) * dx2) / den
    s = ((x2 - x1) * dy1 - (y2 - y1) * dx1) / den
    if t < 0 or s < 0:
        return None                                  # crossing is behind
    if t > max_km * 1000.0 or s > max_km * 1000.0:
        return None                                  # implausibly far

    return ((x1 + t * dx1) / mx, (y1 + t * dy1) / my)


def centroid(points):
    """Mean position, and the worst distance from it to any input — the
    honest uncertainty radius when several sightings disagree."""
    if not points:
        return None, 0.0
    lon = sum(p[0] for p in points) / len(points)
    lat = sum(p[1] for p in points) / len(points)
    c = (lon, lat)
    spread = max((haversine(c, p) for p in points), default=0.0)
    return c, spread


def compass(deg):
    return _COMPASS[int((deg + 11.25) % 360 / 22.5)]


def human_distance(m):
    if m < 1000:
        return f"{int(round(m / 10.0) * 10)} m"
    return f"{m / 1000.0:.1f} km"


def deg_to_tile(lon, lat, z):
    n = 1 << z
    xt = (lon + 180.0) / 360.0 * n
    lat_r = math.radians(max(-85.05112878, min(85.05112878, lat)))
    yt = (1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n
    return xt, yt


def tiles_covering(lon, lat, radius_m, z=DETAIL_Z):
    """Every z-tile touching a square of `radius_m` around a point."""
    dlat = math.degrees(radius_m / EARTH_R_M)
    coslat = max(0.01, math.cos(math.radians(lat)))
    dlon = dlat / coslat

    x0, y1 = deg_to_tile(lon - dlon, lat - dlat, z)
    x1, y0 = deg_to_tile(lon + dlon, lat + dlat, z)
    n = 1 << z
    out = []
    for tx in range(max(0, int(x0)), min(n - 1, int(x1)) + 1):
        for ty in range(max(0, int(y0)), min(n - 1, int(y1)) + 1):
            out.append((tx, ty))
    return out


# ══════════════════════════════════════════════════════════════════
#  Tile source
# ══════════════════════════════════════════════════════════════════
class TileStore:
    """Thread-safe reader with a small LRU, since routing hits the same
    handful of tiles repeatedly."""

    def __init__(self, path=MBTILES_PATH, cache_size=96):
        self.path = path
        self.ok = False
        self._lock = threading.Lock()
        self._conn = None
        self._cache = {}
        self._order = []
        self._cache_size = cache_size
        try:
            import os
            if os.path.exists(path):
                self._conn = sqlite3.connect(path, check_same_thread=False)
                self.ok = True
        except Exception:
            self.ok = False

    def raw(self, z, x, y):
        if not self._conn:
            return None
        flipped = (1 << z) - 1 - y
        with self._lock:
            row = self._conn.execute(
                "SELECT tile_data FROM tiles "
                "WHERE zoom_level=? AND tile_column=? AND tile_row=?",
                (z, x, flipped)).fetchone()
        return row[0] if row else None

    def features(self, z, x, y, layers):
        key = (z, x, y, tuple(sorted(layers)))
        with self._lock:
            if key in self._cache:
                return self._cache[key]

        feats = decode_tile(self.raw(z, x, y), z, x, y, wanted=set(layers))

        with self._lock:
            self._cache[key] = feats
            self._order.append(key)
            while len(self._order) > self._cache_size:
                self._cache.pop(self._order.pop(0), None)
        return feats

    def area(self, lon, lat, radius_m, layers, z=DETAIL_Z):
        out = []
        for tx, ty in tiles_covering(lon, lat, radius_m, z):
            out.extend(self.features(z, tx, ty, layers))
        return out


STORE = TileStore()


# ══════════════════════════════════════════════════════════════════
#  Routing
# ══════════════════════════════════════════════════════════════════
# Cost multipliers per OpenMapTiles transportation class. Below 1.0 means
# "prefer this"; a high number means "only if there is nothing else".
#
# These are whitelists, not defaults with exceptions. The layer also carries
# rail, aerialway, ferry and construction geometry, and an unknown class
# silently inheriting a walkable cost is how you route a casualty down a live
# railway line. Anything not named here is not routed over.
_FOOT_COST = {
    "path": 0.9, "footway": 0.9, "pedestrian": 0.9, "steps": 1.6,
    "track": 1.0, "service": 1.1, "minor": 1.2, "tertiary": 1.3,
    "secondary": 1.5, "primary": 1.8, "trunk": 3.0, "motorway": 12.0,
}
_VEHICLE_COST = {
    "motorway": 0.7, "trunk": 0.8, "primary": 0.9, "secondary": 1.0,
    "tertiary": 1.1, "minor": 1.3, "service": 1.6, "track": 2.5,
}

# Present in the layer but never routable, tracked so the survey can warn
# about them rather than pretend they are not there.
_NON_ROUTABLE = {"rail", "transit", "ferry", "aerialway", "cable_car",
                 "funicular", "gondola", "mixed_lift", "raceway", "pier"}

# How close two vertices must be to count as the same junction, in metres.
# Vector tiles quantise coordinates to ~0.6 m at z14 and clip every way at the
# tile edge, so the two halves of one road arrive as separate features whose
# shared vertex differs slightly. 3 m absorbs that without welding genuinely
# distinct parallel ways together.
_NODE_TOL_M = 3.0


class _NodeIndex:
    """Interns vertices into shared junction ids.

    Rounding to a fixed grid — the obvious approach — silently fails: two
    points 10 cm apart still land in different cells when they straddle a
    boundary, which is what fragmented this graph into 3754 pieces. So cells
    are only a lookup accelerator here; membership is decided by real distance
    against the 3x3 neighbourhood, which cannot miss a candidate within `tol`.

    Level ('', 'bridge', 'tunnel') keeps a bridge deck from fusing with the
    road running underneath it. Those genuinely do share a horizontal
    position, and connecting them would route someone off a viaduct. A bridge
    still joins its own approach ramps, because that contact happens at the
    bridge way's terminal vertices, which are allowed to cross levels.
    """

    def __init__(self, ref_lat, tol_m=_NODE_TOL_M):
        self.tol = tol_m
        self._mx = 111320.0 * max(0.05, math.cos(math.radians(ref_lat)))
        self._my = 110540.0
        self._buckets = {}
        self.points = []

    def _xy(self, pt):
        return pt[0] * self._mx, pt[1] * self._my

    def intern(self, pt, level="", terminal=False):
        x, y = self._xy(pt)
        cx, cy = int(x // self.tol), int(y // self.tol)

        best, best_d = None, self.tol
        for gx in (cx - 1, cx, cx + 1):
            for gy in (cy - 1, cy, cy + 1):
                for (px, py, plevel, pterm, idx) in self._buckets.get((gx, gy), ()):
                    if plevel != level and not (terminal or pterm):
                        continue          # different deck level, mid-span
                    if plevel != level and "" not in (plevel, level):
                        continue          # bridge never fuses with tunnel
                    d = math.hypot(px - x, py - y)
                    if d < best_d:
                        best, best_d = idx, d
        if best is not None:
            return best

        idx = len(self.points)
        self.points.append(pt)
        self._buckets.setdefault((cx, cy), []).append(
            (x, y, level, terminal, idx))
        return idx


def _passable(props, profile):
    access = str(props.get("access", "") or "")
    if access in ("no", "private"):
        return False
    if profile == "foot":
        if str(props.get("foot", "") or "") == "no":
            return False
    else:
        if str(props.get("motor_vehicle", "") or "") == "no":
            return False
    return True


@dataclass
class RouteStep:
    distance_m: float
    bearing_deg: float
    name: str
    cls: str
    hazard: str = ""


@dataclass
class Route:
    found:       bool
    distance_m:  float = 0.0
    direct_m:    float = 0.0
    points:      list = field(default_factory=list)   # [(lon,lat), ...]
    steps:       list = field(default_factory=list)
    crossings:   list = field(default_factory=list)   # water/river crossings
    profile:     str = "foot"
    note:        str = ""
    walk_on_m:   float = 0.0        # off-network distance to reach the route

    @property
    def walk_hours(self):
        """Naismith's base rate: 4 km/h, before terrain, load or fatigue.
        Add an hour per 600 m of ascent — which these tiles cannot tell you."""
        return self.distance_m / 4000.0

    @property
    def drive_hours(self):
        return self.distance_m / 35000.0        # 35 km/h door to door

    def duration_phrase(self):
        if self.profile == "foot":
            h = self.walk_hours
            if h < 1.0:
                return f"about {int(round(h * 60))} min on foot"
            return f"roughly {h:.1f} h on foot at a steady 4 km/h"
        h = self.drive_hours
        if h < 1.0:
            return f"about {int(round(h * 60))} min driving"
        return f"roughly {h:.1f} h driving"

    def summary(self):
        if not self.found:
            return self.note or "No route found."
        detour = (self.distance_m / self.direct_m) if self.direct_m else 1.0
        s = (f"{human_distance(self.distance_m)} by {self.profile} "
             f"({human_distance(self.direct_m)} straight line, "
             f"{detour:.1f}x detour) — {self.duration_phrase()}.")
        if self.walk_on_m >= 100:
            s += (f" Note the route starts {human_distance(self.walk_on_m)} "
                  "from you across open ground.")
        if self.crossings:
            s += f" Crosses {len(self.crossings)} watercourse(s)."
        return s


class Router:
    """Builds a road graph on demand from the tiles around the two endpoints,
    then runs Dijkstra over it. The graph is never persisted — for a 5–20 km
    query it takes well under a second to rebuild, and a stale graph in a
    survival context is worse than a slow one."""

    def __init__(self, store=STORE):
        self.store = store

    def _build(self, lon, lat, radius_m, profile):
        """Returns (graph, index). Graph maps node id -> list of edges."""
        costs = _FOOT_COST if profile == "foot" else _VEHICLE_COST
        idx = _NodeIndex(lat)
        graph = {}
        feats = self.store.area(lon, lat, radius_m, ["transportation"])

        for f in feats:
            if f.kind != _GEOM_LINE or not _passable(f.props, profile):
                continue
            mult = costs.get(f.cls)
            if mult is None:            # rail, ferry, aerialway, construction…
                continue
            brunnel = str(f.props.get("brunnel", "") or "")
            level = brunnel if brunnel in ("bridge", "tunnel") else ""

            for ring in f.rings:
                last = len(ring) - 1
                ids = [idx.intern(p, level, terminal=(i == 0 or i == last))
                       for i, p in enumerate(ring)]
                for i in range(last):
                    na, nb = ids[i], ids[i + 1]
                    if na == nb:
                        continue
                    d = haversine(ring[i], ring[i + 1])
                    if d <= 0:
                        continue
                    w = d * mult
                    graph.setdefault(na, []).append((nb, w, d, f, brunnel))
                    graph.setdefault(nb, []).append((na, w, d, f, brunnel))

        self._stitch(graph, idx)
        return graph, idx

    @staticmethod
    def _stitch(graph, idx, tol_m=12.0):
        """Connect dangling ends that sit on another way but share no vertex.

        Roads meet at T-junctions far more often than they meet end-to-end,
        and a vector tile only guarantees a shared vertex when the source data
        happened to have one. Without this pass the side road simply stops
        short of the road it joins, and the graph shatters — measured here at
        3540 disconnected pieces across one 17 km query.

        Each dangling end is projected onto nearby segments; if it lands on
        one within `tol_m`, that segment is split at the projection and the
        two are joined. Deck level is respected, so a slip road never fuses
        with the carriageway passing beneath it.
        """
        ref_lat = idx.points[next(iter(graph))][1] if graph else 0.0
        mx = 111320.0 * max(0.05, math.cos(math.radians(ref_lat)))
        my = 110540.0
        cell = max(tol_m, 20.0)

        def xy(n):
            p = idx.points[n]
            return p[0] * mx, p[1] * my

        # Bucket every segment by the cells its bounding box touches.
        buckets = {}
        for u, edges in graph.items():
            for (v, w, d, feat, brunnel) in edges:
                if u >= v:                    # store each undirected edge once
                    continue
                ux, uy = xy(u)
                vx, vy = xy(v)
                for cx in range(int(min(ux, vx) // cell), int(max(ux, vx) // cell) + 1):
                    for cy in range(int(min(uy, vy) // cell), int(max(uy, vy) // cell) + 1):
                        buckets.setdefault((cx, cy), []).append((u, v))

        def drop(a, b):
            graph[a] = [e for e in graph[a] if e[0] != b]

        def link(a, b, dist, feat, brunnel, mult):
            graph.setdefault(a, []).append((b, dist * mult, dist, feat, brunnel))
            graph.setdefault(b, []).append((a, dist * mult, dist, feat, brunnel))

        dangling = [n for n, e in graph.items() if len(e) == 1]
        joined = 0

        for dn in dangling:
            if len(graph.get(dn, ())) != 1:
                continue                       # already stitched via a split
            px, py = xy(dn)
            cx, cy = int(px // cell), int(py // cell)

            best = None                        # (perp, u, v, t)
            for gx in (cx - 1, cx, cx + 1):
                for gy in (cy - 1, cy, cy + 1):
                    for (u, v) in buckets.get((gx, gy), ()):
                        if dn in (u, v):
                            continue
                        ux, uy = xy(u)
                        vx, vy = xy(v)
                        ex, ey = vx - ux, vy - uy
                        L2 = ex * ex + ey * ey
                        if L2 <= 0:
                            continue
                        t = ((px - ux) * ex + (py - uy) * ey) / L2
                        if not (0.0 <= t <= 1.0):
                            continue           # projection is off the segment
                        perp = math.hypot(px - (ux + t * ex), py - (uy + t * ey))
                        if perp <= tol_m and (best is None or perp < best[0]):
                            best = (perp, u, v, t)

            if best is None:
                continue
            perp, u, v, t = best

            edge = next((e for e in graph.get(u, ()) if e[0] == v), None)
            if edge is None:
                continue                       # split away by an earlier pass
            _, w, d, feat, brunnel = edge
            mult = (w / d) if d else 1.0

            ux, uy = xy(u)
            vx, vy = xy(v)
            proj = ((ux + t * (vx - ux)) / mx, (uy + t * (vy - uy)) / my)
            level = brunnel if brunnel in ("bridge", "tunnel") else ""
            pid = idx.intern(proj, level, terminal=True)

            if pid not in (u, v):
                drop(u, v)
                drop(v, u)
                link(u, pid, d * t, feat, brunnel, mult)
                link(pid, v, d * (1.0 - t), feat, brunnel, mult)
            link(dn, pid, max(perp, 0.5), feat, brunnel, mult)
            joined += 1

        return joined

    @staticmethod
    def _components(graph):
        """Node id -> component id, plus component sizes."""
        comp_of, sizes = {}, []
        for seed in graph:
            if seed in comp_of:
                continue
            ci = len(sizes)
            stack, n = [seed], 0
            while stack:
                u = stack.pop()
                if u in comp_of:
                    continue
                comp_of[u] = ci
                n += 1
                for v, *_ in graph.get(u, ()):
                    if v not in comp_of:
                        stack.append(v)
            sizes.append(n)
        return comp_of, sizes

    def _snap_pair(self, graph, idx, start, end, max_m=2500.0):
        """Snap both endpoints into one connected component.

        Snapping each end to its individually-nearest node is the obvious
        approach and it is wrong: an OSM extract is full of orphan driveway
        stubs, and the closest node to a campus address is routinely a 3-node
        fragment that connects to nothing. Choosing the component that
        minimises the *combined* walk-on distance guarantees the pair is
        reachable, which is the only property the caller actually needs.
        """
        comp_of, sizes = self._components(graph)
        best = {}                      # component -> [s_node, s_d, e_node, e_d]
        for n in graph:
            p = idx.points[n]
            ci = comp_of[n]
            rec = best.get(ci)
            if rec is None:
                rec = [None, float("inf"), None, float("inf")]
                best[ci] = rec
            ds = haversine(p, start)
            if ds < rec[1]:
                rec[0], rec[1] = n, ds
            de = haversine(p, end)
            if de < rec[3]:
                rec[2], rec[3] = n, de

        viable = [(rec[1] + rec[3], ci, rec) for ci, rec in best.items()
                  if rec[1] <= max_m and rec[3] <= max_m]
        if not viable:
            closest = min((rec[1] for rec in best.values()), default=float("inf"))
            return None, None, closest, 0

        viable.sort()
        _, ci, rec = viable[0]
        return rec[0], rec[2], max(rec[1], rec[3]), sizes[ci]

    def route(self, start, end, profile="foot"):
        """start/end are (lon, lat). Returns a Route."""
        direct = haversine(start, end)

        if not self.store.ok:
            return Route(False, direct_m=direct, profile=profile,
                         note="No offline map data — see MAP_SETUP.md.")

        # Street-level routing cost grows with the square of the distance,
        # because the graph is every z14 tile around the line. Refuse early
        # and usefully rather than locking the app up building a graph that
        # would take hours and not fit in memory.
        if direct > MAX_ROUTE_KM * 1000.0:
            return Route(False, direct_m=direct, profile=profile,
                         note=(f"{human_distance(direct)} apart — beyond the "
                               f"{MAX_ROUTE_KM:.0f} km limit for turn-by-turn "
                               "routing on this map. Distance, bearing and the "
                               "towns along the way are given instead."))

        # Cover both endpoints plus half again, so the graph includes any
        # sensible detour rather than dead-ending at the bbox edge.
        mid = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
        radius = max(1200.0, direct * 0.75 + 1500.0)
        graph, idx = self._build(mid[0], mid[1], radius, profile)

        if not graph:
            return Route(False, direct_m=direct, profile=profile,
                         note=("No mapped roads or paths within "
                               f"{human_distance(radius)} of this line. "
                               "This is trackless ground — navigate by bearing."))

        s_node, e_node, walk_on, comp_size = self._snap_pair(graph, idx, start, end)
        if s_node is None:
            return Route(False, direct_m=direct, profile=profile,
                         note=(f"Nearest mapped way is {human_distance(walk_on)} "
                               "away — you are off the network. Navigate by "
                               "bearing until you reach a track."))

        # Dijkstra.
        dist = {s_node: 0.0}
        prev = {}
        seen = set()
        pq = [(0.0, s_node)]
        while pq:
            d, u = heapq.heappop(pq)
            if u in seen:
                continue
            seen.add(u)
            if u == e_node:
                break
            for v, w, real_d, feat, brunnel in graph.get(u, ()):
                nd = d + w
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = (u, real_d, feat, brunnel)
                    heapq.heappush(pq, (nd, v))

        if e_node not in dist:
            return Route(False, direct_m=direct, profile=profile,
                         note=("The mapped network does not connect these two "
                               "points. Travel by bearing, or pick a "
                               "destination on the same road system."))

        # Walk the chain back and merge consecutive segments of the same way.
        chain = []
        cur = e_node
        while cur != s_node:
            u, real_d, feat, brunnel = prev[cur]
            chain.append((cur, real_d, feat, brunnel))
            cur = u
        chain.reverse()

        pts = [idx.points[s_node]]
        total = 0.0
        steps, crossings = [], []
        run_d, run_feat = 0.0, None

        for n, real_d, feat, brunnel in chain:
            ll = idx.points[n]
            pts.append(ll)
            total += real_d
            if brunnel == "ford":
                crossings.append({"lon": ll[0], "lat": ll[1],
                                  "kind": "ford", "name": feat.name})
            if run_feat is not None and (feat.name, feat.cls) != (run_feat.name, run_feat.cls):
                steps.append(RouteStep(run_d, 0.0, run_feat.name, run_feat.cls))
                run_d = 0.0
            run_feat = feat
            run_d += real_d
        if run_feat is not None:
            steps.append(RouteStep(run_d, 0.0, run_feat.name, run_feat.cls))

        # Fill in each leg's heading and street name now that the polyline is
        # complete. Names live in a separate `transportation_name` layer, so
        # they have to be matched back onto the geometry by position.
        named = self._named_ways(pts)
        acc = 0.0
        for st in steps:
            i0 = _index_at(pts, acc)
            i1 = _index_at(pts, acc + st.distance_m)
            if i1 > i0:
                st.bearing_deg = bearing(pts[i0], pts[i1])
            mid = pts[_index_at(pts, acc + st.distance_m / 2.0)]
            if not st.name:
                st.name = _match_name(named, mid, st.cls)
            acc += st.distance_m

        r = Route(True, distance_m=total, direct_m=direct, points=pts,
                  steps=[s for s in steps if s.distance_m >= 25.0],
                  crossings=crossings, profile=profile, walk_on_m=walk_on)

        # Water the route touches but that is not tagged as a ford is worth
        # flagging separately — an unbridged river is the classic survival trap.
        r.crossings += self._water_on_line(pts)
        return r

    def _named_ways(self, pts):
        """Every named way near the route, as (point, name, class) samples."""
        if not pts:
            return []
        mid = pts[len(pts) // 2]
        span = max(1500.0, haversine(pts[0], pts[-1]) * 0.8)
        out = []
        for f in self.store.area(mid[0], mid[1], span, ["transportation_name"]):
            if not f.name:
                continue
            for ring in f.rings:
                # Sampling every other vertex is plenty at these tolerances
                # and keeps the match loop cheap on long routes.
                for p in ring[::2]:
                    out.append((p, f.name, f.cls))
        return out

    def _water_on_line(self, pts, tol_m=35.0):
        if len(pts) < 2:
            return []
        mid = pts[len(pts) // 2]
        span = haversine(pts[0], pts[-1])
        feats = self.store.area(mid[0], mid[1], max(1000.0, span), ["waterway"])
        hits = []
        for f in feats:
            if f.kind != _GEOM_LINE:
                continue
            if str(f.props.get("brunnel", "") or "") in ("bridge", "tunnel"):
                continue
            if f.cls not in ("river", "stream", "canal"):
                continue
            for ring in f.rings:
                for wa, wb in zip(ring, ring[1:]):
                    for pa, pb in zip(pts, pts[1:]):
                        x = _segments_cross(pa, pb, wa, wb)
                        if x:
                            hits.append({"lon": x[0], "lat": x[1],
                                         "kind": f.cls, "name": f.name})
                            break
                    if len(hits) > 6:
                        return hits
        return hits


def _match_name(named, point, cls, tol_m=45.0):
    """Nearest named way to a point, preferring one of the same road class."""
    best, best_d = "", tol_m
    best_same, best_same_d = "", tol_m
    for p, name, ncls in named:
        d = haversine(p, point)
        if d < best_d:
            best, best_d = name, d
        if ncls == cls and d < best_same_d:
            best_same, best_same_d = name, d
    return best_same or best


def _index_at(pts, target_m):
    acc = 0.0
    for i in range(len(pts) - 1):
        acc += haversine(pts[i], pts[i + 1])
        if acc >= target_m:
            return i + 1
    return len(pts) - 1


def _segments_cross(p1, p2, p3, p4):
    """Planar segment intersection — fine at these scales."""
    x1, y1 = p1; x2, y2 = p2; x3, y3 = p3; x4, y4 = p4
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-14:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    u = ((x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2)) / den
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    return None


ROUTER_GEO = Router()


# ══════════════════════════════════════════════════════════════════
#  "What is around me"
# ══════════════════════════════════════════════════════════════════
# POI classes that matter when things have gone wrong, in priority order.
_LIFELINE_POI = {
    "hospital": "medical", "clinic": "medical", "doctors": "medical",
    "pharmacy": "medical", "police": "rescue", "fire_station": "rescue",
    "drinking_water": "water", "water": "water", "shelter": "shelter",
    "lodging": "shelter", "fuel": "supplies", "grocery": "supplies",
    "convenience": "supplies", "supermarket": "supplies",
    "telephone": "comms", "post": "comms",
}


def _near_list(origin, feats, limit, want=None, named_only=False):
    out = []
    for f in feats:
        pt = f.first_point()
        if not pt:
            continue
        if named_only and not f.name:
            continue
        if want and f.cls not in want:
            continue
        d = haversine(origin, pt)
        out.append({
            "name": f.name or f.cls or f.layer,
            "class": f.cls,
            "layer": f.layer,
            "lon": pt[0], "lat": pt[1],
            "distance_m": d,
            "bearing": compass(bearing(origin, pt)),
        })
    out.sort(key=lambda r: r["distance_m"])

    # One entry per name, so a long river split across tiles lists once.
    seen, dedup = set(), []
    for r in out:
        k = (r["name"], r["class"])
        if k in seen:
            continue
        seen.add(k)
        dedup.append(r)
        if len(dedup) >= limit:
            break
    return dedup


def survey(lon, lat, radius_m=6000.0):
    """Everything worth knowing about a position, from the tiles alone."""
    origin = (lon, lat)
    result = {
        "lon": lon, "lat": lat, "radius_m": radius_m,
        "ok": STORE.ok,
        "settlements": [], "water": [], "lifelines": [],
        "roads": [], "peaks": [], "terrain": [], "notes": [],
    }
    if not STORE.ok:
        result["notes"].append("No offline map data — see MAP_SETUP.md.")
        return result

    wide = STORE.area(lon, lat, max(radius_m, 25000.0), ["place"])
    result["settlements"] = _near_list(
        origin, wide, 6, named_only=True,
        want={"city", "town", "village", "hamlet", "suburb", "isolated_dwelling"})

    near = STORE.area(lon, lat, radius_m,
                      ["waterway", "water_name", "poi", "transportation_name",
                       "mountain_peak", "landcover"])

    result["water"] = _near_list(
        origin, [f for f in near if f.layer in ("waterway", "water_name")],
        6, want={"river", "stream", "canal", "lake", "pond", "reservoir",
                 "spring", "drain"})

    poi = [f for f in near if f.layer == "poi" and f.cls in _LIFELINE_POI]
    result["lifelines"] = [
        dict(r, role=_LIFELINE_POI.get(r["class"], "other"))
        for r in _near_list(origin, poi, 8)
    ]

    result["roads"] = _near_list(
        origin, [f for f in near if f.layer == "transportation_name"],
        5, named_only=True)

    peaks = [f for f in near if f.layer == "mountain_peak"]
    result["peaks"] = [
        dict(r, ele=_ele(f))
        for r, f in zip(_near_list(origin, peaks, 3, named_only=True), peaks)
    ]

    cover = {}
    for f in near:
        if f.layer == "landcover" and f.cls:
            cover[f.cls] = cover.get(f.cls, 0) + 1
    result["terrain"] = [c for c, _ in sorted(cover.items(),
                                              key=lambda kv: -kv[1])[:4]]

    if not result["settlements"]:
        result["notes"].append(
            "No mapped settlement within 25 km — treat this as remote terrain.")
    if not result["water"]:
        result["notes"].append(
            f"No mapped watercourse within {human_distance(radius_m)}.")
    if not result["roads"]:
        result["notes"].append(
            "No named road nearby — any track you find is unmapped.")
    return result


def find_place(name, near, radius_m=40000.0, limit=5):
    """Offline gazetteer: resolve a place name to coordinates.

    Searches only the tiles around `near`, so it answers "the Katpadi near me"
    rather than "some Katpadi in India". Ranking prefers an exact name match,
    then a bigger settlement class, then proximity — a user asking for a town
    means the town, not a shop that happens to share its name.
    """
    if not STORE.ok or not name:
        return []

    want = name.strip().lower()
    if not want:
        return []

    rank = {"city": 0, "town": 1, "suburb": 2, "village": 3, "quarter": 4,
            "hamlet": 5, "neighbourhood": 6, "isolated_dwelling": 7}
    # All layers in one sweep. Asking for them one at a time re-decodes every
    # tile once per layer, which turned a 40 km lookup into a nine-second wait.
    layers = ["place", "poi", "transportation_name", "water_name",
              "mountain_peak", "park", "aerodrome_label"]

    # Widen only as needed — most searches are for somewhere close by, and the
    # innermost ring usually answers before the expensive rings are touched.
    for ring in (5000.0, 15000.0, radius_m):
        if ring > radius_m:
            break
        hits = []
        for f in STORE.area(near[0], near[1], ring, layers):
            nm = f.name
            if not nm:
                continue
            low = nm.lower()
            if want == low:
                score = 0
            elif low.startswith(want):
                score = 1
            elif want.startswith(low) and len(low) >= 5:
                # A stored name may be shorter than the query — "Vellore Fort"
                # should still find "Vellore". But a very short name must not
                # swallow a longer query, or searching "Vita" returns "VIT".
                score = 1
            elif want in low:
                score = 2
            else:
                continue
            pt = f.first_point()
            if not pt:
                continue
            d = haversine(near, pt)
            hits.append({
                "name": nm,
                "class": f.cls,
                "layer": f.layer,
                "lon": pt[0], "lat": pt[1],
                "distance_m": d,
                "bearing": compass(bearing(near, pt)),
                "_rank": (score, rank.get(f.cls, 8), d),
            })

        hits.sort(key=lambda h: h["_rank"])
        exact = hits and hits[0]["_rank"][0] == 0

        out, seen = [], set()
        for h in hits:
            key = h["name"].lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(h)
            if len(out) >= limit:
                break

        # Stop early only on an exact name match. A partial hit close by is
        # usually the wrong thing — searching "Arcot" finds "Arcot Road" a few
        # km out long before the town itself, and the town is what was meant.
        if out and (exact or ring >= radius_m):
            for h in out:
                h.pop("_rank", None)
            return out
    return []


# ══════════════════════════════════════════════════════════════════
#  Nationwide gazetteer
# ══════════════════════════════════════════════════════════════════
# find_place() only searches around a point, which is right for "the station
# near me" but wrong for "pull up a map of Howrah" — that answered "not on the
# offline map" for a city 1500 km away that was in the tiles the whole time.
#
# Settlement names exist at low zoom, so the entire country can be indexed by
# decoding the `place` layer of every z7 tile: 120 tiles, ~0.9 s, 784 named
# places. Built once on demand and kept.
_GAZETTEER = {}

_PLACE_RANK = {"country": 0, "state": 1, "city": 2, "town": 3, "suburb": 4,
               "village": 5, "quarter": 6, "hamlet": 7, "neighbourhood": 8,
               "isolated_dwelling": 9}


def gazetteer(z: int = 7) -> dict:
    """name(lower) -> list of {name, class, lon, lat}, for the whole tile set."""
    if z in _GAZETTEER:
        return _GAZETTEER[z]
    index = {}
    if STORE.ok and STORE._conn is not None:
        try:
            rows = STORE._conn.execute(
                "SELECT tile_column, tile_row FROM tiles WHERE zoom_level=?",
                (z,)).fetchall()
        except Exception:
            rows = []
        n = 1 << z
        for col, row in rows:
            y = n - 1 - row                     # stored TMS, addressed XYZ
            for f in STORE.features(z, col, y, ["place"]):
                pt = f.first_point()
                if not f.name or not pt:
                    continue
                key = f.name.lower()
                entry = {"name": f.name, "class": f.cls,
                         "lon": pt[0], "lat": pt[1]}
                bucket = index.setdefault(key, [])
                # Tiles overlap at their edges, so the same settlement can
                # appear several times; keep one per name+class.
                if not any(e["class"] == f.cls for e in bucket):
                    bucket.append(entry)
    _GAZETTEER[z] = index
    return index


def _qualified_lookup(want, near, limit):
    """Resolve '<place> <city>' by using the city as the anchor.

    People write "VIT Vellore" or "Gandhi Road Chennai", where the trailing
    word names the settlement and the rest names something inside it. No
    single map feature carries that combined string, so matching the whole
    phrase finds nothing — and the previous behaviour then silently anchored
    the rest of the journey to whatever else it could find.
    """
    head, _, tail = want.rpartition(" ")
    if not head or not tail:
        return []

    city = find_place_anywhere(tail, near, limit=1, _depth=1)
    if not city:
        return []

    anchor = (city[0]["lon"], city[0]["lat"])
    inner = find_place(head, anchor)
    if inner:
        return inner[:limit]
    # The qualifier resolved but the thing inside it did not; the settlement
    # is still a better answer than nothing, and it is where they meant.
    return city


def find_place_anywhere(name, near=None, limit=5, _depth=0):
    """Resolve a place name locally first, then across the whole tile set.

    `near` stays meaningful when given: it only breaks ties, so asking for a
    common name still prefers the one closest to you.
    """
    want = (name or "").strip().lower()
    if not want or not STORE.ok:
        return []

    # With no pin, search around where the map opens before falling back to
    # the national index. That covers campuses, stations and shops, which are
    # POIs and so never appear in the settlement gazetteer at all.
    local_anchor = near if near is not None else tuple(MAP_DEFAULT_CENTER)
    local = find_place(name, local_anchor)
    if local:
        return local

    # A short query must match exactly. Prefix-matching a three-letter string
    # against every settlement in India turned "VIT" into "Vita", a town 900 km
    # away, and every subsequent lookup was then anchored to the wrong state.
    strict = len(want) <= 4

    hits = []
    for z in (7, 8):                      # z8 adds smaller settlements
        index = gazetteer(z)
        for key, entries in index.items():
            if want == key:
                score = 0
            elif strict:
                continue
            elif key.startswith(want) or want.startswith(key):
                score = 1
            elif want in key:
                score = 2
            else:
                continue
            for e in entries:
                d = haversine(near, (e["lon"], e["lat"])) if near else 0.0
                hits.append(dict(
                    e, layer="place", distance_m=d,
                    bearing=compass(bearing(near, (e["lon"], e["lat"]))) if near else "",
                    _rank=(score, _PLACE_RANK.get(e["class"], 9), d)))
        if hits:
            break

    hits.sort(key=lambda h: h["_rank"])
    out, seen = [], set()
    for h in hits:
        k = (h["name"].lower(), h["class"])
        if k in seen:
            continue
        seen.add(k)
        h.pop("_rank", None)
        out.append(h)
        if len(out) >= limit:
            break

    # Last resort: treat the phrase as "<place> <city>". One level only, so a
    # long unmatched string cannot recurse through every suffix.
    if not out and _depth == 0 and " " in want:
        return _qualified_lookup(want, near, limit)
    return out


def _ele(f):
    for k in ("ele", "ele_ft"):
        v = f.props.get(k)
        if isinstance(v, (int, float)):
            return int(v) if k == "ele" else int(v * 0.3048)
    return None


def corridor(start, end, limit=8, band_km=60.0):
    """Major settlements lying roughly along the line from start to end.

    For a journey too long to route turn-by-turn, the sequence of cities you
    would pass is the genuinely useful answer — it is how someone would
    describe the trip anyway, and it is recoverable from the gazetteer without
    touching a single street-level tile.
    """
    total = haversine(start, end)
    if total <= 0:
        return []

    out = []
    for entries in gazetteer(7).values():
        for e in entries:
            if e["class"] not in ("city", "town"):
                continue
            p = (e["lon"], e["lat"])
            da, db = haversine(start, p), haversine(end, p)
            # Points near the line have da+db close to the total; the excess
            # is how far off-route they sit.
            detour = (da + db) - total
            if detour > band_km * 1000.0:
                continue
            out.append({"name": e["name"], "class": e["class"],
                        "lon": p[0], "lat": p[1],
                        "along_m": da, "detour_m": detour})

    out.sort(key=lambda r: r["along_m"])
    # Thin them out so the list spans the journey instead of clustering at one
    # densely-mapped end.
    if len(out) > limit:
        step = len(out) / float(limit)
        out = [out[int(i * step)] for i in range(limit)]
    return out


def coverage() -> str:
    """What the built tile set actually contains — bounds, zooms, and a sample
    of the settlements indexed, so 'is my region built?' has a real answer."""
    if not STORE.ok:
        return ("No offline map is built. See MAP_SETUP.md — one Planetiler "
                "command produces map_assets/india.mbtiles.")

    meta = {}
    try:
        meta = dict(STORE._conn.execute(
            "SELECT name, value FROM metadata").fetchall())
    except Exception:
        pass

    lines = [f"Offline map: {meta.get('name', 'unknown')}"]
    b = meta.get("bounds")
    if b:
        try:
            w, s, e, n = (float(v) for v in b.split(","))
            lines.append(f"Coverage: {s:.1f}°–{n:.1f}° N, {w:.1f}°–{e:.1f}° E")
        except Exception:
            lines.append(f"Coverage: {b}")
    lines.append(f"Zoom levels: {meta.get('minzoom', '?')}–{meta.get('maxzoom', '?')} "
                 "(street level at max)")

    idx = gazetteer(7)
    total = sum(len(v) for v in idx.values())
    by_class = {}
    for entries in idx.values():
        for e in entries:
            by_class[e["class"]] = by_class.get(e["class"], 0) + 1
    lines.append(f"Indexed settlements: {total} "
                 + ", ".join(f"{c} x{n}" for c, n in
                             sorted(by_class.items(), key=lambda kv: -kv[1])[:5]))
    lines.append("Anything inside those bounds is searchable and routable. "
                 "A missing name usually means OpenStreetMap never recorded "
                 "it, not that the region is absent.")
    return "\n".join(lines)


def brief(lon, lat, radius_m=6000.0) -> str:
    """The survey rendered as prose for a model's context window."""
    s = survey(lon, lat, radius_m)
    if not s["ok"]:
        return "POSITION: unknown — no offline map data loaded."

    L = [f"POSITION: {lat:.5f}, {lon:.5f}"]

    if s["terrain"]:
        L.append(f"GROUND COVER: {', '.join(s['terrain'])}")

    if s["settlements"]:
        parts = [f"{r['name']} ({human_distance(r['distance_m'])} {r['bearing']})"
                 for r in s["settlements"][:4]]
        L.append("NEAREST SETTLEMENTS: " + "; ".join(parts))

    if s["lifelines"]:
        parts = [f"{r['name']} [{r['role']}] "
                 f"({human_distance(r['distance_m'])} {r['bearing']})"
                 for r in s["lifelines"][:5]]
        L.append("LIFELINES: " + "; ".join(parts))

    if s["water"]:
        parts = [f"{r['name']} [{r['class']}] "
                 f"({human_distance(r['distance_m'])} {r['bearing']})"
                 for r in s["water"][:4]]
        L.append("WATER: " + "; ".join(parts))

    if s["roads"]:
        parts = [f"{r['name']} ({human_distance(r['distance_m'])} {r['bearing']})"
                 for r in s["roads"][:3]]
        L.append("NAMED ROADS: " + "; ".join(parts))

    if s["peaks"]:
        parts = [f"{r['name']}"
                 + (f" {r['ele']} m" if r.get("ele") else "")
                 + f" ({human_distance(r['distance_m'])} {r['bearing']})"
                 for r in s["peaks"][:2]]
        L.append("LANDMARKS: " + "; ".join(parts))

    for n in s["notes"]:
        L.append(f"NOTE: {n}")

    L.append("This is mapped data only. Absence from the map is not evidence "
             "of absence on the ground, and vice versa.")
    return "\n".join(L)


def route_brief(start, end, profile="foot") -> str:
    """A route rendered as prose for a model's context window."""
    r = ROUTER_GEO.route(start, end, profile)
    if not r.found:
        return (f"ROUTE: none found. {r.note} "
                f"Straight-line distance is {human_distance(r.direct_m)}, "
                f"bearing {compass(bearing(start, end))}.")

    L = [f"ROUTE ({profile}): {r.summary()}",
         f"Initial bearing {compass(bearing(start, end))}."]
    if r.steps:
        L.append("LEGS:")
        for st in r.steps[:8]:
            nm = st.name or f"unnamed {st.cls or 'way'}"
            L.append(f"  - {human_distance(st.distance_m)} on {nm} "
                     f"heading {compass(st.bearing_deg)}")
    if r.crossings:
        names = ", ".join(sorted({c["name"] or c["kind"] for c in r.crossings}))
        L.append(f"WATER CROSSINGS: {len(r.crossings)} ({names}) — "
                 "no bridge is mapped at these points.")
    return "\n".join(L)
