"""
MAVERICK — Multi-model Adversarial Validation Engine with
           Reasoning and Interactive Critique Kernel

Frameless PyQt6 desktop application.
Run: python app.py
"""

import os
# Enable software WebGL so the offline map renders on machines with no GPU.
# Must be set before QApplication / any QtWebEngine import.
os.environ.setdefault(
    "QTWEBENGINE_CHROMIUM_FLAGS",
    "--enable-unsafe-swiftshader --ignore-gpu-blocklist --enable-webgl",
)

# QtWebEngine MUST be imported before QApplication is created, or the map
# window will hang. Importing it here (module load) guarantees correct order.
try:
    from PyQt6 import QtWebEngineWidgets  # noqa: F401
    _WEBENGINE_AVAILABLE = True
except Exception:
    _WEBENGINE_AVAILABLE = False

import sys
import re
import math
import threading
from datetime import datetime

from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel, QLineEdit, QPushButton,
    QScrollArea, QVBoxLayout, QHBoxLayout, QFrame, QSizeGrip, QMenu,
    QStackedWidget, QSplitter,
)
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QRect, QPoint
from PyQt6.QtGui import (
    QPainter, QColor, QPen, QBrush, QFont, QRadialGradient,
)

from brain import MaverickBrain
from config import (
    AGENT_NAME, AGENT_LONG, AGENT_TAGLINE, WHISPER_MODEL_SIZE,
    DEFAULT_MODE, MODES, OLLAMA_MODEL, MAP_DEFAULT_CENTER,
)
from model_router import ROUTER

# Small built-in gazetteer for voice/text "map of <city>" commands.
# Values are "lng,lat,zoom". Extend freely.
CITY_COORDS = {
    "mumbai":    "72.8777,19.0760,11", "bombay":   "72.8777,19.0760,11",
    "delhi":     "77.2090,28.6139,11", "new delhi":"77.2090,28.6139,11",
    "bengaluru": "77.5946,12.9716,11", "bangalore":"77.5946,12.9716,11",
    "chennai":   "80.2707,13.0827,11", "madras":   "80.2707,13.0827,11",
    "kolkata":   "88.3639,22.5726,11", "calcutta": "88.3639,22.5726,11",
    "hyderabad": "78.4867,17.3850,11", "pune":     "73.8567,18.5204,11",
    "ahmedabad": "72.5714,23.0225,11", "jaipur":   "75.7873,26.9124,11",
    "lucknow":   "80.9462,26.8467,11", "nagpur":   "79.0882,21.1458,11",
    "surat":     "72.8311,21.1702,11", "kanpur":   "80.3319,26.4499,11",
    "indore":    "75.8577,22.7196,11", "bhopal":   "77.4126,23.2599,11",
    "patna":     "85.1376,25.5941,11", "vadodara": "73.1812,22.3072,11",
    "coimbatore":"76.9558,11.0168,11", "kochi":    "76.2673,9.9312,11",
    "cochin":    "76.2673,9.9312,11",  "vizag":    "83.2185,17.6868,11",
    "visakhapatnam":"83.2185,17.6868,11", "chandigarh":"76.7794,30.7333,11",
    "guwahati":  "91.7362,26.1445,11", "vellore":  "79.1325,12.9165,12",
}

_MAP_VERB = re.compile(
    r"\b(open|show|pull\s*up|bring\s*up|display|view|load|get\s*me|find)\b",
    re.IGNORECASE)


# Phrasings that name a place to centre on. The built-in city list only covers
# 30 metros, so anything else falls through to the offline gazetteer — which
# knows every named place in the tile set, down to individual villages.
_PLACE_PHRASE = re.compile(
    r"\b(?:map|maps)\s+(?:of|for|near|around|showing)\s+(?P<place>[^,.?!]{2,48})"
    r"|\b(?:zoom|centre|center|focus|navigate|go|take me|fly)\s+(?:in\s+)?"
    r"(?:to|on|at|towards?)\s+(?P<place2>[^,.?!]{2,48})"
    r"|\bwhere(?:\s+is|'s)\s+(?P<place3>[^,.?!]{2,48})"
    r"|\bshow\s+(?:me\s+)?(?P<place4>[^,.?!]{2,48}?)\s+on\s+the\s+map",
    re.I)

_PLACE_NOISE = re.compile(
    r"\b(on|in|the|a|an|please|now|offline|map|maps|located|situated)\b", re.I)


def parse_map_intent(text: str):
    """
    Detect an explicit map command. Returns (spec, label):
      spec  = "lng,lat,zoom" for a known city,
              "find:<name>"  for a place to look up in the offline gazetteer,
              "india"        for the country view,
              None           if this isn't a map command.
      label = a short human suffix for the confirmation line.
    Conservative on purpose: only fires on map/zoom/where-is phrasing, so
    ordinary questions pass through untouched.
    """
    low = text.lower().strip()
    has_map_word = "map" in low
    where_is     = low.startswith("where is") or low.startswith("where's")
    zoom_verb    = re.search(r"\b(zoom|centre|center|focus)\b", low) is not None

    if not (has_map_word or where_is or zoom_verb):
        return None, ""

    # Known metros resolve instantly, without touching the tile set.
    for city, coords in CITY_COORDS.items():
        if re.search(r"\b" + re.escape(city) + r"\b", low):
            return coords, f" — {city.title()}"

    m = _PLACE_PHRASE.search(low)
    if m:
        place = next((g for g in m.groups() if g), "")
        place = _PLACE_NOISE.sub(" ", place)
        place = re.sub(r"\s+", " ", place).strip(" ,.'\"-")
        if len(place) >= 2:
            return f"find:{place}", f" — {place.title()}"

    if where_is and not has_map_word:
        return None, ""

    if _MAP_VERB.search(low) or low == "map" or low.startswith("map"):
        return "india", ""

    return None, ""


# ══════════════════════════════════════════════════════════════════
#  Palette — roles are colour-coded so the debate reads at a glance
# ══════════════════════════════════════════════════════════════════
C_BG        = "#04070f"
C_PANEL     = "#080f1c"
C_TEXT      = "#cfe4f5"
C_DIM       = "#4d6b8a"
C_PROPOSER  = "#00d4ff"     # cyan   — the plan
C_ADVERSARY = "#ff6b35"     # ember  — the attack
C_ARBITER   = "#a97bff"     # violet — the verdict
C_OK        = "#00ff99"
C_WARN      = "#ffcc00"
C_BAD       = "#ff3b5c"

ROLE_COLOR = {
    "proposer":  C_PROPOSER,
    "adversary": C_ADVERSARY,
    "arbiter":   C_ARBITER,
    "system":    C_DIM,
    "user":      "#3d8bff",
}

SEVERITY_COLOR = {
    "CRITICAL": C_BAD,
    "MAJOR":    C_ADVERSARY,
    "MINOR":    C_WARN,
}

STAGE_LABEL = {
    "propose":   "PROPOSAL",
    "challenge": "CHALLENGE",
    "defend":    "DEFENCE",
    "arbitrate": "VERDICT",
    "note":      "ROUTING",
    "probe":     "BELIEF PROBE",
}

APP_STYLE = f"""
QWidget {{
    background-color: {C_BG};
    color: {C_TEXT};
    font-family: "Courier New", monospace;
    font-size: 13px;
}}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 5px; }}
QScrollBar::handle:vertical {{
    background: #1a3a5a; border-radius: 2px; min-height: 20px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QLineEdit {{
    background: rgba(0,212,255,12);
    border: 1px solid rgba(0,212,255,55);
    border-radius: 4px;
    padding: 10px 14px;
    color: {C_TEXT};
    selection-background-color: rgba(0,100,255,110);
}}
QLineEdit:focus {{ border-color: rgba(0,212,255,145); }}
QPushButton {{
    background: rgba(0,212,255,18);
    border: 1px solid rgba(0,212,255,90);
    border-radius: 4px;
    color: {C_PROPOSER};
    padding: 10px 20px;
    font-size: 11px;
    letter-spacing: 2px;
}}
QPushButton:hover   {{ background: rgba(0,212,255,38); border-color: rgba(0,212,255,165); }}
QPushButton:pressed {{ background: rgba(0,212,255,60); }}
QPushButton:disabled {{ color: rgba(0,212,255,55); border-color: rgba(0,212,255,28); }}
"""

def human_km(m: float) -> str:
    return f"{int(round(m / 10.0) * 10)} m" if m < 1000 else f"{m / 1000.0:.1f} km"


def _rgb(hex_colour: str) -> str:
    """'#00ff99' -> '0,255,153', for building rgba() strings in stylesheets."""
    h = hex_colour.lstrip("#")
    return ",".join(str(int(h[i:i + 2], 16)) for i in (0, 2, 4))


def wrap_label(text: str, style: str = "", selectable: bool = False) -> QLabel:
    """
    A word-wrapping QLabel that actually wraps.

    Qt derives a wrapped label's minimum width from its full text, so a long
    line forces its container wider than the viewport and the pane clips
    horizontally instead of reflowing. Pinning the minimum width lets the
    layout shrink it and wrap properly.
    """
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    lbl.setMinimumWidth(1)
    if style:
        lbl.setStyleSheet(style)
    if selectable:
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lbl


ORB_COLORS = {
    "standby":   QColor(0,   212, 255),
    "listening": QColor(0,   255, 153),
    "thinking":  QColor(255, 204,   0),
    "debating":  QColor(255, 107,  53),
    "speaking":  QColor( 61, 139, 255),
}


# ══════════════════════════════════════════════════════════════════
#  Full-size animated orb (left panel)
# ══════════════════════════════════════════════════════════════════
class OrbWidget(QWidget):
    _LABELS = {
        "standby": "STANDBY", "listening": "LISTENING",
        "thinking": "PROCESSING", "debating": "ADVERSARIAL",
        "speaking": "SPEAKING",
    }

    # Geometry is derived from _CY so the state label can never ride up into
    # the telemetry rows below the orb.
    _CY = 96
    _LABEL_Y = _CY + 92

    def __init__(self):
        super().__init__()
        self.setFixedSize(204, 214)
        self._a  = [0.0, 0.0, 0.0]
        self._ph = 0.0
        self._st = "standby"
        t = QTimer(self); t.timeout.connect(self._tick); t.start(16)

    def set_state(self, state: str):
        self._st = state

    def _tick(self):
        sp = {"standby":1.0,"listening":1.6,"thinking":2.8,
              "debating":3.4,"speaking":3.2}.get(self._st,1.0)
        self._a[0] = (self._a[0] + 0.55*sp) % 360
        self._a[1] = (self._a[1] - 0.85*sp) % 360
        self._a[2] = (self._a[2] + 1.55*sp) % 360
        self._ph   = (self._ph  + 0.045)     % (2*math.pi)
        self.update()

    def paintEvent(self, _):
        p   = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx, cy = self.width()//2, self._CY
        col    = ORB_COLORS.get(self._st, ORB_COLORS["standby"])

        # In debate the orb shows two opposing minds: the proposer's cyan ring
        # and the adversary's ember ring turning against each other.
        debating = self._st == "debating"
        alt = QColor(0, 212, 255) if debating else col

        for r, a in [(88,10),(74,20),(59,34)]:
            c = QColor(col); c.setAlpha(a)
            p.setPen(QPen(c,1)); p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(cx-r,cy-r,r*2,r*2)

        for r,dash,alpha,idx in [(81,[10,7],55,0),(65,[5,9],85,1),(49,[14,5],118,2)]:
            ring_col = alt if (debating and idx == 1) else col
            p.save(); p.translate(cx,cy); p.rotate(self._a[idx])
            c=QColor(ring_col); c.setAlpha(alpha)
            pen=QPen(c,1.4); pen.setDashPattern(dash)
            p.setPen(pen); p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(-r,-r,r*2,r*2)
            cs=QColor(ring_col); cs.setAlpha(215)
            p.setPen(Qt.PenStyle.NoPen); p.setBrush(QBrush(cs))
            p.drawEllipse(-3,-r-3,6,6)
            p.restore()

        pulse=1.0+0.1*math.sin(self._ph)
        rg=int(40*pulse)
        g=QRadialGradient(cx,cy,rg*2)
        c1=QColor(col); c1.setAlpha(72); c2=QColor(col); c2.setAlpha(0)
        g.setColorAt(0,c1); g.setColorAt(1,c2)
        p.setPen(Qt.PenStyle.NoPen); p.setBrush(QBrush(g))
        p.drawEllipse(cx-rg*2,cy-rg*2,rg*4,rg*4)
        ri=int(35*pulse)
        gi=QRadialGradient(cx,cy,ri)
        i1=QColor(col); i1.setAlpha(88); i2=QColor(col); i2.setAlpha(10)
        gi.setColorAt(0,i1); gi.setColorAt(1,i2)
        p.setBrush(QBrush(gi)); p.drawEllipse(cx-ri,cy-ri,ri*2,ri*2)

        cd=QColor(col)
        dg=QRadialGradient(cx,cy,14)
        dg.setColorAt(0,cd); dg.setColorAt(1,QColor(col.red(),col.green(),col.blue(),0))
        p.setBrush(QBrush(dg)); p.drawEllipse(cx-13,cy-13,26,26)
        p.setBrush(QBrush(cd)); p.drawEllipse(cx-5,cy-5,10,10)

        lc=QColor(col); lc.setAlpha(190); p.setPen(QPen(lc))
        f=QFont("Courier New",9); f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing,3.0)
        p.setFont(f)
        p.drawText(QRect(0,self._LABEL_Y,self.width(),18),Qt.AlignmentFlag.AlignHCenter,
                   self._LABELS.get(self._st,"STANDBY"))
        p.end()


# ══════════════════════════════════════════════════════════════════
#  Mini floating orb  (shown when window is collapsed)
# ══════════════════════════════════════════════════════════════════
class MiniOrb(QWidget):
    restore_requested = pyqtSignal()

    def __init__(self):
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool)                # no taskbar entry
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedSize(66, 66)
        self.setToolTip(f"Click to restore {AGENT_NAME}  |  Right-click for menu")

        self._st    = "standby"
        self._a     = [0.0, 0.0]
        self._ph    = 0.0
        self._drag  = None
        self._drag0 = QPoint()

        t = QTimer(self); t.timeout.connect(self._tick); t.start(16)

    def set_state(self, s: str):
        self._st = s

    def _tick(self):
        sp = {"standby":1.0,"listening":1.6,"thinking":2.8,
              "debating":3.4,"speaking":3.2}.get(self._st,1.0)
        self._a[0] = (self._a[0] + 0.6*sp) % 360
        self._a[1] = (self._a[1] - 0.9*sp) % 360
        self._ph   = (self._ph  + 0.05)     % (2*math.pi)
        self.update()

    def paintEvent(self, _):
        p   = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx = cy = 33
        col = ORB_COLORS.get(self._st, ORB_COLORS["standby"])
        debating = self._st == "debating"

        p.setPen(QPen(QColor(0,212,255,75), 1.5))
        p.setBrush(QBrush(QColor(4,7,15,238)))
        p.drawEllipse(1,1,64,64)

        c=QColor(col); c.setAlpha(22)
        p.setPen(QPen(c,1)); p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(5,5,56,56)

        for r,dash,alpha,idx in [(26,[6,5],78,0),(17,[3,6],118,1)]:
            ring_col = QColor(0,212,255) if (debating and idx == 1) else col
            p.save(); p.translate(cx,cy); p.rotate(self._a[idx])
            c=QColor(ring_col); c.setAlpha(alpha)
            pen=QPen(c,1.2); pen.setDashPattern(dash)
            p.setPen(pen); p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(-r,-r,r*2,r*2)
            cs=QColor(ring_col); cs.setAlpha(200)
            p.setPen(Qt.PenStyle.NoPen); p.setBrush(QBrush(cs))
            p.drawEllipse(-2,-r-2,4,4)
            p.restore()

        pulse=1.0+0.12*math.sin(self._ph)
        rg=int(10*pulse)
        g=QRadialGradient(cx,cy,rg*2.5)
        c1=QColor(col); c1.setAlpha(115); c2=QColor(col); c2.setAlpha(0)
        g.setColorAt(0,c1); g.setColorAt(1,c2)
        p.setPen(Qt.PenStyle.NoPen); p.setBrush(QBrush(g))
        p.drawEllipse(cx-rg*2,cy-rg*2,rg*4,rg*4)

        cd=QColor(col)
        dg=QRadialGradient(cx,cy,8)
        dg.setColorAt(0,cd); dg.setColorAt(1,QColor(col.red(),col.green(),col.blue(),0))
        p.setBrush(QBrush(dg)); p.drawEllipse(cx-7,cy-7,14,14)
        p.setBrush(QBrush(cd)); p.drawEllipse(cx-3,cy-3,6,6)
        p.end()

    # ── Drag to reposition ───────────────────────────────
    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag  = e.globalPosition().toPoint()
            self._drag0 = self.pos()

    def mouseMoveEvent(self, e):
        if e.buttons() == Qt.MouseButton.LeftButton and self._drag:
            diff = e.globalPosition().toPoint() - self._drag
            self.move(self._drag0 + diff)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self._drag:
            moved = (e.globalPosition().toPoint() - self._drag).manhattanLength()
            if moved < 6:                    # click (not a drag)
                self.restore_requested.emit()
            self._drag = None

    # ── Right-click menu ────────────────────────────────
    def contextMenuEvent(self, e):
        menu = QMenu(self)
        menu.setStyleSheet(f"""
            QMenu {{ background:{C_PANEL}; border:1px solid rgba(0,212,255,65);
                    color:{C_TEXT}; padding:4px 0; }}
            QMenu::item {{ padding:8px 24px; font-family:"Courier New";
                          font-size:11px; letter-spacing:1px; }}
            QMenu::item:selected {{ background:rgba(0,212,255,30); }}
            QMenu::separator {{ height:1px; background:rgba(0,212,255,30); margin:3px 0; }}
        """)
        restore = menu.addAction(f"⬡  Restore {AGENT_NAME}")
        menu.addSeparator()
        quit_a  = menu.addAction("✕  Quit")
        act = menu.exec(e.globalPos())
        if act == restore: self.restore_requested.emit()
        elif act == quit_a: QApplication.quit()


# ══════════════════════════════════════════════════════════════════
#  Robustness meter — segmented bar, coloured by score band
# ══════════════════════════════════════════════════════════════════
class RobustnessMeter(QWidget):
    def __init__(self, score: float = 0.0):
        super().__init__()
        self.setFixedHeight(10)
        self.setMinimumWidth(120)
        self._score = score

    def set_score(self, s: float):
        self._score = s; self.update()

    def _color(self) -> QColor:
        if self._score >= 75: return QColor(C_OK)
        if self._score >= 50: return QColor(C_WARN)
        return QColor(C_BAD)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        segs, gap = 20, 2
        w = (self.width() - gap * (segs - 1)) / segs
        filled = int(round(self._score / 100.0 * segs))
        col = self._color()
        for i in range(segs):
            c = QColor(col) if i < filled else QColor(C_DIM)
            c.setAlpha(230 if i < filled else 55)
            p.setPen(Qt.PenStyle.NoPen); p.setBrush(QBrush(c))
            p.drawRect(int(i * (w + gap)), 1, int(w) + 1, self.height() - 2)
        p.end()


# ══════════════════════════════════════════════════════════════════
#  Chat message bubble
# ══════════════════════════════════════════════════════════════════
class MessageWidget(QWidget):
    def __init__(self, role: str, text: str):
        super().__init__()
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0,0,0,0); outer.setSpacing(0)
        bubble = QFrame(); bubble.setMaximumWidth(560)
        inner  = QVBoxLayout(bubble)
        inner.setContentsMargins(13,9,13,9); inner.setSpacing(4)
        rl = QLabel("YOU" if role=="user" else AGENT_NAME)
        rl.setStyleSheet(f"font-size:10px;letter-spacing:2px;color:{C_DIM};"
                         "background:transparent;border:none;")
        tl = wrap_label(
            text,
            f"font-size:13px;color:{C_TEXT};background:transparent;border:none;",
            selectable=True)
        inner.addWidget(rl); inner.addWidget(tl)
        # Stretch factors, not a bare addStretch: a wrapped QLabel's size hint
        # is tiny, so an unweighted stretch squeezes the bubble to a column of
        # two words. Weighting the bubble lets it grow to its 560 px cap first.
        if role=="user":
            bubble.setStyleSheet("QFrame{background:rgba(0,100,200,35);"
                                 "border:1px solid rgba(0,119,255,80);"
                                 "border-radius:8px 8px 2px 8px;}")
            outer.addStretch(1); outer.addWidget(bubble, 6)
        else:
            bubble.setStyleSheet("QFrame{background:rgba(0,212,255,10);"
                                 "border:1px solid rgba(0,212,255,52);"
                                 "border-radius:8px 8px 8px 2px;}")
            outer.addWidget(bubble, 6); outer.addStretch(1)


# ══════════════════════════════════════════════════════════════════
#  Verdict card — the validated answer plus its evidence
# ══════════════════════════════════════════════════════════════════
class VerdictCard(QFrame):
    def __init__(self, delib):
        super().__init__()
        m = delib.metrics()
        self.setStyleSheet(
            f"QFrame{{background:rgba(169,123,255,14);"
            f"border:1px solid rgba(169,123,255,80);border-radius:8px;}}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(15,12,15,13); lay.setSpacing(9)

        # ── Header row: role chip + confidence ───────────────────────────────
        head = QHBoxLayout(); head.setSpacing(9)
        chip = QLabel("  VALIDATED VERDICT  ")
        chip.setStyleSheet(
            f"background:rgba(169,123,255,45);color:{C_ARBITER};font-size:9px;"
            f"letter-spacing:2px;border:none;border-radius:3px;padding:3px 0;")
        conf_col = {"HIGH":C_OK,"MODERATE":C_WARN,"LOW":C_BAD}.get(delib.confidence, C_DIM)
        conf = QLabel(f"CONFIDENCE {delib.confidence}")
        conf.setStyleSheet(f"color:{conf_col};font-size:9px;letter-spacing:2px;"
                           "background:transparent;border:none;")
        head.addWidget(chip); head.addStretch(); head.addWidget(conf)
        lay.addLayout(head)

        # ── Answer ───────────────────────────────────────────────────────────
        lay.addWidget(wrap_label(
            delib.answer.strip(),
            f"font-size:13px;color:{C_TEXT};background:transparent;border:none;",
            selectable=True))

        # ── Robustness meter ─────────────────────────────────────────────────
        row = QHBoxLayout(); row.setSpacing(10)
        lbl = QLabel("ROBUSTNESS")
        lbl.setStyleSheet(f"color:{C_DIM};font-size:9px;letter-spacing:2px;"
                          "background:transparent;border:none;")
        meter = RobustnessMeter(delib.robustness)
        val = QLabel(f"{delib.robustness:.0f}/100")
        val.setStyleSheet(f"color:{conf_col};font-size:10px;"
                          "background:transparent;border:none;")
        row.addWidget(lbl); row.addWidget(meter, 1); row.addWidget(val)
        lay.addLayout(row)

        # ── Evidence line ────────────────────────────────────────────────────
        ev = (f"{m['rounds']} round(s)  ·  {m['objections']} objections "
              f"({m['critical']} critical)  ·  {m['conceded']} conceded  ·  "
              f"{m['rebutted']} rebutted  ·  {m['unresolved']} unresolved  ·  "
              f"{m['elapsed_seconds']}s")
        lay.addWidget(wrap_label(
            ev, f"color:{C_DIM};font-size:9px;letter-spacing:1px;"
                "background:transparent;border:none;"))

        # ── Residual risk ────────────────────────────────────────────────────
        if delib.residual:
            sep = QFrame(); sep.setFixedHeight(1)
            sep.setStyleSheet("background:rgba(169,123,255,45);border:none;")
            lay.addWidget(sep)
            rh = QLabel("UNRESOLVED RISK")
            rh.setStyleSheet(f"color:{C_BAD};font-size:9px;letter-spacing:2px;"
                             "background:transparent;border:none;")
            lay.addWidget(rh)
            for r in delib.residual[:3]:
                lay.addWidget(wrap_label(
                    f"▸ {r}", f"color:{C_TEXT};font-size:11px;"
                              "background:transparent;border:none;"))


# ══════════════════════════════════════════════════════════════════
#  Critique-kernel stage card
# ══════════════════════════════════════════════════════════════════
class StageCard(QFrame):
    def __init__(self, stage):
        super().__init__()
        col = ROLE_COLOR.get(stage.role, C_DIM)
        rgb = QColor(col)
        self.setStyleSheet(
            f"QFrame{{background:rgba({rgb.red()},{rgb.green()},{rgb.blue()},11);"
            f"border:1px solid rgba({rgb.red()},{rgb.green()},{rgb.blue()},70);"
            f"border-radius:6px;}}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(13,10,13,11); lay.setSpacing(7)

        # Header
        head = QHBoxLayout(); head.setSpacing(8)
        chip = QLabel(f" {STAGE_LABEL.get(stage.kind, stage.kind.upper())} ")
        chip.setStyleSheet(
            f"background:rgba({rgb.red()},{rgb.green()},{rgb.blue()},48);color:{col};"
            f"font-size:9px;letter-spacing:2px;border:none;border-radius:3px;padding:3px 4px;")
        meta_bits = [stage.model]
        if stage.round:
            meta_bits.append(f"round {stage.round}")
        if stage.seconds:
            meta_bits.append(f"{stage.seconds:.1f}s")
        meta = QLabel("  ·  ".join(meta_bits))
        meta.setStyleSheet(f"color:{C_DIM};font-size:9px;background:transparent;border:none;")
        head.addWidget(chip); head.addStretch(); head.addWidget(meta)
        lay.addLayout(head)

        # Objection chips come first — they are the point of a challenge stage
        for i, o in enumerate(stage.objections, 1):
            if stage.kind != "challenge":
                break
            scol = SEVERITY_COLOR.get(o.severity, C_DIM)
            row = QHBoxLayout(); row.setSpacing(7)
            sev = QLabel(f" {o.severity} ")
            sev.setFixedWidth(74)
            sev.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sev.setStyleSheet(
                f"color:{scol};font-size:8px;letter-spacing:1px;border:1px solid {scol};"
                f"border-radius:3px;padding:2px 0;background:transparent;")
            txt = wrap_label(f"{i}. {o.text}",
                             f"color:{C_TEXT};font-size:11px;"
                             "background:transparent;border:none;")
            row.addWidget(sev, 0, Qt.AlignmentFlag.AlignTop); row.addWidget(txt, 1)
            lay.addLayout(row)

        # Verdicts on those objections, shown on the defence stage
        if stage.kind == "defend":
            for i, o in enumerate(stage.objections, 1):
                vcol = {"conceded": C_OK, "rebutted": C_WARN}.get(o.verdict, C_DIM)
                lay.addWidget(wrap_label(
                    f"[{o.verdict.upper()}] {i}. {o.text}"
                    + (f"\n    → {o.response}" if o.response else ""),
                    f"color:{vcol};font-size:10px;"
                    "background:transparent;border:none;"))

        lay.addWidget(wrap_label(
            stage.text.strip(),
            f"color:{C_TEXT};font-size:11px;background:transparent;border:none;",
            selectable=True))


# ══════════════════════════════════════════════════════════════════
#  Scrollable panes
# ══════════════════════════════════════════════════════════════════
class ScrollPane(QScrollArea):
    def __init__(self, hint: str):
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self._cont = QWidget(); self._cont.setStyleSheet("background:transparent;")
        self._lay  = QVBoxLayout(self._cont)
        self._lay.setSpacing(12); self._lay.setContentsMargins(16,16,16,16)
        self._hint = wrap_label(
            hint, "color:rgba(0,212,255,38);font-size:11px;"
                  "letter-spacing:2px;background:transparent;border:none;")
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lay.addStretch(1); self._lay.addWidget(self._hint); self._lay.addStretch(1)
        self._first = True
        self.setWidget(self._cont)

    def _clear_hint(self):
        if self._first:
            self._first = False
            while self._lay.count():
                item = self._lay.takeAt(0)
                if item.widget(): item.widget().deleteLater()
            self._lay.setAlignment(Qt.AlignmentFlag.AlignTop)

    def add(self, widget: QWidget):
        self._clear_hint()
        self._lay.addWidget(widget)
        QTimer.singleShot(60, lambda: self.verticalScrollBar().setValue(
            self.verticalScrollBar().maximum()))


class ChatArea(ScrollPane):
    def __init__(self, hint: str = None):
        super().__init__(hint or "MAVERICK ONLINE\n"
                                 "FULLY LOCAL\n\n"
                                 "ASK ANYTHING\n\n"
                                 "/diogenes  TO BE ARGUED WITH\n"
                                 "/survival  FOR CRISIS GUIDANCE")

    def add_message(self, role: str, text: str):
        self.add(MessageWidget(role, text))

    def add_verdict(self, delib):
        self.add(VerdictCard(delib))


class CritiquePane(ScrollPane):
    def __init__(self):
        super().__init__("INTERACTIVE CRITIQUE KERNEL\n\n"
                         "POSITION → CHALLENGE\n→ DEFEND → ARBITRATE\n\n"
                         "THE DEBATE APPEARS HERE, LIVE")

    def add_stage(self, stage):
        self.add(StageCard(stage))

    def separator(self, text: str):
        self.add(wrap_label(
            f"── {text} " + "─" * 16,
            f"color:{C_DIM};font-size:9px;letter-spacing:2px;"
            "background:transparent;border:none;"))


# ══════════════════════════════════════════════════════════════════
#  Embedded map (survival mode)
# ══════════════════════════════════════════════════════════════════
class MapPane(QWidget):
    """The offline map, embedded rather than popped out.

    Survival mode is built around a position, and asking someone to open a
    separate window to supply it puts the most important input one step
    further away than the chat box. The map server is started lazily — it
    memory-maps a 2.3 GB tile set, which is not worth doing for a user who
    never opens survival mode.
    """

    def __init__(self):
        super().__init__()
        self.setStyleSheet(f"background:{C_PANEL};")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        self._view = None
        self._port = None
        self._loaded = False
        self._pending_js = []
        self._placeholder = wrap_label(
            "OFFLINE MAP\n\nLOADING…",
            f"color:{C_DIM};font-size:11px;letter-spacing:2px;"
            "background:transparent;border:none;")
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self._placeholder)
        self._lay = lay

    def ensure_loaded(self):
        if self._view is not None:
            return
        try:
            from PyQt6.QtWebEngineWidgets import QWebEngineView
        except ImportError:
            self._placeholder.setText(
                "PyQt6-WebEngine IS NOT INSTALLED\n\n"
                "pip install PyQt6-WebEngine\n\nTHEN RESTART")
            return

        try:
            import map_server
            port, ok = map_server.start_server()
            self._port = port
        except Exception as e:
            self._placeholder.setText(f"MAP SERVER FAILED\n\n{e}")
            return

        if not ok:
            self._placeholder.setText(
                "india.mbtiles IS MISSING\n\nSEE MAP_SETUP.md\n\n"
                "POSITION CANNOT BE SET\nUNTIL THE MAP IS BUILT")
            return

        from PyQt6.QtCore import QUrl
        self._view = QWebEngineView()
        # ClickFocus, not the default StrongFocus: a web view grabs the keyboard
        # the moment it loads and does not give it back, so opening survival
        # mode left the user unable to type in the chat box at all. Now the map
        # only takes the keyboard when it is deliberately clicked.
        self._view.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._view.loadFinished.connect(self._on_loaded)
        self._view.setUrl(QUrl(f"http://127.0.0.1:{port}/"))
        self._placeholder.hide()
        self._lay.addWidget(self._view)

    def _on_loaded(self, ok: bool):
        self._loaded = bool(ok)
        if not ok:
            return
        # MapLibre needs a beat after load before it will accept a flyTo.
        pending, self._pending_js = self._pending_js, []
        for js in pending:
            QTimer.singleShot(900, lambda j=js: self.run_js(j))

    def run_js(self, js: str):
        if self._view is not None:
            self._view.page().runJavaScript(js)

    def fly_to(self, lon: float, lat: float, zoom: float = 14, label: str = ""):
        """Centre the embedded map. Queued if the page is still loading, since
        a request typed the instant survival mode opens would otherwise be
        posted into a page that has no listener yet."""
        self.ensure_loaded()
        if self._view is None:
            return
        js = ("window.postMessage({type:'maverick:flyTo',lon:%s,lat:%s,zoom:%s},'*');"
              % (lon, lat, zoom))
        if self._loaded:
            self.run_js(js)
        else:
            self._pending_js.append(js)

    def show_route(self, origin, dest):
        """Mirror a chat-driven route onto the map."""
        if self._view is None:
            return
        import json as _json
        self.run_js(
            "window.postMessage({type:'maverick:setHere',lon:%s,lat:%s,label:%s},'*');"
            % (origin.lon, origin.lat, _json.dumps(origin.label or "")))
        self.run_js(
            "window.postMessage({type:'maverick:setDest',lon:%s,lat:%s,label:%s},'*');"
            % (dest.lon, dest.lat, _json.dumps(dest.label or "")))


# ══════════════════════════════════════════════════════════════════
#  Title bar  (draggable; emits collapse_sig instead of minimizing)
# ══════════════════════════════════════════════════════════════════
class TitleBar(QWidget):
    collapse_sig = pyqtSignal()          # triggers mini-orb mode

    def __init__(self, win: QWidget):
        super().__init__(win)
        self._win = win; self._drag = None
        self.setFixedHeight(52)
        self.setStyleSheet(f"background:{C_BG};"
                           "border-bottom:1px solid rgba(0,212,255,40);")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(20,0,14,0); lay.setSpacing(0)

        logo = QLabel("M·A·V·E·R·I·C·K")
        logo.setStyleSheet(f"font-family:'Courier New';font-size:15px;font-weight:bold;"
                           f"color:{C_PROPOSER};letter-spacing:4px;"
                           "background:transparent;border:none;")
        logo.setToolTip(AGENT_LONG)

        self._sdot = QLabel("●"); self._slbl = QLabel("ONLINE")
        self._set_sc(C_OK)

        self._clk = QLabel()
        self._clk.setStyleSheet(f"color:{C_PROPOSER};font-size:12px;"
                                "background:transparent;border:none;")
        self._tick(); ct=QTimer(self); ct.timeout.connect(self._tick); ct.start(1000)

        def ctrl(label, hover_bg, action, checkable=False, font_size=13):
            b = QPushButton(label); b.setFixedSize(34,34); b.setCheckable(checkable)
            b.setStyleSheet(
                f"QPushButton{{background:transparent;border:none;"
                f"color:{C_DIM};font-size:{font_size}px;}}"
                f"QPushButton:hover{{background:{hover_bg};"
                f"color:{C_TEXT};border-radius:3px;}}"
                f"QPushButton:checked{{color:{C_PROPOSER};}}")
            b.clicked.connect(action); return b

        pin = ctrl("📌","rgba(255,255,255,12)",self._toggle_top,checkable=True,font_size=11)
        pin.setChecked(True)

        lay.addWidget(logo); lay.addSpacing(16)
        lay.addWidget(self._sdot); lay.addWidget(self._slbl)
        lay.addStretch()
        lay.addWidget(self._clk); lay.addSpacing(10)
        lay.addWidget(pin)
        lay.addWidget(ctrl("─","rgba(255,255,255,14)", self.collapse_sig.emit))
        lay.addWidget(ctrl("✕","rgba(255,51,102,180)", QApplication.quit))

    def _tick(self): self._clk.setText(datetime.now().strftime("%H:%M:%S"))
    def _set_sc(self, col):
        self._sdot.setStyleSheet(f"color:{col};font-size:9px;background:transparent;"
                                  f"border:none;margin-left:18px;margin-right:5px;")
        self._slbl.setStyleSheet(f"color:{col};font-size:9px;letter-spacing:3px;"
                                  f"background:transparent;border:none;")
    def set_status(self, text: str, color: str = C_OK):
        self._slbl.setText(text); self._set_sc(color)
    def _toggle_top(self, on: bool):
        f = self._win.windowFlags()
        self._win.setWindowFlags(f | Qt.WindowType.WindowStaysOnTopHint if on
                                  else f & ~Qt.WindowType.WindowStaysOnTopHint)
        self._win.show()
    def mousePressEvent(self, e):
        if e.button()==Qt.MouseButton.LeftButton: self._drag=e.globalPosition().toPoint()
    def mouseMoveEvent(self, e):
        if e.buttons()==Qt.MouseButton.LeftButton and self._drag:
            d=e.globalPosition().toPoint()-self._drag; self._drag=e.globalPosition().toPoint()
            self._win.move(self._win.pos()+d)
    def mouseReleaseEvent(self, _): self._drag=None


# ══════════════════════════════════════════════════════════════════
#  Left panel (orb + routing telemetry)
# ══════════════════════════════════════════════════════════════════
class LeftPanel(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedWidth(276)
        self.setStyleSheet(f"background:rgba(8,15,28,0.72);"
                           "border-right:1px solid rgba(0,212,255,35);")

        # The panel scrolls: on a short window the telemetry rows would
        # otherwise be silently clipped, and the routing numbers are the whole
        # point of this panel.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0,0,0,0); outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("background:transparent;border:none;")
        inner = QWidget(); inner.setStyleSheet("background:transparent;border:none;")
        scroll.setWidget(inner)
        outer.addWidget(scroll)

        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0,16,0,16); lay.setSpacing(11)
        lay.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.orb = OrbWidget()
        lay.addWidget(self.orb, 0, Qt.AlignmentFlag.AlignHCenter)

        self._vals: dict[str, QLabel] = {}

        lay.addWidget(self._section("MODEL ROUTING", [
            ("TIER",      "—", C_PROPOSER),
            ("PROPOSER",  "—", C_PROPOSER),
            ("ADVERSARY", "—", C_ADVERSARY),
            ("ARBITER",   "—", C_ARBITER),
            ("RAM FREE",  "—", C_TEXT),
        ]))

        lay.addWidget(self._section("ENGINE", [
            ("MODE",       MODES[DEFAULT_MODE]["label"], C_PROPOSER),
            ("ROUNDS",     "—", C_TEXT),
            ("OBJECTIONS", "—", C_ADVERSARY),
            ("ROBUSTNESS", "—", C_OK),
            ("MSGS",       "0", C_TEXT),
        ]))

        lay.addStretch()

        tag = wrap_label(
            AGENT_TAGLINE,
            "color:rgba(77,107,138,160);font-size:8px;letter-spacing:2px;"
            "background:transparent;border:none;padding:0 14px;")
        tag.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(tag)

        t = QTimer(self); t.timeout.connect(self.refresh_routing); t.start(3000)
        self.refresh_routing()

    def _section(self, title: str, rows: list) -> QWidget:
        box = QFrame(); box.setStyleSheet("background:transparent;border:none;")
        bl = QVBoxLayout(box); bl.setContentsMargins(14,0,14,0); bl.setSpacing(4)
        hdr = QLabel(title)
        hdr.setStyleSheet(f"color:{C_DIM};font-size:8px;letter-spacing:3px;"
                          "background:transparent;border:none;margin-bottom:2px;")
        bl.addWidget(hdr)
        for key, val, col in rows:
            row = QFrame()
            row.setStyleSheet("QFrame{background:rgba(0,212,255,7);"
                              "border:1px solid rgba(0,212,255,22);border-radius:3px;}")
            rl = QHBoxLayout(row); rl.setContentsMargins(10,4,10,4)
            kl = QLabel(key)
            kl.setStyleSheet(f"font-size:9px;letter-spacing:2px;color:{C_DIM};"
                             "background:transparent;border:none;")
            vl = QLabel(val); vl.setAlignment(Qt.AlignmentFlag.AlignRight)
            vl.setStyleSheet(f"font-size:9px;color:{col};background:transparent;border:none;")
            rl.addWidget(kl); rl.addWidget(vl)
            self._vals[key] = vl
            bl.addWidget(row)
        return box

    def set_val(self, k, v):
        if k in self._vals: self._vals[k].setText(str(v))

    def refresh_routing(self):
        d = ROUTER.evaluate()
        self.set_val("TIER", d.tier)
        self.set_val("PROPOSER", d.proposer[:16])
        self.set_val("ADVERSARY", d.adversary[:16] + ("" if d.diverse else " ⟲"))
        self.set_val("ARBITER", d.arbiter[:16])
        self.set_val("RAM FREE", f"{d.available_gb:.1f}/{d.total_gb:.0f} GB")
        self._vals["ADVERSARY"].setToolTip(
            "Cross-family adversary — genuine model diversity." if d.diverse else
            "Same weights as the proposer, running an adversarial persona. "
            "Pull a second model family for true multi-model critique.")
        tip = ROUTER.status()
        for k in ("TIER", "PROPOSER", "ARBITER", "RAM FREE"):
            self._vals[k].setToolTip(tip)

    def set_engine(self, delib):
        m = delib.metrics()
        if getattr(delib, "mode", "") == "diogenes":
            self.set_val("ROUNDS", m["rounds"])
            self.set_val("OBJECTIONS", f"{m['objections']} ({m['critical']}C)")
            self.set_val("ROBUSTNESS", f"{m['robustness']:.0f}")
            col = C_OK if m["robustness"] >= 75 else C_WARN if m["robustness"] >= 50 else C_BAD
            self._vals["ROBUSTNESS"].setStyleSheet(
                f"font-size:9px;color:{col};background:transparent;border:none;")
        else:
            self.set_val("ROUNDS", "—"); self.set_val("OBJECTIONS", "—")
            self.set_val("ROBUSTNESS", "—")
            self._vals["ROBUSTNESS"].setStyleSheet(
                f"font-size:9px;color:{C_DIM};background:transparent;border:none;")

    def set_mode(self, mode: str):
        self.set_val("MODE", MODES.get(mode, {}).get("label", mode.upper()))
        col = MODES.get(mode, {}).get("accent", C_DIM)
        self._vals["MODE"].setStyleSheet(
            f"font-size:9px;color:{col};background:transparent;border:none;")


# ══════════════════════════════════════════════════════════════════
#  Bottom input bar
# ══════════════════════════════════════════════════════════════════
class InputBar(QWidget):
    send_sig = pyqtSignal(str)
    mic_sig  = pyqtSignal()
    map_sig  = pyqtSignal()
    mode_sig = pyqtSignal()

    _MIC_N = ("QPushButton{background:rgba(0,212,255,16);border:1.5px solid rgba(0,212,255,115);"
              "border-radius:22px;color:#00d4ff;font-size:15px;padding:0;}"
              "QPushButton:hover{background:rgba(0,212,255,32);}")
    _MIC_R = ("QPushButton{background:rgba(255,51,102,18);border:1.5px solid rgba(255,51,102,165);"
              "border-radius:22px;color:#ff3b5c;font-size:15px;padding:0;}")
    _MAP_S = ("QPushButton{background:rgba(0,212,255,10);border:1.5px solid rgba(0,212,255,90);"
              "border-radius:22px;color:#00d4ff;font-size:15px;padding:0;}"
              "QPushButton:hover{background:rgba(0,212,255,28);}")

    _MODE_GLYPH = {"assistant": "◉", "diogenes": "⚔", "survival": "✦"}

    def __init__(self):
        super().__init__()
        self.setFixedHeight(66)
        self.setStyleSheet(f"background:{C_BG};"
                           "border-top:1px solid rgba(0,212,255,35);")
        lay=QHBoxLayout(self); lay.setContentsMargins(18,10,18,10); lay.setSpacing(10)

        self.mic=QPushButton("🎙"); self.mic.setFixedSize(44,44)
        self.mic.setStyleSheet(self._MIC_N); self.mic.clicked.connect(self.mic_sig.emit)

        self.status=QLabel("READY"); self.status.setFixedWidth(96)
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status.setStyleSheet(f"font-size:9px;letter-spacing:2px;color:{C_DIM};"
                                  "background:transparent;border:none;")

        self.inp=QLineEdit()
        self.inp.setPlaceholderText(
            "Describe a situation, or ask anything.  /debate forces validation, "
            "/quick skips it.")
        self.inp.returnPressed.connect(self._on_send)

        self.modebtn=QPushButton("⚔"); self.modebtn.setFixedSize(44,44)
        self.modebtn.clicked.connect(self.mode_sig.emit)
        self.set_mode(DEFAULT_MODE)

        self.mapbtn=QPushButton("🗺"); self.mapbtn.setFixedSize(44,44)
        self.mapbtn.setStyleSheet(self._MAP_S); self.mapbtn.setToolTip("Open offline map")
        self.mapbtn.clicked.connect(self.map_sig.emit)

        self.send=QPushButton("SEND"); self.send.setFixedSize(78,44)
        self.send.clicked.connect(self._on_send)

        lay.addWidget(self.mic); lay.addWidget(self.status)
        lay.addWidget(self.inp,1)
        lay.addWidget(self.modebtn); lay.addWidget(self.mapbtn); lay.addWidget(self.send)

    def _on_send(self):
        t=self.inp.text().strip()
        if t: self.inp.clear(); self.send_sig.emit(t)

    def focus_input(self):
        """Put the caret back in the chat box. Called after anything that may
        have moved focus elsewhere — notably the embedded map."""
        self.inp.setFocus(Qt.FocusReason.OtherFocusReason)

    def set_status(self, text, color=C_DIM):
        self.status.setText(text)
        self.status.setStyleSheet(f"font-size:9px;letter-spacing:2px;color:{color};"
                                  "background:transparent;border:none;")

    def set_recording(self, on):
        self.mic.setStyleSheet(self._MIC_R if on else self._MIC_N)

    def set_mode(self, mode: str):
        cfg = MODES.get(mode, {})
        self.modebtn.setText(self._MODE_GLYPH.get(mode, "◉"))
        self.set_accent(cfg.get("accent", C_PROPOSER))
        self.modebtn.setToolTip(cfg.get("blurb", "") + "\nClick to cycle mode.")
        self.inp.setPlaceholderText({
            "assistant": "Ask anything…",
            "diogenes":  "State a position, or ask a question…",
            "survival":  "Describe the situation, or ask for a route…",
        }.get(mode, "Type a message…"))

    def set_accent(self, col: str):
        """Tint the mode button so the active product reads at a glance."""
        rgb = _rgb(col)
        self.modebtn.setStyleSheet(
            f"QPushButton{{background:rgba({rgb},16);border:1.5px solid {col};"
            f"border-radius:22px;color:{col};font-size:15px;padding:0;}}"
            f"QPushButton:hover{{background:rgba({rgb},40);}}")

    def lock(self, locked):
        self.send.setEnabled(not locked); self.inp.setEnabled(not locked)
        if not locked: self.inp.setFocus()


# ══════════════════════════════════════════════════════════════════
#  Background threads
# ══════════════════════════════════════════════════════════════════
class BrainWorker(QThread):
    stage = pyqtSignal(object)      # a Stage, as the debate unfolds
    done  = pyqtSignal(object)      # the finished Deliberation
    error = pyqtSignal(str)

    def __init__(self, brain, text):
        super().__init__(); self.brain=brain; self.text=text

    def run(self):
        try:
            delib = self.brain.deliberate(self.text, on_event=self.stage.emit)
            self.done.emit(delib)
        except Exception as e:
            self.error.emit(str(e))


class VoiceWorker(QThread):
    done   = pyqtSignal(str)
    status = pyqtSignal(str)
    error  = pyqtSignal(str)
    _model = None

    def run(self):
        import numpy as np, sounddevice as sd
        from config import (SAMPLE_RATE, SILENCE_THRESHOLD,
                            MIN_SILENCE_DURATION, MAX_RECORD_DURATION)
        if VoiceWorker._model is None:
            self.status.emit("LOADING…")
            from faster_whisper import WhisperModel
            VoiceWorker._model = WhisperModel(
                WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
        self.status.emit("LISTENING")
        chunk=int(SAMPLE_RATE*0.1); maxc=int(MAX_RECORD_DURATION/0.1)
        sil=int(MIN_SILENCE_DURATION/0.1)
        chunks=[]; sc=0; started=False
        try:
            with sd.InputStream(samplerate=SAMPLE_RATE,channels=1,dtype="int16") as s:
                for _ in range(maxc):
                    d,_=s.read(chunk); chunks.append(d.copy())
                    rms=int(np.abs(d).mean())
                    if rms>SILENCE_THRESHOLD: started=True; sc=0
                    elif started:
                        sc+=1
                        if sc>=sil: break
        except Exception as e: self.error.emit(f"Mic: {e}"); return
        if not started: self.status.emit("READY"); self.done.emit(""); return
        self.status.emit("TRANSCRIBING")
        audio=np.concatenate(chunks).flatten().astype(np.float32)/32768.0
        try:
            segs,_=VoiceWorker._model.transcribe(audio,beam_size=3,language="en",vad_filter=False)
            self.done.emit(" ".join(s.text.strip() for s in segs).strip())
        except Exception as e: self.error.emit(f"STT: {e}")


# ══════════════════════════════════════════════════════════════════
#  Speech shaping — a verdict is written to be read, not recited
# ══════════════════════════════════════════════════════════════════
_SECTION_RE = re.compile(
    r"^(VERDICT|RECOMMENDATION|DO THIS NOW|STEPS|WATCH FOR|UNRESOLVED|"
    r"CONFIDENCE|ASSUMPTIONS|RISKS|REVISED[^:]*|REMAINING RISKS)\s*:",
    re.IGNORECASE)


def speech_text(delib) -> str:
    """Trim a structured verdict down to something worth hearing aloud:
    the verdict line and the first three actions."""
    if getattr(delib, "mode", "") != "diogenes":
        return delib.answer

    lines = [l.strip() for l in delib.answer.splitlines() if l.strip()]
    verdict, steps, capture = "", [], False
    for l in lines:
        m = _SECTION_RE.match(l)
        if m:
            head = m.group(1).upper()
            rest = l.split(":", 1)[1].strip()
            if head in ("VERDICT", "RECOMMENDATION") and rest:
                verdict = rest
            capture = head in ("DO THIS NOW", "STEPS")
            if capture and rest:
                steps.append(rest)
            continue
        if capture and len(steps) < 3:
            steps.append(l.lstrip("0123456789.-) "))

    parts = [verdict] if verdict else []
    parts += steps[:3]
    spoken = " ".join(parts).strip()
    if not spoken:
        spoken = lines[0] if lines else delib.answer
    if delib.confidence in ("LOW", "MODERATE"):
        spoken += f" Confidence is {delib.confidence.lower()}."
    return spoken


# ══════════════════════════════════════════════════════════════════
#  Main window
# ══════════════════════════════════════════════════════════════════
class MainWindow(QWidget):
    _orb_sig    = pyqtSignal(str)
    _status_sig = pyqtSignal(str, str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(AGENT_NAME)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint |
                            Qt.WindowType.WindowStaysOnTopHint)
        # Size to what the screen actually offers. A fixed 1040x700 runs off
        # the edge on a scaled 1366-class display, which hides the input bar.
        sg = QApplication.primaryScreen().availableGeometry()
        w = min(1040, int(sg.width()  * 0.86))
        h = min(700,  int(sg.height() * 0.88))
        self.setMinimumSize(min(760, w), min(520, h))
        self.resize(w, h)
        self.move(sg.x() + (sg.width() - w)//2, sg.y() + (sg.height() - h)//2)

        self.brain=MaverickBrain()
        self._bw=None; self._vw=None; self._recording=False; self._msgs=0
        self._map_window=None

        self.mini_orb = MiniOrb()
        self.mini_orb.restore_requested.connect(self._restore)

        # ── Layout ──────────────────────────────────────────
        root=QVBoxLayout(self); root.setContentsMargins(1,1,1,1); root.setSpacing(0)
        self.titlebar=TitleBar(self); root.addWidget(self.titlebar)

        mid=QWidget(); mid.setStyleSheet(f"background:{C_BG};")
        ml=QHBoxLayout(mid); ml.setContentsMargins(0,0,0,0); ml.setSpacing(0)
        self.left=LeftPanel(); ml.addWidget(self.left)

        right=QWidget(); right.setStyleSheet("background:transparent;")
        rl=QVBoxLayout(right); rl.setContentsMargins(0,0,0,0); rl.setSpacing(0)

        # Mode strip — the primary navigation. Three products, not three tabs
        # of one, so switching here changes what the whole right side is.
        tabs=QWidget(); tabs.setFixedHeight(36)
        tabs.setStyleSheet("background:rgba(0,0,0,45);"
                           "border-bottom:1px solid rgba(0,212,255,28);")
        tl=QHBoxLayout(tabs); tl.setContentsMargins(16,0,16,0); tl.setSpacing(6)
        self._mode_buttons = {}
        for key in ("assistant", "diogenes", "survival"):
            b = self._mode_button(key)
            self._mode_buttons[key] = b
            tl.addWidget(b)
        tl.addStretch()

        # Only Diogenes has a transcript hiding behind the conversation.
        self._tab_critique = self._tab_button("// CRITIQUE KERNEL", 1)
        self._tab_dialogue = self._tab_button("// DIALOGUE", 0)
        tl.addWidget(self._tab_dialogue); tl.addWidget(self._tab_critique)

        self._route_lbl = QLabel("")
        self._route_lbl.setStyleSheet(f"color:{C_DIM};font-size:9px;letter-spacing:1px;"
                                      "background:transparent;border:none;")
        tl.addWidget(self._route_lbl)

        # ── Workspaces, one per mode ────────────────────────
        self.chat = ChatArea()

        self.dio_chat = ChatArea(
            "DIOGENES\n\nSTATE A POSITION AND IT\nWILL BE ATTACKED\n\n"
            "ASK A QUESTION AND THE\nANSWER WILL BE ATTACKED\n\n"
            "THIS TAKES MINUTES, NOT SECONDS")
        self.critique = CritiquePane()
        self.dio_stack = QStackedWidget()
        self.dio_stack.addWidget(self.dio_chat)
        self.dio_stack.addWidget(self.critique)

        self.map_pane = MapPane()
        self.surv_chat = ChatArea(
            "SURVIVAL GUIDE\n\nSET YOUR POSITION ON THE MAP\n"
            "FOR ADVICE THAT USES\nREAL TERRAIN\n\n"
            "ASK FOR A ROUTE:\n\"how do i get to X\"")
        survival_split = QSplitter(Qt.Orientation.Horizontal)
        survival_split.addWidget(self.map_pane)
        survival_split.addWidget(self.surv_chat)
        survival_split.setStretchFactor(0, 3)
        survival_split.setStretchFactor(1, 2)
        survival_split.setSizes([520, 380])
        survival_split.setHandleWidth(2)
        survival_split.setStyleSheet(
            "QSplitter::handle{background:rgba(0,212,255,40);}")

        self.stack = QStackedWidget()
        self.stack.addWidget(self.chat)          # 0 assistant
        self.stack.addWidget(self.dio_stack)     # 1 diogenes
        self.stack.addWidget(survival_split)     # 2 survival
        self._mode_index = {"assistant": 0, "diogenes": 1, "survival": 2}

        rl.addWidget(tabs); rl.addWidget(self.stack,1); ml.addWidget(right,1)
        root.addWidget(mid,1)

        self.bar=InputBar(); root.addWidget(self.bar)
        self._grip=QSizeGrip(self); self._grip.setFixedSize(14,14); self._grip.raise_()

        # ── Signal wiring ────────────────────────────────────
        self.bar.send_sig.connect(self._send)
        self.bar.mic_sig.connect(self._mic)
        self.bar.map_sig.connect(self._open_map)
        self.bar.mode_sig.connect(self._cycle_mode)
        self.titlebar.collapse_sig.connect(self._collapse)
        self._orb_sig.connect(self._set_orb_state)
        self._status_sig.connect(self.bar.set_status)

        self._switch_mode(self.brain.mode)
        self._refresh_route_label()
        rt=QTimer(self); rt.timeout.connect(self._refresh_route_label); rt.start(5000)

    # ── Mode strip ───────────────────────────────────────────
    def _mode_button(self, key: str) -> QPushButton:
        b = QPushButton(MODES[key]["label"])
        b.setFixedHeight(26); b.setCheckable(True); b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setToolTip(MODES[key]["blurb"])
        b.clicked.connect(lambda: self._switch_mode(key))
        return b

    def _switch_mode(self, key: str):
        if key not in MODES:
            return
        self.brain.set_mode(key)
        self.stack.setCurrentIndex(self._mode_index[key])

        accent = MODES[key]["accent"]
        for k, b in self._mode_buttons.items():
            on = (k == key)
            b.setChecked(on)
            col = MODES[k]["accent"] if on else C_DIM
            bg = f"rgba({_rgb(MODES[k]['accent'])},26)" if on else "transparent"
            b.setStyleSheet(
                f"QPushButton{{background:{bg};border:none;color:{col};"
                f"font-size:10px;letter-spacing:3px;padding:4px 13px;border-radius:3px;}}"
                f"QPushButton:hover{{color:{C_TEXT};}}")

        # The critique sub-tabs only mean anything inside Diogenes.
        is_dio = (key == "diogenes")
        self._tab_dialogue.setVisible(is_dio)
        self._tab_critique.setVisible(is_dio)
        if is_dio:
            self._select_tab(0)

        if key == "survival":
            self.map_pane.ensure_loaded()

        self.left.set_mode(key)
        self.bar.set_mode(key)
        self.bar.set_accent(accent)
        # Switching into survival loads the map, which would otherwise leave
        # the caret inside the web view instead of the chat box.
        QTimer.singleShot(0, self.bar.focus_input)

    def _active_chat(self):
        return {"assistant": self.chat, "diogenes": self.dio_chat,
                "survival": self.surv_chat}[self.brain.mode]

    # ── Diogenes sub-tabs ────────────────────────────────────
    def _tab_button(self, text: str, index: int) -> QPushButton:
        b = QPushButton(text); b.setFixedHeight(26); b.setCheckable(True)
        b.clicked.connect(lambda: self._select_tab(index))
        return b

    def _select_tab(self, index: int):
        self.dio_stack.setCurrentIndex(index)
        for i, b in enumerate((self._tab_dialogue, self._tab_critique)):
            on = (i == index)
            b.setChecked(on)
            col = C_ADVERSARY if on else C_DIM
            bg  = "rgba(255,107,53,22)" if on else "transparent"
            b.setStyleSheet(
                f"QPushButton{{background:{bg};border:none;color:{col};"
                f"font-size:10px;letter-spacing:3px;padding:4px 12px;border-radius:3px;}}"
                f"QPushButton:hover{{color:{C_TEXT};}}")

    def _refresh_route_label(self):
        d = ROUTER.evaluate()
        self._route_lbl.setText(
            f"{d.tier} · {d.available_gb:.1f} GB FREE · "
            f"{'DIVERSE' if d.diverse else 'SINGLE-MODEL'}")
        self._route_lbl.setToolTip(ROUTER.status())

    # ── Orb state (keeps both orbs in sync) ─────────────────
    def _set_orb_state(self, state: str):
        self.left.orb.set_state(state)
        self.mini_orb.set_state(state)

    # ── Collapse / restore ───────────────────────────────────
    def _collapse(self):
        sg  = QApplication.primaryScreen().geometry()
        self.mini_orb.move(sg.width() - 86, 20)
        self.mini_orb.set_state(self.left.orb._st)
        self.mini_orb.show()
        self.hide()

    def _restore(self):
        self.mini_orb.hide()
        self.show()
        self.raise_()
        self.activateWindow()

    # ── Window paint & resize ────────────────────────────────
    def paintEvent(self, _):
        p=QPainter(self); p.setPen(QPen(QColor(0,212,255,55),1))
        p.setBrush(Qt.BrushStyle.NoBrush); p.drawRect(0,0,self.width()-1,self.height()-1); p.end()
    def resizeEvent(self, e):
        super().resizeEvent(e); self._grip.move(self.width()-14,self.height()-14)
    def showEvent(self, e):
        super().showEvent(e); self._grip.move(self.width()-14,self.height()-14)

    # ── Mode cycle (keyboard / mode button) ──────────────────
    def _cycle_mode(self):
        order = ["assistant", "diogenes", "survival"]
        nxt = order[(order.index(self.brain.mode) + 1) % len(order)]
        self._switch_mode(nxt)

    # ── Chat / LLM ───────────────────────────────────────────
    def _send(self, text: str):
        # Map commands are handled locally (no LLM round-trip)
        spec, label = parse_map_intent(text)
        if spec is not None:
            chat = self._active_chat()
            chat.add_message("user", text)

            # A place the built-in city list does not know still exists in the
            # tile data, so resolve it there rather than dumping the user on a
            # view of the whole country.
            if spec.startswith("find:"):
                name = spec[len("find:"):]
                hit = self._lookup_place(name)
                if hit is None:
                    chat.add_message(
                        "bot", f"No place called \"{name}\" is in the map data. "
                               "Check the spelling, or try the nearest town — "
                               "small hamlets are often unnamed in "
                               "OpenStreetMap even where the area is mapped.")
                    return
                spec = f"{hit['lon']},{hit['lat']},14"
                label = (f" — {hit['name']} "
                         f"({human_km(hit['distance_m'])} {hit['bearing']})")

            chat.add_message("bot", f"Opening the offline map{label}.")

            if self.brain.mode == "survival":
                if spec == "india":
                    self.map_pane.fly_to(78.9629, 22.5, 4)
                else:
                    lon, lat, zoom = (float(v) for v in spec.split(","))
                    self.map_pane.fly_to(lon, lat, zoom)
            else:
                self._open_map(None if spec == "india" else spec)

            # The map may have taken the keyboard on load; hand it back so the
            # next message can just be typed.
            QTimer.singleShot(0, self.bar.focus_input)
            return

        # A message may borrow another mode with a prefix; follow it so the
        # reply lands in the workspace the user will actually be looking at.
        preview = self.brain.preview(text)
        target = preview["mode"]
        if target != self.brain.mode:
            self._switch_mode(target)

        self._active_chat().add_message("user", text)

        if target == "diogenes":
            self.critique.separator(f"{preview.get('stance','question').upper()}: {text[:44]}")
            self.critique.add_stage(_note_stage(
                "Diogenes engaged — the "
                + ("user's own position" if preview.get("stance") == "claim"
                   else "proposed answer")
                + " goes under attack."))
            self._set_orb_state("debating")
            self.bar.set_status("ARGUING", C_ADVERSARY)
            self.titlebar.set_status("DIOGENES", C_ADVERSARY)
            self._select_tab(1)
        elif target == "survival":
            self._set_orb_state("thinking")
            state = "ROUTING" if preview.get("route") else "ASSESSING"
            self.bar.set_status(state, C_OK)
            self.titlebar.set_status("SURVIVAL", C_OK)
            if not preview.get("has_position"):
                self.surv_chat.add_message(
                    "bot", "No position set — answering generally. Drop a pin "
                           "with ◎ SET POSITION for advice that uses the real "
                           "terrain around you.")
        else:
            self._set_orb_state("thinking")
            self.bar.set_status("PROCESSING", C_WARN)
            self.titlebar.set_status("THINKING", C_WARN)

        self.bar.lock(True)
        self._bw=BrainWorker(self.brain,text)
        self._bw.stage.connect(self._on_stage)
        self._bw.done.connect(self._on_reply)
        self._bw.error.connect(self._on_err)
        self._bw.start()

    def _lookup_place(self, name: str):
        """Resolve a place name against the offline gazetteer.

        Nearby first, so 'the station' means the user's; then the whole tile
        set, so 'a map of Howrah' works from Vellore. Searching only locally
        reported a city 1500 km away as missing from a map that contained it.
        """
        try:
            import geo
            import survival
            here = survival.POSITION.here
            near = here.as_tuple() if here else MAP_DEFAULT_CENTER
            hits = geo.find_place_anywhere(name, near)
            return hits[0] if hits else None
        except Exception:
            return None

    def _on_stage(self, stage):
        """A pipeline step finished — render it and mirror progress in the bar."""
        if self.brain.mode != "diogenes":
            # Only Diogenes has a transcript; elsewhere a note is just status.
            if stage.kind == "note":
                self.bar.set_status("ROUTING", C_DIM)
            return

        self.critique.add_stage(stage)
        label = {
            "propose":   ("POSITION",    C_PROPOSER),
            "challenge": ("CHALLENGED",  C_ADVERSARY),
            "defend":    ("DEFENDING",   C_PROPOSER),
            "arbitrate": ("ARBITRATING", C_ARBITER),
            "note":      ("ROUTING",     C_DIM),
            "probe":     ("PROBING",     C_DIM),
        }.get(stage.kind)
        if label:
            self.bar.set_status(label[0], label[1])

    def _on_reply(self, delib):
        self._msgs+=1; self.left.set_val("MSGS",str(self._msgs))
        self.left.set_engine(delib)

        chat = {"assistant": self.chat, "diogenes": self.dio_chat,
                "survival": self.surv_chat}.get(
                    getattr(delib, "mode", self.brain.mode), self.chat)

        if getattr(delib, "mode", "") == "diogenes":
            chat.add_verdict(delib)
            self._select_tab(0)
        else:
            chat.add_message("bot", delib.answer)

        # A route computed from chat belongs on the map too, not just in prose.
        if getattr(delib, "route_origin", None) and getattr(delib, "route_dest", None):
            self.map_pane.show_route(delib.route_origin, delib.route_dest)

        self._set_orb_state("speaking")
        self.bar.lock(False); self.bar.set_status("SPEAKING","#3d8bff")
        self.titlebar.set_status("SPEAKING","#3d8bff")
        threading.Thread(target=self._tts,args=(speech_text(delib),),daemon=True).start()

    def _on_err(self, err: str):
        self._active_chat().add_message("bot",f"[Error] {err}")
        self._set_orb_state("standby")
        self.bar.lock(False); self.bar.set_status("ERROR",C_BAD)
        self.titlebar.set_status("ERROR",C_BAD)

    def _tts(self, text: str):
        try:
            import pyttsx3
            e=pyttsx3.init(); vs=e.getProperty("voices")
            if vs: e.setProperty("voice",vs[0].id)
            e.setProperty("rate",175); e.say(text); e.runAndWait()
        except Exception: pass
        self._orb_sig.emit("standby")
        self._status_sig.emit("READY",C_DIM)
        QTimer.singleShot(0,lambda: self.titlebar.set_status("ONLINE",C_OK))

    # ── Voice ────────────────────────────────────────────────
    def _mic(self):
        if self._recording: return
        self._recording=True; self.bar.set_recording(True)
        self._set_orb_state("listening"); self.titlebar.set_status("LISTENING",C_OK)
        self._vw=VoiceWorker()
        self._vw.done.connect(self._on_voice)
        self._vw.status.connect(self._on_vstatus)
        self._vw.error.connect(self._on_verr)
        self._vw.finished.connect(lambda: setattr(self,"_recording",False))
        self._vw.start()

    def _on_voice(self, text: str):
        self.bar.set_recording(False)
        if text: self._send(text)
        else:
            self._set_orb_state("standby"); self.bar.set_status("NO AUDIO",C_DIM)
            self.titlebar.set_status("ONLINE",C_OK)

    def _on_vstatus(self, s: str):
        col={"LISTENING":C_OK,"LOADING…":C_WARN,"TRANSCRIBING":C_WARN}.get(s,C_DIM)
        self.bar.set_status(s,col)
        if s=="LISTENING": self._set_orb_state("listening")
        elif s in("TRANSCRIBING","LOADING…"): self._set_orb_state("thinking")

    def _on_verr(self, err: str):
        self.bar.set_recording(False); self._set_orb_state("standby")
        self.bar.set_status("MIC ERR",C_BAD); self.titlebar.set_status("MIC ERR",C_BAD)
        self._recording=False

    # ── Offline map ─────────────────────────────────────────
    def _open_map(self, fly_to=None):
        if self._map_window is None:
            try:
                from map_window import MapWindow
                self._map_window = MapWindow()
            except Exception as e:
                self.chat.add_message(
                    "bot",
                    "[Map] Could not open the map window: " + str(e) +
                    "\nMake sure PyQt6-WebEngine is installed: pip install PyQt6-WebEngine")
                return
        self._map_window.open_map(fly_to)


def _note_stage(text: str):
    """Build a system Stage without importing the dataclass everywhere."""
    from diogenes import Stage
    return Stage(kind="note", role="system", model="—", text=text)


# ══════════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════════
def main():
    import ollama
    # Windows consoles default to cp1252, which cannot encode the box-drawing
    # banner — and dies outright when stdout is redirected to a file.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    print(f"\n{'═'*66}\n  {AGENT_NAME}  —  {AGENT_LONG}\n{'═'*66}\n")
    try:
        names=[m.model for m in ollama.list().models]
        if not names:
            print(f"  ✗  No models installed. Run: ollama pull {OLLAMA_MODEL}")
            sys.exit(1)
        print(f"  ✓  Ollama running — {len(names)} model(s) available.")
    except Exception:
        print("  ✗  Ollama not running. Start with:  ollama serve")
        sys.exit(1)

    print("\n" + ROUTER.status() + "\n")
    if len(ROUTER.decision.installed) < 2:
        print("  ⚠  Only one model installed — the adversary runs as a separate")
        print("     persona on the same weights. For true cross-model critique:")
        print("       ollama pull qwen2.5:3b      (or gemma2:2b on tight RAM)\n")

    app=QApplication(sys.argv); app.setStyleSheet(APP_STYLE)
    win=MainWindow(); win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
