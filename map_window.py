"""
map_window.py  —  Offline map pop-out window for MAVERICK

A frameless, draggable window that hosts a MapLibre GL JS map (served locally
by map_server.py) inside a QWebEngineView. Fully offline once india.mbtiles and
the bundled assets are in place.

Requires: PyQt6-WebEngine  (pip install PyQt6-WebEngine)
"""

import os

# WebGL software fallback for machines without a dedicated GPU.
# MUST be set before QApplication is constructed. app.py also sets this;
# setting it here too is harmless and covers standalone use of this module.
os.environ.setdefault(
    "QTWEBENGINE_CHROMIUM_FLAGS",
    "--enable-unsafe-swiftshader --ignore-gpu-blocklist --enable-webgl",
)

from PyQt6.QtWidgets import (
    QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QSizeGrip, QFrame,
)
from PyQt6.QtCore import Qt, QUrl, QTimer
from PyQt6.QtGui import QPainter, QColor, QPen

try:
    from PyQt6.QtWebEngineWidgets import QWebEngineView
    _WEBENGINE_OK = True
except Exception:
    _WEBENGINE_OK = False

import map_server


# Resolve the mbtiles path: prefer config override, else map_server default
try:
    from config import MBTILES_PATH as _CFG_MB
except Exception:
    _CFG_MB = None
MBTILES = _CFG_MB or map_server.MBTILES


class MapTitleBar(QWidget):
    def __init__(self, win):
        super().__init__(win)
        self._win = win; self._drag = None
        self.setFixedHeight(44)
        self.setStyleSheet("background:#030b14;"
                           "border-bottom:1px solid rgba(0,212,255,40);")
        lay = QHBoxLayout(self); lay.setContentsMargins(16, 0, 10, 0); lay.setSpacing(0)

        title = QLabel("◇  OFFLINE MAP  ·  INDIA")
        title.setStyleSheet("font-family:'Courier New';font-size:12px;font-weight:bold;"
                            "color:#00d4ff;letter-spacing:4px;"
                            "background:transparent;border:none;")

        def ctrl(label, hover, action):
            b = QPushButton(label); b.setFixedSize(30, 30)
            b.setStyleSheet(
                f"QPushButton{{background:transparent;border:none;color:#4a7090;font-size:13px;}}"
                f"QPushButton:hover{{background:{hover};color:#c8e8f8;border-radius:3px;}}")
            b.clicked.connect(action); return b

        lay.addWidget(title); lay.addStretch()
        lay.addWidget(ctrl("─", "rgba(255,255,255,14)", win.hide))
        lay.addWidget(ctrl("✕", "rgba(255,51,102,180)", win.hide))

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag = e.globalPosition().toPoint()

    def mouseMoveEvent(self, e):
        if e.buttons() == Qt.MouseButton.LeftButton and self._drag:
            d = e.globalPosition().toPoint() - self._drag
            self._drag = e.globalPosition().toPoint()
            self._win.move(self._win.pos() + d)

    def mouseReleaseEvent(self, _):
        self._drag = None


class MapWindow(QWidget):
    """Frameless pop-out map. Call .open_map() to show + start the server."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("MAVERICK Map")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint |
                            Qt.WindowType.WindowStaysOnTopHint)
        self.resize(900, 640)
        self.setMinimumSize(480, 360)

        self._server_started = False

        root = QVBoxLayout(self); root.setContentsMargins(1, 1, 1, 1); root.setSpacing(0)
        self._titlebar = MapTitleBar(self)
        root.addWidget(self._titlebar)

        # Banner shown when the map data file is missing
        self._banner = QLabel()
        self._banner.setWordWrap(True)
        self._banner.setStyleSheet(
            "background:rgba(255,204,0,18);color:#ffcc00;"
            "border-bottom:1px solid rgba(255,204,0,60);"
            "font-family:'Courier New';font-size:11px;letter-spacing:1px;padding:8px 14px;")
        self._banner.hide()
        root.addWidget(self._banner)

        if _WEBENGINE_OK:
            self._view = QWebEngineView()
            self._view.setStyleSheet("background:#f5f4f1;")
            root.addWidget(self._view, 1)
        else:
            self._view = None
            msg = QLabel(
                "PyQt6-WebEngine is not installed.\n\n"
                "Install it with:\n    pip install PyQt6-WebEngine\n\n"
                "then reopen the map.")
            msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
            msg.setStyleSheet("color:#ff6688;font-family:'Courier New';"
                             "font-size:13px;line-height:1.6;padding:40px;")
            root.addWidget(msg, 1)

        self._grip = QSizeGrip(self); self._grip.setFixedSize(14, 14)

    # ── Cyan border to match MAVERICK ───────────────────────────
    def paintEvent(self, _):
        p = QPainter(self)
        p.setPen(QPen(QColor(0, 212, 255, 55), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(0, 0, self.width() - 1, self.height() - 1)
        p.end()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._grip.move(self.width() - 14, self.height() - 14)

    # ── Public API ──────────────────────────────────────────────
    def open_map(self, fly_to: str | None = None):
        """
        Show the map window. Starts the local server on first call.
        `fly_to` may be a 'lng,lat,zoom' string to jump to a location.
        """
        if not _WEBENGINE_OK:
            self.show(); self.raise_(); self.activateWindow()
            return

        if not self._server_started:
            port, ok = map_server.start_server(MBTILES)
            self._port = port
            self._server_started = True

            if not ok:
                self._banner.setText(
                    "⚠  india.mbtiles not found in map_assets/ — the map will be "
                    "blank until you generate it. See MAP_SETUP.md (Planetiler step).")
                self._banner.show()

            self._view.load(QUrl(f"http://127.0.0.1:{port}/"))

        self.show(); self.raise_(); self.activateWindow()

        if fly_to:
            # give the map a moment to init, then fly
            QTimer.singleShot(1200, lambda: self._fly(fly_to))

    def _fly(self, spec: str):
        try:
            lng, lat, zoom = [s.strip() for s in spec.split(",")]
            js = (f"map && map.flyTo({{center:[{lng},{lat}],"
                  f"zoom:{zoom},speed:1.8}});")
            self._view.page().runJavaScript(js)
        except Exception:
            pass
