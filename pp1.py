"""pp1: visual devices for CS 110, Programming Principles I.

Students write ordinary Python that drives a ready-made device; the device shows
what their code did. When a cell finishes, the picture becomes a replay player:
students can step backward and forward through every call their code made,
seeing which line of their code made it.

Devices
    Grid(width, height)      an LED-style grid of colored pixels
    Robot(width, height)     a robot in a room that can move, turn, and paint
    Robot(w, h, start=(x, y))  the same, starting at column x, row y
    Robot(world=MAP)         the same, in a room drawn as a text map

Pictures
    load_picture(name, w, h)   a built-in picture as rows of (r, g, b) colors,
                               to draw on a Grid

Works in Google Colab, Jupyter, and VS Code notebooks. Outside a notebook (or
with show=False) the devices run without a picture; print(device) gives a text
picture, and device.save_html("file.html") writes a replay page.

Design: every device keeps a "view", a dict of SVG element -> attributes. After
each call the device diffs the old and new views, so a step is just a short list
of attribute changes. The live picture is SVG drawn in Python; the replay player
is a small generic script that applies those changes forward or backward. A
different front end (a VS Code webview, say) only has to understand the same
steps.
"""

import difflib
import html
import json
import linecache
import os
import re
import sys
import time
import uuid
import weakref
from collections import deque

__version__ = "0.1.0"
__all__ = ["Grid", "Robot", "RobotCrash", "load_picture", "PICTURES"]

MAX_STEPS = 3000          # replay keeps the most recent steps
LIVE_REFRESH = 0.15       # seconds between live redraws when delay is 0

_THIS_FILE = os.path.normcase(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------

_CSS_COLORS = set("""
aliceblue antiquewhite aqua aquamarine azure beige bisque black blanchedalmond
blue blueviolet brown burlywood cadetblue chartreuse chocolate coral
cornflowerblue cornsilk crimson cyan darkblue darkcyan darkgoldenrod darkgray
darkgreen darkgrey darkkhaki darkmagenta darkolivegreen darkorange darkorchid
darkred darksalmon darkseagreen darkslateblue darkslategray darkslategrey
darkturquoise darkviolet deeppink deepskyblue dimgray dimgrey dodgerblue
firebrick floralwhite forestgreen fuchsia gainsboro ghostwhite gold goldenrod
gray green greenyellow grey honeydew hotpink indianred indigo ivory khaki
lavender lavenderblush lawngreen lemonchiffon lightblue lightcoral lightcyan
lightgoldenrodyellow lightgray lightgreen lightgrey lightpink lightsalmon
lightseagreen lightskyblue lightslategray lightslategrey lightsteelblue
lightyellow lime limegreen linen magenta maroon mediumaquamarine mediumblue
mediumorchid mediumpurple mediumseagreen mediumslateblue mediumspringgreen
mediumturquoise mediumvioletred midnightblue mintcream mistyrose moccasin
navajowhite navy oldlace olive olivedrab orange orangered orchid palegoldenrod
palegreen paleturquoise palevioletred papayawhip peachpuff peru pink plum
powderblue purple rebeccapurple red rosybrown royalblue saddlebrown salmon
sandybrown seagreen seashell sienna silver skyblue slateblue slategray
slategrey snow springgreen steelblue tan teal thistle tomato turquoise violet
wheat white whitesmoke yellow yellowgreen
""".split())


def _color(value, name="color"):
    """Return a color in one standard form: a lowercase name or '#rrggbb'."""
    if isinstance(value, str):
        text = value.strip().lower().replace(" ", "")
        if text in _CSS_COLORS:
            return text
        if re.fullmatch(r"#[0-9a-f]{6}", text):
            return text
        if re.fullmatch(r"#[0-9a-f]{3}", text):
            return "#" + "".join(ch * 2 for ch in text[1:])
        message = f"{value!r} isn't a color name I know."
        close = difflib.get_close_matches(text, sorted(_CSS_COLORS), n=1)
        if close:
            message += f" Did you mean {close[0]!r}?"
        message += " Use a name like 'red' or 'skyblue', or a code like '#ff8800'."
        raise ValueError(message)
    if isinstance(value, (tuple, list)) and len(value) == 3:
        if all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 255 for v in value):
            return "#%02x%02x%02x" % tuple(value)
        raise ValueError(f"{name} {value!r}: an (r, g, b) color needs three whole numbers from 0 to 255.")
    raise TypeError(f"{name} must be a string like 'red' or an (r, g, b) tuple, not {type(value).__name__} {value!r}.")


def _whole(value, name, limit):
    """Check that value is an int from 0 to limit - 1."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a whole number (an int), not {type(value).__name__} {value!r}.")
    if not 0 <= value < limit:
        raise IndexError(f"{name} = {value} is off the grid: {name} goes from 0 to {limit - 1}.")
    return value


# ---------------------------------------------------------------------------
# Where in the student's code a call came from
# ---------------------------------------------------------------------------

def _caller():
    frame = sys._getframe(1)
    while frame is not None and os.path.normcase(os.path.abspath(frame.f_code.co_filename)) == _THIS_FILE:
        frame = frame.f_back
    if frame is None:
        return {"f": "", "n": 0, "c": ""}
    code = frame.f_code
    text = linecache.getline(code.co_filename, frame.f_lineno).strip()
    func = "" if code.co_name == "<module>" else code.co_name
    return {"f": func, "n": frame.f_lineno, "c": text}


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------

_live_devices = weakref.WeakSet()


def _in_notebook():
    if os.environ.get("PP1_HEADLESS"):
        return False
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and hasattr(shell, "kernel")


class _Headless:
    """No picture: for tests, scripts, and show=False."""
    def open(self, device): pass
    def changed(self, device): pass
    def finish(self, device): pass


class _Notebook:
    """Live SVG while a cell runs; a replay player when it finishes."""

    def __init__(self):
        self.handle = None
        self.last_draw = 0.0
        self.dirty = False
        self.player_at = -1       # step count when the player was last drawn

    def open(self, device):
        from IPython.display import display, HTML
        self.handle = display(HTML(device._live_html()), display_id=True)
        self.last_draw = time.monotonic()
        self.player_at = -1
        _live_devices.add(device)

    def _draw(self, html_text):
        from IPython.display import HTML
        if self.handle is not None:
            self.handle.update(HTML(html_text))
        self.last_draw = time.monotonic()

    def changed(self, device):
        if device._delay > 0:
            self._draw(device._live_html())
            time.sleep(device._delay)
            self.dirty = False
        elif time.monotonic() - self.last_draw >= LIVE_REFRESH:
            self._draw(device._live_html())
            self.dirty = False
        else:
            self.dirty = True

    def finish(self, device):
        if device._step_total != self.player_at:
            self._draw(device._player_html())
            self.player_at = device._step_total
        self.dirty = False


def _finish_all(*args):
    for device in list(_live_devices):
        try:
            device._renderer.finish(device)
        except Exception:
            pass


def _install_hook():
    if not _in_notebook():
        return
    from IPython import get_ipython
    shell = get_ipython()
    old = getattr(shell, "_pp1_finish_hook", None)
    if old is not None:
        try:
            shell.events.unregister("post_run_cell", old)
        except ValueError:
            pass
    shell.events.register("post_run_cell", _finish_all)
    shell._pp1_finish_hook = _finish_all


_install_hook()


# ---------------------------------------------------------------------------
# Shared device machinery
# ---------------------------------------------------------------------------

_STYLE = """
<style>
.pp1{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#1f2933;display:inline-block;
  background:#f4f5f7;border:1px solid #d5d9e0;border-radius:8px;padding:10px 12px;margin:4px 0}
.pp1 .pp1-title{font-size:13px;font-weight:600;margin-bottom:6px;color:#334155}
.pp1 .pp1-title span{font-weight:400;color:#64748b}
.pp1 svg{display:block}
.pp1 .pp1-bar{display:flex;align-items:center;gap:4px;margin-top:8px;flex-wrap:wrap}
.pp1 button{font:12px system-ui,sans-serif;padding:3px 8px;border:1px solid #b8c0cc;border-radius:4px;
  background:#fff;color:#1f2933;cursor:pointer;min-width:30px}
.pp1 button:hover{background:#e8edf5}
.pp1 input[type=range]{flex:1;min-width:120px;margin:0 6px}
.pp1 .pp1-count{font-size:12px;color:#475569;min-width:110px;text-align:right}
.pp1 .pp1-line{font:12px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;margin-top:6px;
  padding:5px 8px;background:#fff;border:1px solid #dde2e8;border-radius:4px;min-height:16px;
  white-space:pre;overflow-x:auto;max-width:560px}
.pp1 .pp1-line .pp1-where{color:#64748b}
.pp1 .pp1-line .pp1-op{color:#0b5e9c}
.pp1 .pp1-note{font-size:11px;color:#94a3b8;margin-top:4px}
.pp1 .pp1-robot{transition:transform .12s ease}
</style>
"""

_PLAYER_JS = """
<script>
(function(){
  var uid = %(uid)s, steps = %(steps)s, root = document.getElementById(uid);
  if (!root) return;
  var pos = steps.length, timer = null;
  var slider = root.querySelector(".pp1-slider"), count = root.querySelector(".pp1-count"),
      line = root.querySelector(".pp1-line"), playBtn = root.querySelector("[data-a=play]");
  function apply(i, forward) {
    var p = steps[i].p;
    for (var k = 0; k < p.length; k++) {
      var el = document.getElementById(uid + "-" + p[k][0]);
      if (!el) continue;
      var v = forward ? p[k][3] : p[k][2];
      if (p[k][1] === "text") el.textContent = v; else el.setAttribute(p[k][1], v);
    }
  }
  function esc(s){ return String(s).replace(/[&<>]/g, function(c){return {"&":"&amp;","<":"&lt;",">":"&gt;"}[c];}); }
  function show() {
    slider.value = pos;
    count.textContent = pos === 0 ? "start" : "step " + pos + " of " + steps.length;
    if (pos === 0) { line.innerHTML = '<span class="pp1-where">before the first call</span>'; return; }
    var s = steps[pos - 1], where = s.f ? s.f + ", line " + s.n : (s.n ? "line " + s.n : "");
    line.innerHTML = (where ? '<span class="pp1-where">' + esc(where) + ':</span>  ' : "") +
      esc(s.c || "") + '\\n<span class="pp1-op">  ' + esc(s.d) + '</span>';
  }
  function go(t) {
    t = Math.max(0, Math.min(steps.length, t));
    while (pos < t) { apply(pos, true); pos++; }
    while (pos > t) { pos--; apply(pos, false); }
    show();
  }
  function stop(){ if (timer) { clearInterval(timer); timer = null; } playBtn.textContent = "Play"; }
  function play() {
    if (timer) { stop(); return; }
    if (pos >= steps.length) go(0);
    var every = Math.max(20, Math.min(300, 8000 / Math.max(1, steps.length)));
    playBtn.textContent = "Pause";
    timer = setInterval(function(){ if (pos >= steps.length) stop(); else go(pos + 1); }, every);
  }
  root.querySelectorAll("button").forEach(function(b){
    b.addEventListener("click", function(){
      var a = b.getAttribute("data-a");
      if (a === "play") { play(); return; }
      stop();
      if (a === "first") go(0); else if (a === "back") go(pos - 1);
      else if (a === "fwd") go(pos + 1); else if (a === "last") go(steps.length);
    });
  });
  slider.addEventListener("input", function(){ stop(); go(parseInt(slider.value, 10)); });
  show();
})();
</script>
"""


def _attrs(d):
    return "".join(f' {k}="{html.escape(str(v), quote=True)}"' for k, v in d.items() if k != "text")


class _Device:
    _kind = "Device"

    def __init__(self, delay, show, title):
        self._uid = "pp1-" + uuid.uuid4().hex[:10]
        self._delay = float(delay)
        self._title = title
        self._steps = deque(maxlen=MAX_STEPS)
        self._step_total = 0
        self._renders = 0
        self._view = self._make_view()
        if show and _in_notebook():
            self._renderer = _Notebook()
        else:
            self._renderer = _Headless()
        self._renderer.open(self)

    # --- subclasses provide these ---
    def _make_view(self):
        raise NotImplementedError

    def _svg(self, view, uid):
        raise NotImplementedError

    def _subtitle(self):
        return ""

    # --- recording ---
    def _record(self, description):
        new = self._make_view()
        patch = []
        for key, attrs in new.items():
            old_attrs = self._view.get(key, {})
            for attr, value in attrs.items():
                old = old_attrs.get(attr)
                if old != value:
                    patch.append([key, attr, old, value])
        step = {"d": description, "p": patch}
        step.update(_caller())
        self._steps.append(step)
        self._step_total += 1
        self._view = new
        self._renderer.changed(self)

    # --- pictures ---
    def _next_render_id(self):
        self._renders += 1
        return f"{self._uid}-r{self._renders}"

    def _heading(self, uid):
        sub = self._view.get("sub", {}).get("text", "")
        return (f'<div class="pp1-title">{html.escape(self._title)} <span>&middot; '
                f'<span id="{uid}-sub">{html.escape(sub)}</span></span></div>')

    def _live_html(self):
        rid = self._next_render_id()
        return (_STYLE + f'<div class="pp1" id="{rid}">' + self._heading(rid)
                + self._svg(self._view, rid)
                + '<div class="pp1-note">running...</div></div>')

    def _player_html(self):
        rid = self._next_render_id()
        steps = list(self._steps)
        n = len(steps)
        note = ""
        if self._step_total > n:
            note = (f'<div class="pp1-note">The replay keeps the last {n} of '
                    f'{self._step_total} steps.</div>')
        if n == 0:
            return (_STYLE + f'<div class="pp1" id="{rid}">' + self._heading(rid)
                    + self._svg(self._view, rid) + note + '</div>')
        bar = ('<div class="pp1-bar">'
               '<button data-a="first" title="Start">|&lt;</button>'
               '<button data-a="back" title="Step back">&lt;</button>'
               '<button data-a="play">Play</button>'
               '<button data-a="fwd" title="Step forward">&gt;</button>'
               '<button data-a="last" title="End">&gt;|</button>'
               f'<input class="pp1-slider" type="range" min="0" max="{n}" value="{n}">'
               '<span class="pp1-count"></span></div>'
               '<div class="pp1-line"></div>')
        script = _PLAYER_JS % {
            "uid": json.dumps(rid),
            "steps": json.dumps(steps, separators=(",", ":")).replace("</", "<\\/"),
        }
        return (_STYLE + f'<div class="pp1" id="{rid}">' + self._heading(rid)
                + self._svg(self._view, rid) + bar + note + '</div>' + script)

    # --- public ---
    def show(self):
        """Show the device again, below the current cell."""
        if _in_notebook():
            self._renderer = _Notebook()
            self._renderer.open(self)

    def save_html(self, path):
        """Write a web page with the replay player to path."""
        page = ('<!DOCTYPE html><html><head><meta charset="utf-8"><title>'
                + html.escape(self._title) + '</title></head><body>'
                + self._player_html() + '</body></html>')
        with open(path, "w", encoding="utf-8") as f:
            f.write(page)
        return path


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

class Grid(_Device):
    """A grid of colored pixels, like an LED matrix.

    x is the column (0 at the left) and y is the row (0 at the top).

        grid = Grid(8, 6)
        grid.set_pixel(0, 0, "red")       # top-left corner
        grid.set_pixel(7, 5, "blue")      # bottom-right corner
        grid.get_pixel(0, 0)              # 'red'

    Colors are names ('red', 'skyblue'), codes ('#ff8800'), or (r, g, b) tuples.
    """
    _kind = "Grid"

    def __init__(self, width=10, height=10, background="black", *, delay=0, show=True, title=None):
        if isinstance(width, bool) or not isinstance(width, int) or not 1 <= width <= 64:
            raise ValueError(f"width must be a whole number from 1 to 64, not {width!r}.")
        if isinstance(height, bool) or not isinstance(height, int) or not 1 <= height <= 64:
            raise ValueError(f"height must be a whole number from 1 to 64, not {height!r}.")
        self._w, self._h = width, height
        self._background = _color(background, "background")
        self._cells = [[self._background] * width for _ in range(height)]
        self.writes = 0
        super().__init__(delay, show, title or f"Grid {width} x {height}")

    @property
    def width(self):
        """How many columns: x goes from 0 to width - 1."""
        return self._w

    @property
    def height(self):
        """How many rows: y goes from 0 to height - 1."""
        return self._h

    def set_pixel(self, x, y, color):
        """Color the pixel in column x, row y."""
        _whole(x, "x", self._w)
        _whole(y, "y", self._h)
        c = _color(color)
        self._cells[y][x] = c
        self.writes += 1
        self._record(f"set_pixel({x}, {y}, {c!r})")

    def get_pixel(self, x, y):
        """Return the color of the pixel in column x, row y."""
        _whole(x, "x", self._w)
        _whole(y, "y", self._h)
        return self._cells[y][x]

    def fill(self, color):
        """Color every pixel."""
        c = _color(color)
        self._cells = [[c] * self._w for _ in range(self._h)]
        self.writes += self._w * self._h
        self._record(f"fill({c!r})")

    def clear(self):
        """Set every pixel back to the background color."""
        self._cells = [[self._background] * self._w for _ in range(self._h)]
        self._record("clear()")

    def rows(self):
        """Return the colors as a list of rows (a new list of lists)."""
        return [row[:] for row in self._cells]

    def __repr__(self):
        return f"<Grid {self._w} x {self._h}>"

    def __str__(self):
        lines = []
        for row in self._cells:
            lines.append(" ".join("." if c == self._background else c[0].upper() for c in row))
        return "\n".join(lines)

    def _subtitle(self):
        return f"{self.writes} pixel writes" if self.writes != 1 else "1 pixel write"

    def _make_view(self):
        view = {f"c{x}_{y}": {"fill": self._cells[y][x]}
                for y in range(self._h) for x in range(self._w)}
        view["sub"] = {"text": self._subtitle()}
        return view

    def _svg(self, view, uid):
        size = max(10, min(34, 440 // max(self._w, self._h)))
        gap = 2 if size >= 14 else 1
        pad_left, pad_top = 34, 20
        width = pad_left + self._w * size + 6
        height = pad_top + self._h * size + 6
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                 f'viewBox="0 0 {width} {height}">',
                 f'<rect x="{pad_left - 3}" y="{pad_top - 3}" width="{self._w * size + 4}" '
                 f'height="{self._h * size + 4}" rx="5" fill="#3b3f46"/>']
        font = 'font-family="ui-monospace,Menlo,Consolas,monospace" font-size="10" fill="#64748b"'
        step = 1 if size >= 18 else (2 if size >= 12 else 4)
        for x in range(0, self._w, step):
            parts.append(f'<text x="{pad_left + x * size + size / 2}" y="{pad_top - 7}" '
                         f'text-anchor="middle" {font}>{x}</text>')
        for y in range(0, self._h, step):
            parts.append(f'<text x="{pad_left - 7}" y="{pad_top + y * size + size / 2 + 3.5}" '
                         f'text-anchor="end" {font}>{y}</text>')
        parts.append(f'<text x="2" y="{pad_top - 7}" {font}>x&#8594;</text>')
        parts.append(f'<text x="2" y="{pad_top + size / 2 + 3.5}" {font}>y&#8595;</text>')
        r = 3 if size >= 14 else 1
        for y in range(self._h):
            for x in range(self._w):
                key = f"c{x}_{y}"
                parts.append(f'<rect id="{uid}-{key}" x="{pad_left + x * size + gap / 2}" '
                             f'y="{pad_top + y * size + gap / 2}" width="{size - gap}" '
                             f'height="{size - gap}" rx="{r}"{_attrs(view[key])}/>')
        parts.append("</svg>")
        return "".join(parts)


# ---------------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------------
# Each picture is drawn by a function of (x, y, width, height) that returns the
# (r, g, b) color of that pixel, so it fits any size. Shapes are placed at
# fractions of the width and height; circles use the smaller side, so they stay
# round on a grid that isn't square.

def _mix(a, b, t):
    """Return the color t of the way from color a to color b (t from 0 to 1)."""
    t = min(1.0, max(0.0, t))
    return tuple(round(p + (q - p) * t) for p, q in zip(a, b))


def _near(x, y, w, h, cx, cy, radius):
    """Is the middle of pixel (x, y) within radius of (cx, cy)? All but x, y are fractions."""
    side = min(w, h)
    dx = (x + 0.5 - cx * w) / side
    dy = (y + 0.5 - cy * h) / side
    return dx * dx + dy * dy <= radius * radius


def _arrow(x, y, w, h):
    u, v = (x + 0.5) / w, (y + 0.5) / h
    shaft = 0.12 <= u <= 0.55 and abs(v - 0.5) <= 0.13
    head = 0.5 <= u <= 0.88 and abs(v - 0.5) <= 0.88 - u
    return (255, 255, 255) if shaft or head else (0, 128, 128)


def _mountains(x, y, w, h):
    u, v = (x + 0.5) / w, (y + 0.5) / h
    if v >= 0.8:
        return (60, 150, 60)
    for peak_u, peak_v, half in ((0.35, 0.2, 0.4), (0.74, 0.42, 0.3)):
        top = peak_v + (0.8 - peak_v) * abs(u - peak_u) / half
        if v >= top:
            return (250, 250, 250) if v < peak_v + 0.13 else (110, 110, 130)
    if _near(x, y, w, h, 0.86, 0.16, 0.1):
        return (255, 215, 0)
    return _mix((120, 180, 250), (200, 230, 255), v / 0.8)


def _rainbow(x, y, w, h):
    stripes = [(230, 30, 30), (255, 140, 0), (255, 220, 0), (40, 170, 60),
               (30, 100, 230), (75, 0, 130), (150, 60, 200)]
    return stripes[min(6, y * 7 // h)]


def _smiley(x, y, w, h):
    v = (y + 0.5) / h
    for eye in (0.35, 0.65):
        if _near(x, y, w, h, eye, 0.37, 0.08):
            return (40, 40, 40)
    if _near(x, y, w, h, 0.5, 0.45, 0.28) and not _near(x, y, w, h, 0.5, 0.45, 0.17):
        if v > 0.56:
            return (40, 40, 40)
    if _near(x, y, w, h, 0.5, 0.5, 0.44):
        return (255, 215, 0)
    return (135, 206, 235)


def _sunset(x, y, w, h):
    v = (y + 0.5) / h
    if v < 0.62:
        if _near(x, y, w, h, 0.68, 0.62, 0.2):
            return (255, 220, 70)
        return _mix((30, 30, 100), (250, 140, 50), v / 0.62)
    sea = _mix((30, 60, 120), (10, 20, 60), (v - 0.62) / 0.38)
    if _near(x, y, w, h, 0.68, 0.62, 0.2 * (1 - (v - 0.62) / 0.38)):
        return _mix(sea, (255, 200, 80), 0.6)
    return sea


_PICTURES = {"arrow": _arrow, "mountains": _mountains, "rainbow": _rainbow,
             "smiley": _smiley, "sunset": _sunset}
PICTURES = tuple(sorted(_PICTURES))


def load_picture(name, width, height):
    """Return a built-in picture as a list of rows of (r, g, b) colors.

    picture[y][x] is the color in column x, row y: height rows of width colors
    each, ready to draw on a Grid of the same size.

        picture = load_picture("sunset", 24, 16)
        picture[0][0]                     # (41, 36, 97), the top-left corner
        grid.set_pixel(x, y, picture[y][x])

    The pictures are 'arrow', 'mountains', 'rainbow', 'smiley' and 'sunset'
    (pp1.PICTURES), drawn to fit any size from 1 to 64. Each call returns a
    new list, so changing it changes nothing else.
    """
    if not isinstance(name, str):
        raise TypeError(f"name must be a string like 'sunset', not {type(name).__name__} {name!r}.")
    if name.strip().lower() not in _PICTURES:
        message = f"{name!r} isn't a picture I have."
        close = difflib.get_close_matches(name.strip().lower(), PICTURES, n=1)
        if close:
            message += f" Did you mean {close[0]!r}?"
        raise ValueError(message + " The pictures are " + ", ".join(map(repr, PICTURES)) + ".")
    for value, what in ((width, "width"), (height, "height")):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 64:
            raise ValueError(f"{what} must be a whole number from 1 to 64, not {value!r}.")
    draw = _PICTURES[name.strip().lower()]
    return [[draw(x, y, width, height) for x in range(width)] for y in range(height)]


# ---------------------------------------------------------------------------
# Robot
# ---------------------------------------------------------------------------

class RobotCrash(Exception):
    """The robot tried to move into a wall or off the edge of its room."""


_DIRECTIONS = ["north", "east", "south", "west"]
_STEP = {"north": (0, -1), "east": (1, 0), "south": (0, 1), "west": (-1, 0)}
_ANGLE = {"east": 0, "south": 90, "west": 180, "north": -90}
_ARROWS = {">": "east", "<": "west", "^": "north", "v": "south"}
_ARROW_OF = {v: k for k, v in _ARROWS.items()}
_MAP_COLORS = {"r": "red", "g": "green", "b": "blue", "y": "gold", "o": "orange", "p": "purple"}
_FLOOR = "#f8fafc"
_LEFT = 34
_WALL = "#475569"


class Robot(_Device):
    """A robot in a rectangular room. It can move, turn, look ahead, and paint.

        robot = Robot(6, 4)               # an empty 6 x 4 room; the robot is at
                                          # (0, 0), the top-left, facing east
        robot = Robot(7, 5, start=(3, 2)) # starts at column 3, row 2 instead
        robot.move()
        robot.paint("red")
        robot.turn_right()                # now facing south

    Or draw the room as a map, one character per square:

        .  floor          #  wall
        > < ^ v  the robot, facing east, west, north, or south
        r g b y o p  a square already painted red, green, blue, gold, orange, purple

        robot = Robot(world='''
            > . . # .
            . # . . .
            . . . r .
        ''')
    """
    _kind = "Robot"

    def __init__(self, width=None, height=None, *, start=None, world=None, delay=0.12, show=True,
                 title=None):
        if world is not None:
            if width is not None or height is not None:
                raise ValueError("Give either width and height, or world, not both.")
            if start is not None:
                raise ValueError("A map shows where the robot starts; give start only with "
                                 "width and height.")
            self._load_map(world)
        else:
            width = 6 if width is None else width
            height = 4 if height is None else height
            for value, name in ((width, "width"), (height, "height")):
                if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 30:
                    raise ValueError(f"{name} must be a whole number from 1 to 30, not {value!r}.")
            self._w, self._h = width, height
            self._walls = [[False] * width for _ in range(height)]
            self._paint = [[None] * width for _ in range(height)]
            self._x, self._y = self._start_square(start)
            self._facing = "east"
        self._spin = _ANGLE[self._facing]
        self._crashed = False
        self.moves = 0
        super().__init__(delay, show, title or f"Robot in a {self._w} x {self._h} room")

    def _start_square(self, start):
        """Return the (x, y) to start on: (0, 0), or start if it's a square in the room."""
        if start is None:
            return 0, 0
        if (not isinstance(start, (tuple, list)) or len(start) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in start)):
            raise TypeError(f"start must be a pair of whole numbers (x, y), such as (3, 2), "
                            f"not {start!r}.")
        x, y = start
        if not (0 <= x < self._w and 0 <= y < self._h):
            raise IndexError(f"start = ({x}, {y}) is off the room: x goes from 0 to {self._w - 1} "
                             f"and y from 0 to {self._h - 1}.")
        return x, y

    def _load_map(self, text):
        rows = [line.replace(" ", "") for line in str(text).splitlines()]
        rows = [r for r in rows if r]
        if not rows:
            raise ValueError("The world map is empty.")
        width = len(rows[0])
        for i, r in enumerate(rows):
            if len(r) != width:
                raise ValueError(f"Every row of the map needs the same length: row 0 has {width} "
                                 f"squares but row {i} has {len(r)}.")
        self._w, self._h = width, len(rows)
        self._walls = [[ch == "#" for ch in r] for r in rows]
        self._paint = [[_MAP_COLORS.get(ch) for ch in r] for r in rows]
        robots = [(x, y, ch) for y, r in enumerate(rows) for x, ch in enumerate(r) if ch in _ARROWS]
        if len(robots) != 1:
            raise ValueError(f"The map needs exactly one robot (> < ^ or v); it has {len(robots)}.")
        self._x, self._y, ch = robots[0]
        self._facing = _ARROWS[ch]
        allowed = set(".#") | set(_ARROWS) | set(_MAP_COLORS)
        bad = sorted({ch for r in rows for ch in r} - allowed)
        if bad:
            raise ValueError(f"The map has characters I don't know: {', '.join(bad)}. "
                             "Use . # > < ^ v and r g b y o p.")

    # --- looking ---
    @property
    def x(self):
        """The robot's column (0 at the left)."""
        return self._x

    @property
    def y(self):
        """The robot's row (0 at the top)."""
        return self._y

    @property
    def facing(self):
        """'north', 'east', 'south', or 'west'."""
        return self._facing

    @property
    def width(self):
        return self._w

    @property
    def height(self):
        return self._h

    def _ahead(self):
        dx, dy = _STEP[self._facing]
        return self._x + dx, self._y + dy

    def _open(self, x, y):
        return 0 <= x < self._w and 0 <= y < self._h and not self._walls[y][x]

    def front_is_clear(self):
        """True if the robot can move forward (no wall or edge ahead)."""
        return self._open(*self._ahead())

    def color_here(self):
        """The color painted on the robot's square, or None if it isn't painted."""
        return self._paint[self._y][self._x]

    def color_at(self, x, y):
        """The color painted at column x, row y, or None."""
        _whole(x, "x", self._w)
        _whole(y, "y", self._h)
        return self._paint[y][x]

    def is_wall(self, x, y):
        """True if column x, row y is a wall."""
        _whole(x, "x", self._w)
        _whole(y, "y", self._h)
        return self._walls[y][x]

    # --- acting ---
    def move(self):
        """Move one square forward. Moving into a wall or edge crashes the robot."""
        nx, ny = self._ahead()
        if not self._open(nx, ny):
            self._crashed = True
            what = "the edge of the room" if not (0 <= nx < self._w and 0 <= ny < self._h) else "a wall"
            self._record("move()  CRASH")
            raise RobotCrash(f"The robot at ({self._x}, {self._y}) facing {self._facing} drove into {what}. "
                             "Check front_is_clear() before you move().")
        self._x, self._y = nx, ny
        self._crashed = False
        self.moves += 1
        self._record("move()")

    def turn_left(self):
        """Turn 90 degrees to the left, staying on the same square."""
        self._facing = _DIRECTIONS[(_DIRECTIONS.index(self._facing) - 1) % 4]
        self._spin -= 90
        self._crashed = False
        self._record("turn_left()")

    def turn_right(self):
        """Turn 90 degrees to the right, staying on the same square."""
        self._facing = _DIRECTIONS[(_DIRECTIONS.index(self._facing) + 1) % 4]
        self._spin += 90
        self._crashed = False
        self._record("turn_right()")

    def paint(self, color):
        """Paint the robot's square."""
        c = _color(color)
        self._paint[self._y][self._x] = c
        self._record(f"paint({c!r})")

    def erase(self):
        """Remove the paint from the robot's square."""
        self._paint[self._y][self._x] = None
        self._record("erase()")

    def painted(self):
        """Return the paint as a list of rows; unpainted squares are None."""
        return [row[:] for row in self._paint]

    def __repr__(self):
        return f"<Robot at ({self._x}, {self._y}) facing {self._facing}>"

    def __str__(self):
        lines = []
        for y in range(self._h):
            row = []
            for x in range(self._w):
                if (x, y) == (self._x, self._y):
                    row.append(_ARROW_OF[self._facing])
                elif self._walls[y][x]:
                    row.append("#")
                elif self._paint[y][x]:
                    row.append(self._paint[y][x][0].upper())
                else:
                    row.append(".")
            lines.append(" ".join(row))
        return "\n".join(lines)

    # --- picture ---
    def _subtitle(self):
        return f"{self.moves} moves" if self.moves != 1 else "1 move"

    def _size(self):
        return max(18, min(48, 480 // max(self._w, self._h)))

    def _make_view(self):
        size = self._size()
        view = {}
        for y in range(self._h):
            for x in range(self._w):
                if not self._walls[y][x]:
                    view[f"c{x}_{y}"] = {"fill": self._paint[y][x] or _FLOOR}
        cx = _LEFT + self._x * size + size / 2
        cy = 20 + self._y * size + size / 2
        view["bot"] = {"style": f"transform: translate({cx:g}px, {cy:g}px) rotate({self._spin}deg)"}
        view["crash"] = {"opacity": 1 if self._crashed else 0}
        view["sub"] = {"text": self._subtitle()}
        return view

    def _svg(self, view, uid):
        size = self._size()
        left, top = _LEFT, 20
        width = left + self._w * size + 6
        height = top + self._h * size + 6
        font = 'font-family="ui-monospace,Menlo,Consolas,monospace" font-size="10" fill="#64748b"'
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                 f'viewBox="0 0 {width} {height}">',
                 f'<rect x="{left}" y="{top}" width="{self._w * size}" height="{self._h * size}" '
                 f'fill="{_FLOOR}" stroke="#94a3b8"/>']
        for x in range(self._w):
            parts.append(f'<text x="{left + x * size + size / 2}" y="{top - 6}" text-anchor="middle" {font}>{x}</text>')
        for y in range(self._h):
            parts.append(f'<text x="{left - 6}" y="{top + y * size + size / 2 + 3.5}" text-anchor="end" {font}>{y}</text>')
        parts.append(f'<text x="2" y="{top - 6}" {font}>x&#8594;</text>')
        parts.append(f'<text x="2" y="{top + size / 2 + 3.5}" {font}>y&#8595;</text>')
        for y in range(self._h):
            for x in range(self._w):
                px, py = left + x * size, top + y * size
                if self._walls[y][x]:
                    parts.append(f'<rect x="{px}" y="{py}" width="{size}" height="{size}" fill="{_WALL}" '
                                 f'stroke="#334155"/>')
                else:
                    key = f"c{x}_{y}"
                    parts.append(f'<rect id="{uid}-{key}" x="{px}" y="{py}" width="{size}" height="{size}" '
                                 f'stroke="#cbd5e1"{_attrs(view[key])}/>')
        s = size
        parts.append(
            f'<g id="{uid}-bot" class="pp1-robot"{_attrs(view["bot"])}>'
            f'<circle r="{s * 0.34:g}" fill="#2563eb" stroke="#1e3a8a" stroke-width="2"/>'
            f'<polygon points="{s * 0.30:g},0 {s * 0.04:g},{-s * 0.17:g} {s * 0.04:g},{s * 0.17:g}" fill="#ffffff"/>'
            f'<g id="{uid}-crash"{_attrs(view["crash"])} stroke="#dc2626" stroke-width="{max(2, s // 12)}" '
            f'stroke-linecap="round">'
            f'<line x1="{-s * 0.4:g}" y1="{-s * 0.4:g}" x2="{s * 0.4:g}" y2="{s * 0.4:g}"/>'
            f'<line x1="{-s * 0.4:g}" y1="{s * 0.4:g}" x2="{s * 0.4:g}" y2="{-s * 0.4:g}"/></g>'
            '</g>')
        parts.append("</svg>")
        return "".join(parts)
