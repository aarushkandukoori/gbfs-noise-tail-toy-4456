"""Tiny standard-library plotting for the demo figure.

A grayscale canvas, a 5x7 bitmap font (text is drawn in capitals), lines
with dash patterns, markers, simple linear/log axes and a PNG writer built
on zlib + struct. No third-party packages are needed.
"""
import math
import struct
import zlib

_GLYPHS = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 10001 11001 10101 10011 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 10101 01010",
    "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    " ": "00000 00000 00000 00000 00000 00000 00000",
    ".": "00000 00000 00000 00000 00000 01100 01100",
    "-": "00000 00000 00000 11111 00000 00000 00000",
    "=": "00000 00000 11111 00000 11111 00000 00000",
    "(": "00010 00100 01000 01000 01000 00100 00010",
    ")": "01000 00100 00010 00010 00010 00100 01000",
    ",": "00000 00000 00000 00000 01100 00100 01000",
    ":": "00000 01100 01100 00000 01100 01100 00000",
}
FONT = {ch: rows.split() for ch, rows in _GLYPHS.items()}
_BLANK = FONT[" "]

DASHED = (9, 5)
DOTTED = (2, 4)
DASHDOT = (9, 4, 2, 4)


def _pattern_on(pattern, pos):
    """True if a dash pattern (on, off, on, off, ...) draws at length pos."""
    if not pattern:
        return True
    pos = pos % sum(pattern)
    for i, seg in enumerate(pattern):
        if pos < seg:
            return i % 2 == 0
        pos -= seg
    return True


def text_width(s, scale):
    return len(s) * 6 * scale - scale


class Canvas:
    """8-bit grayscale image, 255 = white, 0 = black."""

    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.px = bytearray([255]) * (width * height)

    def set(self, x, y, value=0):
        x = int(round(x))
        y = int(round(y))
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = value

    def dot(self, x, y, value=0, width=1):
        x = int(round(x))
        y = int(round(y))
        half = width // 2
        for dx in range(width):
            for dy in range(width):
                self.set(x + dx - half, y + dy - half, value)

    def line(self, x0, y0, x1, y1, value=0, width=1, dash=None, phase=0.0):
        """Draw a line. Returns the dash phase at the end of the segment."""
        dx = x1 - x0
        dy = y1 - y0
        steps = max(1, int(math.ceil(max(abs(dx), abs(dy)))))
        seg_len = math.hypot(dx, dy)
        for i in range(steps + 1):
            t = i / steps
            if _pattern_on(dash, phase + t * seg_len):
                self.dot(x0 + t * dx, y0 + t * dy, value, width)
        return phase + seg_len

    def marker(self, x, y, kind, value=0, r=4):
        cx = int(round(x))
        cy = int(round(y))
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if kind == "o":
                    if dx * dx + dy * dy <= r * r + 1:
                        self.set(cx + dx, cy + dy, value)
                elif kind == "s":
                    edge = abs(dx) >= r - 1 or abs(dy) >= r - 1
                    self.set(cx + dx, cy + dy, value if edge else 255)

    def text(self, x, y, s, scale=2, value=0, anchor="left", vertical=False):
        """Draw text. Horizontal: y is the top. Vertical (bottom to top): x is
        the left edge and the anchor applies along the y direction."""
        s = s.upper()
        x = int(round(x))
        y = int(round(y))
        length = text_width(s, scale)
        if anchor == "center":
            off = length // 2
        elif anchor == "right":
            off = length
        else:
            off = 0
        for k, ch in enumerate(s):
            rows = FONT.get(ch, _BLANK)
            for gy, row in enumerate(rows):
                for gx, bit in enumerate(row):
                    if bit != "1":
                        continue
                    for sx in range(scale):
                        for sy in range(scale):
                            if vertical:
                                px = x + gy * scale + sy
                                py = y + off - (k * 6 + gx) * scale - sx
                            else:
                                px = x - off + (k * 6 + gx) * scale + sx
                                py = y + gy * scale + sy
                            self.set(px, py, value)

    def save_png(self, path):
        raw = bytearray()
        for r in range(self.h):
            raw.append(0)  # filter type 0 (none)
            raw += self.px[r * self.w:(r + 1) * self.w]

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        header = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", header)
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as fh:
            fh.write(png)


class Panel:
    """One set of axes. box = (left, top, right, bottom) in pixels."""

    def __init__(self, canvas, box, xlim, ylim, xlog=False, ylog=False):
        self.c = canvas
        self.x0, self.y0, self.x1, self.y1 = box
        self.xlim = xlim
        self.ylim = ylim
        self.xlog = xlog
        self.ylog = ylog

    @staticmethod
    def _frac(v, lim, log):
        if log:
            lo = math.log10(lim[0])
            return (math.log10(v) - lo) / (math.log10(lim[1]) - lo)
        return (v - lim[0]) / (lim[1] - lim[0])

    def px_x(self, x):
        return self.x0 + self._frac(x, self.xlim, self.xlog) * (self.x1 - self.x0)

    def px_y(self, y):
        return self.y1 - self._frac(y, self.ylim, self.ylog) * (self.y1 - self.y0)

    def frame(self):
        c = self.c
        c.line(self.x0, self.y0, self.x1, self.y0)
        c.line(self.x0, self.y1, self.x1, self.y1)
        c.line(self.x0, self.y0, self.x0, self.y1)
        c.line(self.x1, self.y0, self.x1, self.y1)

    def hline(self, y, value=0, dash=None):
        py = self.px_y(y)
        self.c.line(self.x0, py, self.x1, py, value, 1, dash)

    def vline(self, x, value=0, dash=None):
        px = self.px_x(x)
        self.c.line(px, self.y0, px, self.y1, value, 1, dash)

    def series(self, xs, ys, value=0, dash=None, marker=None):
        pts = [(self.px_x(x), self.px_y(y)) for x, y in zip(xs, ys)]
        phase = 0.0
        for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
            phase = self.c.line(xa, ya, xb, yb, value, 2, dash, phase)
        if marker:
            for x, y in pts:
                self.c.marker(x, y, marker, value)

    def xticks(self, values, labels):
        for val, lab in zip(values, labels):
            px = self.px_x(val)
            self.c.line(px, self.y1, px, self.y1 - 6)
            self.c.text(px, self.y1 + 8, lab, 2, anchor="center")

    def yticks(self, values, labels):
        for val, lab in zip(values, labels):
            py = self.px_y(val)
            self.c.line(self.x0, py, self.x0 + 6, py)
            self.c.text(self.x0 - 8, py - 7, lab, 2, anchor="right")

    def labels(self, title, xlabel, ylabel):
        cx = (self.x0 + self.x1) / 2.0
        cy = (self.y0 + self.y1) / 2.0
        self.c.text(cx, self.y0 - 24, title, 2, anchor="center")
        self.c.text(cx, self.y1 + 34, xlabel, 2, anchor="center")
        self.c.text(self.x0 - 84, cy, ylabel, 2, anchor="center",
                    vertical=True)

    def legend(self, entries, top):
        """entries: list of (label, gray value, dash pattern, marker)."""
        y = top
        for label, value, dash, marker in entries:
            self.c.line(self.x0, y + 7, self.x0 + 40, y + 7, value, 2, dash)
            if marker:
                self.c.marker(self.x0 + 20, y + 7, marker, value)
            self.c.text(self.x0 + 50, y, label, 2)
            y += 22
