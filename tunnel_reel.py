"""Fly through a tunnel of photos and playing videos, with the speed following the music (1080x1920).

The timing was made for one specific song.wav (36 s, about 118 BPM).
Needs, in the same folder: photos/ (photos and videos)  song.wav
Optional: person.png, a cutout with transparent background, used as the silhouette.
Run: python tunnel_reel.py
"""
import io
import math
import random
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import imageio_ffmpeg
import numba as nb
import numpy as np
import soundfile as sf
from PIL import Image, ImageCms, ImageDraw, ImageFilter, ImageFont, ImageOps
from pillow_heif import register_heif_opener

# ---------- settings ----------
PHOTOS = Path("photos")
AUDIO = "song.wav"
OUTPUT = "tunnel.mp4"
SORT = "shuffle"        # "shuffle", "date" or "name"
SHUFFLE = 1             # change this number to get a different mix
TEXT = "2026"           # "" = no text
COUNTER = True          # day counter, runs from 1/365 to 365/365
PERSON = True           # silhouette in front
PERSON_FILE = "person.png"
PERSON_LIGHT = 0.8      # 0 = pure black silhouette, 1 = as in the photo
PERSON_SIZE = 1.0       # 1.1 = bigger, 0.9 = smaller
SPEED = 1.0             # 0.7 = calmer, 1.3 = faster
MOMENTS = 6             # how many times videos pop out, 0 to 8
TOGETHER = 4            # most videos per pop-out, 1 to 4 (no video is used twice)
MOMENT_SIZE = 1.0       # 1.15 = bigger, 0.8 = smaller
MOMENT_OPACITY = 0.6    # 1 = solid, 0.4 = very see-through
MOMENT_VIDEOS = []      # choose them, in order, e.g. ["IMG_1234.MOV", "IMG_1250.MOV"]
CLIP_SECONDS = 6        # how much of each video plays before it loops
COLUMNS = 14            # photos around the tunnel, fewer = bigger photos
FPS = 30
# ------------------------------

W, H = 1080, 1920
CX, CY = 540, 1290                      # the far end of the tunnel, behind the person
LENS = 900.0                            # smaller = wider view, more depth
CAMERA_LOW = 0.7                        # 0 = middle of the tube, 1 = on its floor
TW, TH = 336, 448                       # size of one photo in the tunnel wall
TYPES = {".png", ".jpg", ".jpeg", ".heic", ".heif"}
VIDEOS = {".mov", ".mp4", ".m4v"}
CLIP_FPS = 15
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
register_heif_opener()

# ---------- the music ----------
AUDIO_LENGTH = 36.0
FIRST_BEAT, BEAT = 0.44, 0.5083
SILENCE, VOICE, DROP = 1.50, 1.94, 4.48             # short silence, voice alone, beat drops
SYLLABLES = [1.94, 2.28, 2.47, 3.30, 3.51, 3.81]    # photos light up on these
KICKS = [4.48, 6.02, 7.57, 9.10, 10.62, 12.14, 13.66, 15.19, 16.72, 18.23, 19.76, 21.28,
         22.81, 24.33, 25.86, 27.38, 28.90, 29.92, 31.62, 32.97, 33.48, 35.01]
SMALL_HITS = [7.04, 8.57, 9.59, 11.60, 13.15, 14.67, 17.91, 18.73, 19.25, 20.77, 21.78,
              23.81, 24.69, 26.87, 29.40, 30.66, 32.46, 34.09, 34.63]
LINES = [8.00, 11.08, 14.15, 16.72, 20.22, 23.29, 26.35, 29.21, 35.51]   # singing comes back
# when the videos pop out: on new sung lines and strong kicks, most important first
MOMENT_TIMES = [8.00, 12.14, 16.72, 20.22, 24.33, 29.21, 32.97, 6.02]
MOMENT_LENGTH = 2.6
STAGGER = BEAT / 4                                  # they pop one after the other
# places on screen: centre x, centre y, largest width, largest height
PLACES = [(280, 440, 470, 650), (800, 440, 470, 650),
          (190, 1480, 350, 560), (890, 1480, 350, 560)]
TOP = (CX, 440, 620, 650)                           # one video alone at the top
LAYOUTS = {1: [TOP], 2: PLACES[:2], 3: [TOP] + PLACES[2:], 4: PLACES}
FLY_IN, FLY_OUT = 0.30, 0.26
HITS = sorted([(t, 1.0) for t in KICKS] + [(t, 0.45) for t in SMALL_HITS])


def voice_level(path):
    """Loudness of the singing for every video frame, 0 to 1."""
    y, sr = sf.read(path, always_2d=True)
    y = y.mean(axis=1)
    size = 4096
    y = np.pad(y, size // 2)
    freq = np.fft.rfftfreq(size, 1 / sr)
    band = (freq > 200) & (freq < 4000)
    window = np.hanning(size)
    out = []
    for f in range(int((len(y) - size) / sr * FPS) + 1):
        a = int(f * sr / FPS)
        out.append(np.sqrt((np.abs(np.fft.rfft(y[a:a + size] * window))[band] ** 2).sum()))
    out = np.convolve(np.pad(out, 2, mode="edge"), np.ones(5) / 5, "valid")
    return np.clip(out / np.percentile(out, 95), 0, 1)


def ringing(t, times, length):
    """1 right at the last of these times, then fading away."""
    past = [x for x in times if x <= t + 1e-6]
    return math.exp(-(t - past[-1]) / length) if past else 0.0


def hit_at(t):
    """How strongly the last kick is still ringing at time t (0 to 1)."""
    level = 0.0
    for start, size in HITS:
        if start <= t + 1e-6:
            level = size * math.exp(-(t - start) / 0.14)
    return level


def speed_at(t, voice):
    """Tunnel speed in photo rows per second."""
    if t < SILENCE:
        return 0.3 + 0.9 * voice
    if t < VOICE:
        return 0.0
    if t < DROP:                                    # voice alone: slowly building
        return 0.1 + 0.9 * ((t - VOICE) / (DROP - VOICE)) ** 2
    drop = 3.5 * math.exp(-(t - DROP) / 0.4)
    ending = min(1.0, max(0.1, (AUDIO_LENGTH - t) / 0.8))
    return (0.2 + 0.9 * voice ** 1.5 + 1.8 * hit_at(t)
            + 1.6 * ringing(t, LINES, 0.3) + drop) * ending


def light_at(t, voice):
    if SILENCE <= t < VOICE:
        return 0.0
    if t < DROP:
        return 0.85
    return min(1.25, 0.78 + 0.16 * voice + 0.2 * hit_at(t)
               + 0.3 * max(0.0, 1 - abs(t - DROP) / 0.25))


# ---------- fast pixel work ----------
@nb.njit(parallel=True, cache=False)
def half(a):
    """Shrink an image to half size."""
    h, w = a.shape[0] // 2, a.shape[1] // 2
    out = np.empty((h, w, 3), np.uint8)
    for y in nb.prange(h):
        for x in range(w):
            for c in range(3):
                out[y, x, c] = (int(a[2 * y, 2 * x, c]) + a[2 * y, 2 * x + 1, c]
                                + a[2 * y + 1, 2 * x, c] + a[2 * y + 1, 2 * x + 1, c] + 2) // 4
    return out


@nb.njit(parallel=True, cache=False, fastmath=True)
def draw_tunnel(out, u, v, level, stretch, fade, w0, w1, w2, w3, w4, rows, columns,
                depth, turn, move, light, order, notes_on):
    for y in nb.prange(out.shape[0]):
        for x in range(out.shape[1]):
            gain = fade[y, x] * light
            if gain < 0.004:
                out[y, x] = 0
                continue
            a, b = u[y, x] + turn, v[y, x] + depth
            if order[int(np.floor(b)) % rows, int(np.floor(a)) % columns] >= notes_on:
                gain /= 12
            k = level[y, x]
            img = w0 if k == 0 else w1 if k == 1 else w2 if k == 2 else w3 if k == 3 else w4
            h, w = img.shape[0], img.shape[1]
            per_row = h / rows
            # walls seen at a flat angle, and fast movement, are averaged along the tunnel
            span = max(stretch[y, x], move)
            taps = min(9, max(1, int(span * per_row + 0.5)))
            fx = a * (w / columns) - 0.5
            x0 = int(np.floor(fx))
            ax = fx - x0
            x1, x0 = (x0 + 1) % w, x0 % w
            r = g = bl = 0.0
            for n in range(taps):
                fy = (b + span * ((n + 0.5) / taps - 0.5)) * per_row - 0.5
                y0 = int(np.floor(fy))
                ay = fy - y0
                y1, y0 = (y0 + 1) % h, y0 % h
                p, q = (1 - ax) * (1 - ay), ax * (1 - ay)
                s, t = (1 - ax) * ay, ax * ay
                r += img[y0, x0, 0] * p + img[y0, x1, 0] * q + img[y1, x0, 0] * s + img[y1, x1, 0] * t
                g += img[y0, x0, 1] * p + img[y0, x1, 1] * q + img[y1, x0, 1] * s + img[y1, x1, 1] * t
                bl += img[y0, x0, 2] * p + img[y0, x1, 2] * q + img[y1, x0, 2] * s + img[y1, x1, 2] * t
            gain /= taps
            out[y, x, 0] = int(min(255.0, r * gain + 0.5))
            out[y, x, 1] = int(min(255.0, g * gain + 0.5))
            out[y, x, 2] = int(min(255.0, bl * gain + 0.5))


@nb.njit(parallel=True, cache=False)
def add_card(frame, img, cx, cy, scale, angle, alpha):
    """Draw a video as a tilted card with a white border and a soft shadow."""
    h, w = img.shape[0], img.shape[1]
    border, corner, soft = 14.0, 26.0, 46.0
    hw, hh = w / 2 + border, h / 2 + border
    ca, sa = np.cos(angle) / scale, np.sin(angle) / scale
    reach = (np.hypot(hw, hh) + soft + 24) * scale
    y0, y1 = max(0, int(cy - reach)), min(frame.shape[0], int(cy + reach) + 1)
    x0, x1 = max(0, int(cx - reach)), min(frame.shape[1], int(cx + reach) + 1)
    for y in nb.prange(y0, y1):
        for x in range(x0, x1):
            u = (x - cx) * ca + (y - cy) * sa
            v = -(x - cx) * sa + (y - cy) * ca
            # distance to the rounded edge, negative inside
            qx, qy = abs(u) - hw + corner, abs(v) - hh + corner
            d = np.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - corner
            sy = abs(v - 18) - hh + corner
            sd = np.hypot(max(qx, 0.0), max(sy, 0.0)) + min(max(qx, sy), 0.0) - corner
            shade = 0.6 * min(1.0, max(0.0, (soft - sd) / (2 * soft))) ** 2 * alpha * 2
            cover = min(1.0, max(0.0, 0.5 - d * scale)) * alpha
            if cover <= 0 and shade <= 0:
                continue
            dark = 1 - min(0.6, shade)
            inside = min(1.0, max(0.0, 0.5 - (max(abs(u) - w / 2, abs(v) - h / 2)) * scale))
            fx = min(max(u + w / 2 - 0.5, 0.0), w - 1.001)
            fy = min(max(v + h / 2 - 0.5, 0.0), h - 1.001)
            ix, iy = int(fx), int(fy)
            ax, ay = fx - ix, fy - iy
            for c in range(3):
                p = ((img[iy, ix, c] * (1 - ax) + img[iy, ix + 1, c] * ax) * (1 - ay)
                     + (img[iy + 1, ix, c] * (1 - ax) + img[iy + 1, ix + 1, c] * ax) * ay)
                p = p * inside + 248 * (1 - inside)
                frame[y, x, c] = int(frame[y, x, c] * dark * (1 - cover) + p * cover + 0.5)


@nb.njit(parallel=True, cache=False)
def add_person(frame, layer, colour, light, scale):
    """Darken the frame with the silhouette, enlarged from the bottom centre."""
    h, w = layer.shape
    for y in nb.prange(h):
        fy = min(max(h - (h - y) / scale, 0.0), h - 1.0)
        y0 = int(fy)
        y1, ay = min(y0 + 1, h - 1), fy - y0
        for x in range(w):
            fx = min(max(w / 2 + (x - w / 2) / scale, 0.0), w - 1.0)
            x0 = int(fx)
            x1, ax = min(x0 + 1, w - 1), fx - x0
            m = ((layer[y0, x0] * (1 - ax) + layer[y0, x1] * ax) * (1 - ay)
                 + (layer[y1, x0] * (1 - ax) + layer[y1, x1] * ax) * ay) / 255
            for c in range(3):
                p = ((colour[y0, x0, c] * (1 - ax) + colour[y0, x1, c] * ax) * (1 - ay)
                     + (colour[y1, x0, c] * (1 - ax) + colour[y1, x1, c] * ax) * ay)
                frame[y, x, c] = int(min(255.0, frame[y, x, c] * m + p * light + 0.5))


# ---------- photos ----------
def date_taken(path):
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)
        return datetime.strptime(str(raw).strip("\x00 "), "%Y:%m:%d %H:%M:%S")
    except Exception:
        return datetime.fromtimestamp(path.stat().st_mtime)


def load_tile(path):
    with Image.open(path) as opened:
        icc = opened.info.get("icc_profile")
        opened.thumbnail((1400, 1400), Image.LANCZOS)       # shrink first, saves memory
        im = ImageOps.exif_transpose(opened)
    if im.mode != "RGB":
        rgba = im.convert("RGBA")
        im = Image.new("RGB", rgba.size, "black")
        im.paste(rgba, mask=rgba.getchannel("A"))
    elif icc:                                       # iPhone colours to normal video colours
        try:
            src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            im = ImageCms.profileToProfile(im, src, ImageCms.createProfile("sRGB"))
        except ImageCms.PyCMSError:
            pass
    im = ImageOps.fit(im, (TW, TH), Image.LANCZOS, centering=(0.5, 0.4))
    ImageDraw.Draw(im).rectangle([0, 0, TW - 1, TH - 1], outline=(12, 12, 12), width=3)
    return np.asarray(im)


def video_info(path):
    return subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)],
                          capture_output=True, text=True, errors="replace").stderr


def video_date(path):
    text = video_info(path)
    # Apple's own field is in local time, the general one is in UTC
    for key in ("com.apple.quicktime.creationdate", "creation_time"):
        m = re.search(key + r"\s*:\s*(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)", text)
        if m:
            return datetime.strptime(m[1], "%Y-%m-%dT%H:%M:%S")
    return datetime.fromtimestamp(path.stat().st_mtime)


HDR_CURVE = np.array([min(1.0, 1.22 * v / 255) ** 2.4 for v in range(256)], np.float32)
WIDE_TO_NORMAL = np.float32([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083],
                             [-0.0182, -0.1006, 1.1187]])


def hdr_to_normal(img):
    """iPhone HDR video looks grey if used directly; bring it to normal colours."""
    linear = HDR_CURVE[img] @ WIDE_TO_NORMAL.T
    return (np.clip(linear, 0, 1) ** (1 / 2.4) * 255 + 0.5).astype(np.uint8)


class Clip:
    """A short looping video, kept as small JPEGs so it fits in memory."""

    def __init__(self, path):
        text = video_info(path)
        m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
        length = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0
        start = max(0.0, (length - CLIP_SECONDS) / 2)       # use the middle part
        hdr = "arib-std-b67" in text or "smpte2084" in text
        crop = (f"fps={CLIP_FPS},scale={TW}:{TH}:force_original_aspect_ratio=increase"
                f"{':in_color_matrix=bt2020' if hdr else ''},"
                f"crop={TW}:{TH}:(iw-ow)/2:(ih-oh)*0.4")
        ff = subprocess.Popen([FFMPEG, "-loglevel", "error", "-threads", "2",
                               "-ss", f"{start:.2f}", "-i", str(path), "-t", str(CLIP_SECONDS),
                               "-map", "0:v:0", "-an", "-vf", crop,
                               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.jpegs = []
        while True:                                         # one frame at a time
            raw = ff.stdout.read(TW * TH * 3)
            if len(raw) < TW * TH * 3:
                break
            img = np.frombuffer(raw, np.uint8).reshape(TH, TW, 3)
            img = hdr_to_normal(img) if hdr else img.copy()
            im = Image.fromarray(img)
            ImageDraw.Draw(im).rectangle([0, 0, TW - 1, TH - 1], outline=(12, 12, 12), width=3)
            data = io.BytesIO()
            im.save(data, "JPEG", quality=90)
            self.jpegs.append(data.getvalue())
        ff.stdout.close()
        ff.wait()
        if not self.jpegs:
            raise ValueError("could not read this video")

    def at(self, t):
        data = self.jpegs[int(t * CLIP_FPS + 1e-6) % len(self.jpegs)]
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def video_length(path):
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", video_info(path))
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0


class Moment:
    """A video that flies out of the tunnel, plays big, and rushes past the camera."""

    def __init__(self, path, start, end, place):
        self.start, self.end, self.place = start, end, place
        self.side = -1 if place[0] < CX else 1
        need = end - start + 0.1
        text = video_info(path)
        hdr = "arib-std-b67" in text or "smpte2084" in text
        skip = max(0.0, (video_length(path) - need) / 2)
        size = (f"fps={FPS},scale=660:660:force_original_aspect_ratio=decrease"
                f"{':in_color_matrix=bt2020' if hdr else ''}")
        ff = subprocess.Popen([FFMPEG, "-loglevel", "error", "-threads", "2",
                               "-ss", f"{skip:.2f}", "-i", str(path), "-t", f"{need:.2f}",
                               "-map", "0:v:0", "-an", "-vf", size, "-f", "image2pipe",
                               "-c:v", "ppm", "-pix_fmt", "rgb24", "-"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.jpegs = []
        while ff.stdout.readline().strip() == b"P6":
            w, h = map(int, ff.stdout.readline().split())
            ff.stdout.readline()
            raw = ff.stdout.read(w * h * 3)
            if len(raw) < w * h * 3:
                break
            img = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            data = io.BytesIO()
            Image.fromarray(hdr_to_normal(img) if hdr else img).save(data, "JPEG", quality=92)
            self.jpegs.append(data.getvalue())
        ff.stdout.close()
        ff.wait()

    def focus(self, t):
        """0 = tunnel only, 1 = all attention on the video."""
        return max(0.0, min(1.0, (t - self.start) / FLY_IN, (self.end - t) / FLY_OUT))

    def draw(self, frame, t):
        if not self.start <= t < self.end or not self.jpegs:
            return
        n = len(self.jpegs)
        i = int((t - self.start) * FPS + 1e-6) % (2 * n)            # forwards, then backwards
        img = np.array(Image.open(io.BytesIO(self.jpegs[min(i, 2 * n - 1 - i)])).convert("RGB"))
        x = min(1.0, (t - self.start) / FLY_IN)
        arrive = 1 + 2.4 * (x - 1) ** 3 + 1.4 * (x - 1) ** 2        # overshoots a little
        out = max(0.0, 1 - (self.end - t) / FLY_OUT)
        x0, y0, wide, high = self.place
        scale = min(wide / img.shape[1], high / img.shape[0]) * MOMENT_SIZE
        scale *= max(0.03, arrive) * (1 + 0.02 * (t - self.start) + 0.03 * hit_at(t))
        scale *= 1 + 1.3 * out ** 2
        near = max(0.0, min(1.0, arrive))
        cx = CX + (x0 - CX) * near * (1 + 1.1 * out ** 2)       # leaves outwards, past the camera
        cy = CY + (y0 - CY) * near * (1 + 0.9 * out ** 2)
        add_card(frame, img, cx, cy, scale, self.side * (0.045 + 0.25 * (1 - near)),
                 MOMENT_OPACITY * min(1.0, x * 3) * (1 - out ** 2))


def build_wall(tiles):
    """Lay the photos out as a flat wall; every repeat is shifted sideways."""
    n = len(tiles)
    block = math.ceil(n / COLUMNS)
    repeats = max(2, math.ceil(24 / block))
    clips = []                                      # where the videos sit on the wall
    wall = np.zeros((block * repeats * TH, COLUMNS * TW, 3), np.uint8)
    for c in range(repeats):
        for p in range(block * COLUMNS):
            row, col = c * block + p // COLUMNS, p % COLUMNS
            # spare places at the end of a block get photos from the middle
            tile = tiles[((p if p < n else p - n + n // 2) + 7 * c) % n]
            angle = (col * 360 / COLUMNS + 180) % 360 - 180
            if isinstance(tile, Clip):
                clips.append((row, col, tile, abs(angle) > 90))
                tile = tile.at(0)
            if abs(angle) > 90:                     # keep the lower photos upright too
                tile = tile[::-1, ::-1]
            wall[row * TH:(row + 1) * TH, col * TW:(col + 1) * TW] = tile
    return wall, clips


class Tunnel:
    def __init__(self, wall, clips=()):
        self.clips = clips
        self.rows = wall.shape[0] // TH
        # where does the line of sight through each pixel hit the inside of the tube?
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        dx, dy = xx - CX + 0.25, yy - CY + 0.25
        rr = dx * dx + dy * dy
        reach = (-dy * CAMERA_LOW + np.sqrt((dy * CAMERA_LOW) ** 2
                                            + rr * (1 - CAMERA_LOW ** 2))) / rr
        px, py = reach * dx, reach * dy + CAMERA_LOW
        far = np.minimum(reach * LENS, 13.5)                # distance, tube radius = 1
        angle = np.arctan2(px, -py)
        row_length = (TH / TW) * 2 * np.pi / COLUMNS
        self.u = (angle / (2 * np.pi) * COLUMNS + 0.5).astype(np.float32)
        self.v = (far / row_length).astype(np.float32)
        # how much of the wall one pixel covers, across and along the tunnel
        turn_x = np.abs((np.diff(angle, axis=1, append=angle[:, -1:]) + np.pi) % (2 * np.pi) - np.pi)
        turn_y = np.abs((np.diff(angle, axis=0, append=angle[-1:]) + np.pi) % (2 * np.pi) - np.pi)
        across = np.hypot(turn_x, turn_y) / (2 * np.pi) * COLUMNS * TW
        along = np.hypot(np.diff(self.v, axis=1, append=self.v[:, -1:]),
                         np.diff(self.v, axis=0, append=self.v[-1:]))
        level = np.round(np.log2(np.maximum(np.maximum(across, along * TH / 9), 1)))
        self.level = np.clip(level, 0, 4).astype(np.uint8)
        self.stretch = along.astype(np.float32)
        # which wall sizes are used at which distance (for the playing videos)
        seen = np.minimum((self.v * 4).astype(int), 95)
        self.used = [None] * 96
        for q in range(96):
            here = self.level[(seen == q) & (far < 11)]
            if len(here):
                self.used[q] = (int(here.min()), int(here.max()))
        self.walls = [wall]                         # smaller wall copies for the far end
        for _ in range(4):
            self.walls.append(half(self.walls[-1]))
        fade = 1.05 * np.exp(-(far / 6.5) ** 2) + 0.12 * np.exp(-far / 5)      # dark at the end
        fade *= np.clip(far / 0.55, 0.45, 1)                                  # and at our feet
        self.fade = np.where(far < 13, fade, 0).astype(np.float32)
        self.out = np.zeros((H, W, 3), np.uint8)
        rng = np.random.default_rng(3)
        self.order = rng.integers(0, len(SYLLABLES), (self.rows, COLUMNS))

    def play(self, depth, t):
        """Put the current video frames on the part of the wall that is in view."""
        now = {}
        for row, col, clip, flipped in self.clips:
            ahead = (row - depth + 1) % self.rows - 1       # rows from the camera
            bins = [self.used[q] for q in range(max(0, int(ahead * 4)),
                                                min(96, int(ahead * 4) + 5)) if self.used[q]]
            if not bins:
                continue
            if clip not in now:
                now[clip] = clip.at(t)
            img = now[clip][::-1, ::-1] if flipped else now[clip]
            lo, hi = min(b[0] for b in bins), max(b[1] for b in bins)
            img = np.ascontiguousarray(img)
            for k in range(hi + 1):
                if k:
                    img = half(img)
                if k >= lo:
                    w, h = TW >> k, TH >> k
                    self.walls[k][row * h:(row + 1) * h, col * w:(col + 1) * w] = img

    def frame(self, depth, turn, move, light, notes_on=None):
        draw_tunnel(self.out, self.u, self.v, self.level, self.stretch, self.fade, *self.walls, self.rows,
                    COLUMNS, depth % self.rows, turn, move, light, self.order,
                    99 if notes_on is None else notes_on)
        return self.out


# ---------- silhouette and text ----------
def smooth(points, steps=12):
    """Smooth curve through the points."""
    p = [points[0]] + points + [points[-1]]
    out = []
    for i in range(1, len(p) - 2):
        a, b, c, d = (np.array(q, float) for q in p[i - 1:i + 3])
        for s in np.linspace(0, 1, steps, endpoint=False):
            out.append(tuple(0.5 * (2 * b + (c - a) * s + (2 * a - 5 * b + 4 * c - d) * s ** 2
                                    + (3 * b - a - 3 * c + d) * s ** 3)))
    return out + [points[-1]]


def drawn_person():
    k = 2
    im = Image.new("L", (W * k, H * k), 0)
    d = ImageDraw.Draw(im)
    half = smooth([(30, 1090), (35, 1124), (62, 1143), (118, 1157), (175, 1166), (260, 1160),
                   (345, 1140), (420, 1116), (452, 1104), (456, 1124), (425, 1140),
                   (350, 1176), (265, 1212), (185, 1240), (146, 1268), (132, 1330),
                   (128, 1420), (134, 1500), (140, 1560)]) + \
        smooth([(134, 1566), (138, 1660), (130, 1780), (126, 1960)]) + \
        smooth([(48, 1960), (40, 1800), (24, 1680), (0, 1622)])
    for side in (1, -1):
        d.polygon([((CX + side * x) * k, y * k) for x, y in [(0, 1090)] + half], fill=255)
        for x0, y0, x1, y1, w in [(446, 1113, 480, 1099, 27), (478, 1097, 512, 1074, 10),
                                  (482, 1099, 521, 1086, 10), (482, 1103, 522, 1099, 10),
                                  (478, 1107, 514, 1111, 9), (462, 1100, 470, 1070, 11)]:
            a, b = ((CX + side * x0) * k, y0 * k), ((CX + side * x1) * k, y1 * k)
            d.line([a, b], fill=255, width=w * k)
            for q in (a, b):
                e = w * k / 2
                d.ellipse([q[0] - e, q[1] - e, q[0] + e, q[1] + e], fill=255)
        d.ellipse([(CX + side * 50 - 8) * k, 1030 * k, (CX + side * 50 + 8) * k, 1062 * k], fill=255)
    head = smooth([(0, 972), (30, 978), (49, 1003), (53, 1040), (46, 1072), (28, 1098), (0, 1106)])
    d.polygon([((CX + x) * k, y * k) for x, y in head] +
              [((CX - x) * k, y * k) for x, y in head[::-1]], fill=255)
    return im.resize((W, H), Image.LANCZOS)


def person_layer():
    """How much of the tunnel shows through (0 at the person), and the person's own colours."""
    colour = np.zeros((H, W, 3), np.uint8)
    glow = 0.6
    if Path(PERSON_FILE).exists():
        im = Image.open(PERSON_FILE).convert("RGBA")
        if im.getchannel("A").getextrema()[0] > 250:
            sys.exit(f"{PERSON_FILE} has no transparent background. Cut the person out first.")
        im = im.crop(im.getchannel("A").point(lambda v: 255 * (v > 40)).getbbox())
        size = 1130 / im.height * PERSON_SIZE       # a little too tall, so the feet are cut off
        size = min(size, 1060 / im.width)
        im = im.resize((round(im.width * size), round(im.height * size)), Image.LANCZOS)
        head = np.asarray(im.getchannel("A"))[:int(im.height * 0.12)].max(axis=0) > 128
        middle = int(np.flatnonzero(head).mean())   # head in the centre of the tunnel
        at = (CX - middle, max(985, H - im.height))
        shape = Image.new("L", (W, H), 0)
        shape.paste(im.getchannel("A"), at)
        picture = Image.new("RGB", (W, H))
        picture.paste(im.convert("RGB"), at)
        a = np.asarray(shape, np.float32)[..., None] / 255
        colour = (np.asarray(picture, np.float32) * a * PERSON_LIGHT).astype(np.uint8)
        glow = 0.45
    else:
        shape = drawn_person()
    s = np.asarray(shape, np.float32)
    halo = np.asarray(shape.filter(ImageFilter.GaussianBlur(14)), np.float32) * glow
    return 255 - np.maximum(s, halo).astype(np.uint8), colour


def find_font(size, names):
    folders = ["/System/Library/Fonts/Supplemental/", "/System/Library/Fonts/", "/Library/Fonts/",
               "C:/Windows/Fonts/", ""]
    for name in names:
        for folder in folders:
            try:
                return ImageFont.truetype(folder + name, size)
            except OSError:
                pass
    return ImageFont.load_default(size)


def text_sprite(text, font):
    """White text with a soft shadow: (colour, alpha)."""
    x0, y0, x1, y1 = font.getbbox(text)
    pad = 24
    a = Image.new("L", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), 0)
    ImageDraw.Draw(a).text((pad - x0, pad - y0), text, font=font, fill=255)
    face = np.asarray(a, np.float32) / 255
    shadow = np.asarray(a.filter(ImageFilter.GaussianBlur(9)), np.float32) / 255 * 0.7
    alpha = face + shadow * (1 - face)
    return np.dstack([face * 255, alpha])           # white multiplied by its own alpha


def paste(frame, sprite, cx, cy, scale=1.0):
    if scale != 1.0:
        size = (round(sprite.shape[1] * scale), round(sprite.shape[0] * scale))
        sprite = np.dstack([np.asarray(Image.fromarray(sprite[..., k].astype(np.float32))
                                       .resize(size, Image.BILINEAR)) for k in range(2)])
    h, w = sprite.shape[:2]
    x, y = round(cx - w / 2), round(cy - h / 2)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    s = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    area = frame[y0:y1, x0:x1]
    area[:] = np.clip(area * (1 - s[..., 1:2]) + s[..., :1], 0, 255).astype(np.uint8)


def main():
    files = [p for p in PHOTOS.iterdir() if not p.name.startswith(".")]
    videos = [p for p in files if p.suffix.lower() in VIDEOS]
    moving = {p.stem for p in videos}               # Live Photo = photo + video, same name
    photos = [p for p in files if p.suffix.lower() in TYPES and p.stem not in moving]
    live = sum(p.suffix.lower() in TYPES and p.stem in moving for p in files)
    print(f"Found {len(photos)} photos and {len(videos)} videos", flush=True)
    if live:
        print(f"{live} photos have a video with the same name (Live Photos), using the video.")
    files = photos + videos
    if SORT == "date":
        dates = {p: video_date(p) if p in videos else date_taken(p) for p in files}
        files.sort(key=lambda p: (dates[p], p.name))
    else:
        files.sort(key=lambda p: p.name.lower())
    if SORT == "shuffle":
        random.Random(SHUFFLE).shuffle(files)
    tiles, playable = [], []
    for i, p in enumerate(files):
        print(f"\rLoading {i + 1}/{len(files)}", end="", flush=True)
        try:
            tiles.append(Clip(p) if p in videos else load_tile(p))
            if p in videos:
                playable.append(p)
        except Exception as e:
            print(f"\nSkipped {p.name}: {e}")
    print()
    if not tiles:
        sys.exit("No photos or videos found in the photos folder.")
    info = sf.info(AUDIO)
    length = info.frames / info.samplerate
    if abs(length - AUDIO_LENGTH) > 0.3:
        print(f"Warning: audio.wav is {length:.1f} s but the timing was made for 36 s.")
    count = sum(isinstance(x, Clip) for x in tiles)
    print(f"{len(tiles) - count} photos, {count} videos, {length:.1f} s")

    for name in MOMENT_VIDEOS:
        if name not in [p.name for p in playable]:
            print(f"{name} is not in the photos folder, choosing another video for it.")
    chosen = [p for name in MOMENT_VIDEOS for p in playable if p.name == name]
    others = [p for p in playable if p not in chosen]
    random.Random(SHUFFLE).shuffle(others)
    others.sort(key=lambda p: video_length(p) < 2)          # very short ones last
    pool = chosen + others
    times = sorted(MOMENT_TIMES[:min(MOMENTS, len(pool))])
    used = min(len(pool), len(times) * min(TOGETHER, 4))
    queue = iter(pool)
    moments = []
    for i, start in enumerate(times):
        after = times[i + 1] if i + 1 < len(times) else AUDIO_LENGTH
        end = min(start + MOMENT_LENGTH, after - 0.3)
        names = []
        group = used // len(times) + (i < used % len(times))    # share the videos out evenly
        for n, place in enumerate(LAYOUTS[group]):
            p = next(queue)
            moments.append(Moment(p, start + n * STAGGER, end + n * 0.05, place))
            names.append(p.name)
        print(f"Pop-out at {start:.0f}s: {', '.join(names)}", flush=True)
    if used < len(pool):
        print(f"{len(pool) - used} videos only play small in the tunnel.")

    print("Building the tunnel", flush=True)
    wall, clips = build_wall(tiles)
    del tiles
    tunnel = Tunnel(wall, clips)
    print("Rendering", flush=True)
    person = person_layer() if PERSON else None
    big = find_font(215, ["Impact.ttf", "Arial Black.ttf", "ariblk.ttf", "Anton-Regular.ttf",
                          "DejaVuSans-Bold.ttf"])
    small = find_font(42, ["Arial Bold.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"])
    digits = [text_sprite(ch, big) for ch in TEXT]
    widths = [big.getlength(ch) + 6 for ch in TEXT]

    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", AUDIO,
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-af", f"afade=t=out:st={max(0, length - 0.8):.3f}:d=0.8",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-threads", "4", "-maxrate", "25M", "-bufsize", "50M",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-movflags", "+faststart", OUTPUT,
    ]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = round(length * FPS)
    voices = voice_level(AUDIO)
    depth = 0.0
    for f in range(total):
        t = f / FPS
        voice = float(voices[min(f, len(voices) - 1)])
        focus = max((m.focus(t) for m in moments), default=0.0)
        step = 1.5 * SPEED * speed_at(t, voice) * (1 - 0.55 * focus) / FPS
        depth += step
        turn = 0.35 * math.sin(2 * math.pi * t / 13)
        light = light_at(t, voice) * (1 - 0.5 * focus)
        if light == 0:
            frame = np.zeros((H, W, 3), np.uint8)
        else:
            if f % (FPS // CLIP_FPS) == 0 or f == round(VOICE * FPS):
                tunnel.play(depth, t)
            lit = (sum(n <= t + 1 / FPS for n in SYLLABLES)
                   if VOICE <= t < DROP else None)
            frame = tunnel.frame(depth, turn, 0.4 * step, light, lit)

        if digits:
            x = CX - sum(widths) / 2
            beat = math.floor((t - FIRST_BEAT) / BEAT + 1e-6)    # digits jump one after the other
            since = t - FIRST_BEAT - beat * BEAT
            for i, sprite in enumerate(digits):
                jump = 0.16 * math.exp(-since / 0.1) if i == beat % len(digits) else 0.0
                paste(frame, sprite, x + widths[i] / 2, 965 - 90 * jump, 1 + jump)
                x += widths[i]
            if COUNTER:
                day = 1 + round(364 * min(1, t / (length - 0.8)))
                paste(frame, text_sprite(f"{day}/365", small), CX - sum(widths) / 2 + 60, 815)

        for m in moments:
            m.draw(frame, t)

        if person is not None:
            add_person(frame, *person, min(1.0, light + 0.25), 1 + 0.02 * hit_at(t))
        ff.stdin.write(frame.tobytes())
        if f % 30 == 0:
            print(f"\r{100 * f // total}%", end="", flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("\nffmpeg failed, see the message above.")
    print(f"\rDone: {OUTPUT}")


if __name__ == "__main__":
    print("Starting", flush=True)
    main()