"""Film strips of photos sliding past, with you standing in front (1080x1920).

The timing was made for one specific song.wav (36 s, about 118 BPM).
Needs, in the same folder: photos/ (photos and videos)  song.wav  person.png
Run: python strips_reel.py
"""
import io
import math
import random
import re
import subprocess
import sys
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
OUTPUT = "strips.mp4"
DIRECTION = "left-right"    # "left-right" or "up-down"
STRIPS = 10             # how many strips, fewer = bigger photos (try 4 for up-down)
CURVE = 0               # how much the film bends, 0 = straight, 1 = soft bend
SHUFFLE = 1             # change this number to get a different mix
SPEED = 1.0             # 0.7 = calmer, 1.3 = faster
WALL_LIGHT = 0.85       # brightness of the strips
SMALL_TEXT = "RECAP"    # "" = no text
BIG_TEXT = "2026"
TEXT_OPACITY = 0.7      # 1 = solid, 0.4 = very see-through
PERSON = True
PERSON_FILE = "person.png"
PERSON_OPACITY = 0.8    # 1 = solid, 0.4 = very see-through
PERSON_LIGHT = 1.0      # 0 = pure black silhouette, 1 = as in the photo
PERSON_SIZE = 1.0       # 1.1 = bigger, 0.9 = smaller
MOMENTS = 6             # how many times videos pop up, 0 to 8
TOGETHER = 4            # most videos per pop-up, 1 to 4 (no video is used twice)
MOMENT_SIZE = 0.8       # 1 = bigger, 0.65 = smaller
MOMENT_OPACITY = 0.7    # 1 = solid, 0.4 = very see-through
MOMENT_VIDEOS = []      # choose them, in order, e.g. ["IMG_1234.MOV", "IMG_1250.MOV"]
CLIP_SECONDS = 6        # how much of each video plays before it loops
FPS = 30
# ------------------------------

W, H = 1080, 1920
CX = 540
UPRIGHT = DIRECTION == "up-down"
ALONG, ACROSS = (H, W) if UPRIGHT else (W, H)       # along the film, across the film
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
FLY_IN, FLY_OUT = 0.30, 0.30
# places on screen: centre x, centre y, largest width, largest height
PLACES = [(220, 905, 400, 500), (860, 905, 400, 500),
          (205, 1470, 370, 520), (875, 1470, 370, 520)]
LAYOUTS = {1: [(CX, 830, 700, 420)], 2: PLACES[:2],
           3: [(225, 1180, 420, 660), PLACES[1], PLACES[3]], 4: PLACES}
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
    """How fast the strips move, 1 = about 300 pixels per second."""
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
@nb.njit(parallel=True, cache=False, fastmath=True)
def draw_strip(out, film, middle, shift, blur, light, bend, phase, upright):
    """Draw one film strip: moved along its length, softly curved, smeared when fast."""
    length, wide = film.shape[0], film.shape[1]
    total = out.shape[0] if upright else out.shape[1]
    limit = out.shape[1] if upright else out.shape[0]
    taps = min(24, max(1, int(blur / 2.5)))
    for a in nb.prange(total):
        wave = 2 * np.pi * a / 1500 + phase
        left = middle + bend * 26 * np.sin(wave) - wide / 2
        # the film leans towards and away from us: light and spacing change a little
        k = light * (1 + bend * 0.20 * np.cos(wave - 0.6)) / taps
        place = a + shift + bend * 34 * np.sin(wave + 1.0)
        for c in range(max(0, int(left) - 1), min(limit, int(left + wide) + 2)):
            f = c - left
            edge = min(1.0, max(0.0, min(f + 0.5, wide - f - 0.5)))
            if edge <= 0:
                continue
            f = min(max(f, 0.0), wide - 1.001)
            c0 = int(f)
            q = f - c0
            r = g = b = 0.0
            for n in range(taps):
                p = place + blur * ((n + 0.5) / taps - 0.5)
                p0 = int(np.floor(p))
                e = p - p0
                p1, p0 = (p0 + 1) % length, p0 % length
                m0, m1 = (1 - e) * (1 - q), (1 - e) * q
                m2, m3 = e * (1 - q), e * q
                r += film[p0, c0, 0] * m0 + film[p0, c0 + 1, 0] * m1 + film[p1, c0, 0] * m2 + film[p1, c0 + 1, 0] * m3
                g += film[p0, c0, 1] * m0 + film[p0, c0 + 1, 1] * m1 + film[p1, c0, 1] * m2 + film[p1, c0 + 1, 1] * m3
                b += film[p0, c0, 2] * m0 + film[p0, c0 + 1, 2] * m1 + film[p1, c0, 2] * m2 + film[p1, c0 + 1, 2] * m3
            y = np.int64(a) if upright else np.int64(c)
            x = np.int64(c) if upright else np.int64(a)
            out[y, x, 0] = int(min(255.0, out[y, x, 0] * (1 - edge) + r * k * edge + 0.5))
            out[y, x, 1] = int(min(255.0, out[y, x, 1] * (1 - edge) + g * k * edge + 0.5))
            out[y, x, 2] = int(min(255.0, out[y, x, 2] * (1 - edge) + b * k * edge + 0.5))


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


# ---------- photos and videos ----------
def tile_size(w, h, side):
    """Fill the film's width and keep the photo's own shape, except for very long ones."""
    shape = min(1.6, max(0.62, w / h))
    return (side, round(side / shape)) if UPRIGHT else (round(side * shape), side)


def load_tile(path, side):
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
    return np.asarray(ImageOps.fit(im, tile_size(*im.size, side), Image.LANCZOS,
                                   centering=(0.5, 0.4)))


def video_info(path):
    return subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)],
                          capture_output=True, text=True, errors="replace").stderr


HDR_CURVE = np.array([min(1.0, 1.22 * v / 255) ** 2.4 for v in range(256)], np.float32)
WIDE_TO_NORMAL = np.float32([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083],
                             [-0.0182, -0.1006, 1.1187]])


def hdr_to_normal(img):
    """iPhone HDR video looks grey if used directly; bring it to normal colours."""
    linear = HDR_CURVE[img] @ WIDE_TO_NORMAL.T
    return (np.clip(linear, 0, 1) ** (1 / 2.4) * 255 + 0.5).astype(np.uint8)


def video_length(path):
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", video_info(path))
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0


def read_frames(path, seconds, fps, scale, quality, side=None):
    """The middle part of a video as small JPEGs, so it fits in memory."""
    text = video_info(path)
    hdr = "arib-std-b67" in text or "smpte2084" in text
    skip = max(0.0, (video_length(path) - seconds) / 2)
    size = f"fps={fps},scale={scale}{':in_color_matrix=bt2020' if hdr else ''}"
    ff = subprocess.Popen([FFMPEG, "-loglevel", "error", "-threads", "2", "-ss", f"{skip:.2f}",
                           "-i", str(path), "-t", f"{seconds:.2f}", "-map", "0:v:0", "-an",
                           "-vf", size, "-f", "image2pipe", "-c:v", "ppm", "-pix_fmt", "rgb24", "-"],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    out = []
    while ff.stdout.readline().strip() == b"P6":
        w, h = map(int, ff.stdout.readline().split())
        ff.stdout.readline()
        raw = ff.stdout.read(w * h * 3)
        if len(raw) < w * h * 3:
            break
        img = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
        im = Image.fromarray(hdr_to_normal(img) if hdr else img)
        if side:
            im = ImageOps.fit(im, tile_size(w, h, side), Image.LANCZOS)
        data = io.BytesIO()
        im.save(data, "JPEG", quality=quality)
        out.append(data.getvalue())
    ff.stdout.close()
    ff.wait()
    if not out:
        raise ValueError("could not read this video")
    return out


def decode(data):
    return np.array(Image.open(io.BytesIO(data)).convert("RGB"))


class Clip:
    """A small looping video inside a strip."""

    def __init__(self, path, side):
        self.jpegs = read_frames(path, CLIP_SECONDS, CLIP_FPS,
                                 "640:640:force_original_aspect_ratio=increase", 93, side)

    def at(self, t):
        return decode(self.jpegs[int(t * CLIP_FPS + 1e-6) % len(self.jpegs)])


def rounded(img, corner):
    """Round the corners of a photo, like a frame on film."""
    h, w = img.shape[:2]
    mask = Image.new("L", (w * 4, h * 4), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w * 4 - 1, h * 4 - 1], corner * 4, fill=255)
    return np.asarray(mask.resize((w, h), Image.LANCZOS), np.float32)[..., None] / 255


class Strip:
    """A loop of black film with holes along both edges. Stored lengthwise."""

    def __init__(self, items, side, wide, middle, direction, pace, phase):
        self.middle, self.direction, self.pace, self.phase = middle, direction, pace, phase
        margin, line = (wide - side) // 2, max(8, round(wide * 0.045))
        self.margin, self.clips, tiles, at = margin, [], [], 0
        while at < ALONG + 2 * wide:                # repeat if there are too few photos
            for it in items:
                img = it.at(0) if isinstance(it, Clip) else it
                mask = rounded(img, max(5, wide // 28))
                tiles.append((at, img, mask))
                if isinstance(it, Clip):
                    self.clips.append((at, img.shape[0 if UPRIGHT else 1], it, mask))
                at += img.shape[0 if UPRIGHT else 1] + line
        self.film = np.full((at, wide, 3), 14, np.uint8)
        for start, img, mask in tiles:
            self.put(start, img, mask)
        # the holes
        step = at / round(at / (wide * 0.118))
        hw, hh = round(margin * 0.56), round(step * 0.62)
        hole = Image.new("L", (hw * 4, hh * 4), 0)
        ImageDraw.Draw(hole).rounded_rectangle([0, 0, hw * 4 - 1, hh * 4 - 1], hw, fill=255)
        hole = np.asarray(hole.resize((hw, hh), Image.LANCZOS), np.float32)[..., None] / 255
        hole = (14 + hole * (np.array([232, 229, 220]) - 14)).astype(np.uint8)
        for n in range(round(at / step)):
            a = int(n * step + (step - hh) / 2)
            for c in ((margin - hw) // 2, wide - margin + (margin - hw + 1) // 2):
                self.film[a:a + hh, c:c + hw] = hole

    def put(self, start, img, mask):
        img = (img * mask + 14 * (1 - mask)).astype(np.uint8)
        if not UPRIGHT:
            img = img.transpose(1, 0, 2)
        self.film[start:start + img.shape[0], self.margin:self.margin + img.shape[1]] = img

    def play(self, shift, t):
        total = len(self.film)
        for start, long, clip, mask in self.clips:
            if (start + long - shift + 60) % total < ALONG + long + 120:
                self.put(start, clip.at(t), mask)


class Moment:
    """A video that jumps out of the strips, plays big, and slides away."""

    def __init__(self, path, start, end, place):
        self.start, self.end, self.place = start, end, place
        self.side = -1 if place[0] < CX else 1
        self.jpegs = read_frames(path, end - start + 0.1, FPS,
                                 "660:660:force_original_aspect_ratio=decrease", 92)

    def focus(self, t):
        """0 = strips only, 1 = all attention on the video."""
        return max(0.0, min(1.0, (t - self.start) / FLY_IN, (self.end - t) / FLY_OUT))

    def draw(self, frame, t):
        if not self.start <= t < self.end or not self.jpegs:
            return
        n = len(self.jpegs)
        i = int((t - self.start) * FPS + 1e-6) % (2 * n)            # forwards, then backwards
        img = decode(self.jpegs[min(i, 2 * n - 1 - i)])
        x = min(1.0, (t - self.start) / FLY_IN)
        arrive = 1 + 2.4 * (x - 1) ** 3 + 1.4 * (x - 1) ** 2        # overshoots a little
        out = max(0.0, 1 - (self.end - t) / FLY_OUT)
        x0, y0, wide, high = self.place
        scale = min(wide / img.shape[1], high / img.shape[0]) * MOMENT_SIZE
        scale *= max(0.15, arrive) * (1 + 0.02 * (t - self.start) + 0.03 * hit_at(t))
        near = max(0.0, min(1.0, arrive))
        cx, cy = x0, y0                             # leaves in the direction the strips move
        if UPRIGHT:
            cy += self.side * 620 * out ** 2
        else:
            cx += self.side * 520 * out ** 2
        add_card(frame, img, cx, cy, scale, self.side * (0.035 + 0.12 * (1 - near)),
                 MOMENT_OPACITY * min(1.0, x * 3) * (1 - out ** 2))


# ---------- you and the text ----------
def person_layer():
    """How much of the strips shows through (0 at the person), and the person's own colours."""
    colour = np.zeros((H, W, 3), np.uint8)
    if not Path(PERSON_FILE).exists():
        print(f"{PERSON_FILE} is missing, so nobody stands in front.")
        return None
    im = Image.open(PERSON_FILE).convert("RGBA")
    if im.getchannel("A").getextrema()[0] > 250:
        sys.exit(f"{PERSON_FILE} has no transparent background. Cut the person out first.")
    im = im.crop(im.getchannel("A").point(lambda v: 255 * (v > 40)).getbbox())
    size = 1130 / im.height * PERSON_SIZE       # a little too tall, so the feet are cut off
    size = min(size, 1060 / im.width)
    im = im.resize((round(im.width * size), round(im.height * size)), Image.LANCZOS)
    head = np.asarray(im.getchannel("A"))[:int(im.height * 0.12)].max(axis=0) > 128
    middle = int(np.flatnonzero(head).mean())   # head in the centre
    at = (CX - middle, max(985, H - im.height))
    shape = Image.new("L", (W, H), 0)
    shape.paste(im.getchannel("A"), at)
    picture = Image.new("RGB", (W, H))
    picture.paste(im.convert("RGB"), at)
    a = np.asarray(shape, np.float32)[..., None] / 255
    colour = (np.asarray(picture, np.float32) * a * PERSON_LIGHT).astype(np.uint8)
    s = np.asarray(shape, np.float32)
    halo = np.asarray(shape.filter(ImageFilter.GaussianBlur(22)), np.float32) * 0.65
    cover = np.maximum(s, halo) * PERSON_OPACITY
    return 255 - cover.astype(np.uint8), (colour * PERSON_OPACITY).astype(np.uint8)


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
    print("Starting", flush=True)
    files = [p for p in PHOTOS.iterdir() if not p.name.startswith(".")]
    videos = [p for p in files if p.suffix.lower() in VIDEOS]
    moving = {p.stem for p in videos}               # Live Photo = photo + video, same name
    photos = [p for p in files if p.suffix.lower() in TYPES and p.stem not in moving]
    print(f"Found {len(photos)} photos and {len(videos)} videos", flush=True)
    extra = 18 if CURVE else 0                      # curved strips run slightly off screen
    lane = (ACROSS + 2 * extra) / STRIPS
    wide = round(lane - (12 if CURVE else 4))
    side = round(wide * (0.77 if CURVE else 0.8)) // 2 * 2
    wide = side + 2 * ((wide - side) // 2)

    # scatter everything, with the videos shared out over all strips
    mix = random.Random(SHUFFLE)
    rows = [[] for _ in range(STRIPS)]
    playable, k = [], 0
    for group in (sorted(videos), sorted(photos)):
        mix.shuffle(group)
        for p in group:
            print(f"\rLoading {k + 1}/{len(videos) + len(photos)}", end="", flush=True)
            k += 1
            try:
                it = Clip(p, side) if p in videos else load_tile(p, side)
            except Exception as e:
                print(f"\nSkipped {p.name}: {e}")
                continue
            if p in videos:
                playable.append(p)
            min(mix.sample(rows, STRIPS), key=len).append(it)    # shortest strip, random if equal
    print()
    rows = [r for r in rows if r]
    if not rows:
        sys.exit("No photos or videos found in the photos folder.")
    while len(rows) < STRIPS:
        rows.append(rows[len(rows) - 1])
    for r in rows:
        mix.shuffle(r)
    strips = [Strip(r, side, wide, lane * (n + 0.5) - extra, 1 if n % 2 == 0 else -1,
                    mix.uniform(0.88, 1.15), 0.45 * n) for n, r in enumerate(rows)]

    info = sf.info(AUDIO)
    length = info.frames / info.samplerate
    if abs(length - AUDIO_LENGTH) > 0.3:
        print(f"Warning: song.wav is {length:.1f} s but the timing was made for 36 s.")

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
        print(f"Pop-up at {start:.0f}s: {', '.join(names)}", flush=True)
    if used < len(pool):
        print(f"{len(pool) - used} videos only play small in the strips.")

    person = person_layer() if PERSON else None
    fonts = ["Impact.ttf", "Arial Black.ttf", "ariblk.ttf", "Anton-Regular.ttf", "DejaVuSans-Bold.ttf"]
    big, small = find_font(330, fonts), find_font(120, fonts)
    digits = [text_sprite(ch, big) * TEXT_OPACITY for ch in BIG_TEXT]
    widths = [big.getlength(ch) + 8 for ch in BIG_TEXT]
    letters = [text_sprite(ch, small) * TEXT_OPACITY for ch in SMALL_TEXT]
    spaces = [small.getlength(ch) for ch in SMALL_TEXT]
    # spread RECAP over the width of 2026
    air = (sum(widths) - 8 - sum(spaces)) / max(1, len(spaces) - 1) if BIG_TEXT else 20
    reveal = mix.sample(range(STRIPS), STRIPS)      # order in which strips light up

    cmd = [
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", AUDIO,
        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-af", f"afade=t=out:st={max(0, length - 0.8):.3f}:d=0.8",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-threads", "4",
        "-maxrate", "25M", "-bufsize", "50M",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-movflags", "+faststart", OUTPUT,
    ]
    print("Rendering", flush=True)
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = round(length * FPS)
    voices = voice_level(AUDIO)
    moved = 0.0
    for f in range(total):
        t = f / FPS
        voice = float(voices[min(f, len(voices) - 1)])
        focus = max((m.focus(t) for m in moments), default=0.0)
        step = (330 if UPRIGHT else 280) * SPEED * speed_at(t, voice) * (1 - 0.5 * focus) / FPS
        moved += step
        light = WALL_LIGHT * light_at(t, voice) * (1 - 0.4 * focus)
        frame = np.zeros((H, W, 3), np.uint8)
        lit = STRIPS
        if VOICE <= t < DROP:                       # strips light up syllable by syllable
            done = sum(x <= t + 1 / FPS for x in SYLLABLES)
            lit = math.ceil(STRIPS * done / len(SYLLABLES))
        for n, st in enumerate(strips):
            shift = st.direction * st.pace * moved
            if f % (FPS // CLIP_FPS) == 0:
                st.play(shift, t)
            if light > 0:
                draw_strip(frame, st.film, st.middle, shift, 0.5 * step * st.pace,
                           light * (1.0 if reveal.index(n) < lit else 0.08),
                           CURVE, st.phase + 0.5 * t, UPRIGHT)
        for m in moments:
            m.draw(frame, t)
        if person is not None:
            add_person(frame, *person, min(1.0, light + 0.3), 1 + 0.02 * hit_at(t))
        x = CX - (sum(spaces) + air * (len(spaces) - 1)) / 2
        for w, sprite in zip(spaces, letters):
            paste(frame, sprite, x + w / 2, 235)
            x += w + air
        x = CX - sum(widths) / 2
        beat = math.floor((t - FIRST_BEAT) / BEAT + 1e-6)       # digits jump one after the other
        since = t - FIRST_BEAT - beat * BEAT
        for i, sprite in enumerate(digits):
            jump = 0.10 * math.exp(-since / 0.1) if i == beat % len(digits) else 0.0
            paste(frame, sprite, x + widths[i] / 2, 460 - 90 * jump, 1 + jump)
            x += widths[i]
        ff.stdin.write(frame.tobytes())
        if f % 30 == 0:
            print(f"\r{100 * f // total}%", end="", flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("\nffmpeg failed, see the message above.")
    print(f"\rDone: {OUTPUT}")


if __name__ == "__main__":
    main()