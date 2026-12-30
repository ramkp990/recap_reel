"""Find the timing of a song, so tunnel.py and strips.py can move with it.

    python analyze.py song.wav
    python analyze.py mysong.mp3 --start 0:42 --end 1:18

The second form also cuts that part out and saves it as song.wav.

Writes timing.json (used by the two scripts) and timing_check.wav, which is the song
with a click on every time it found. If something is off, correct it in timing.json.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import librosa
import numpy as np
import soundfile as sf

SR = 44100
HOP = 256
SONG = Path("song.wav")


def seconds(text):
    """'1:18' or '78' or '78.5' to seconds."""
    total = 0.0
    for part in text.split(":"):
        total = total * 60 + float(part)
    return total


def prepare(path, start, end, overwrite):
    """Make song.wav from any audio or video file, unless the file already is song.wav."""
    if not path.exists():
        sys.exit(f"{path} does not exist.")
    same = SONG.exists() and path.resolve() == SONG.resolve()
    if same and start is None and end is None:
        return
    if same:
        sys.exit("To cut a part out, give the full song under another name than song.wav.")
    if SONG.exists() and not overwrite:
        sys.exit("song.wav already exists. Move it away, or add --overwrite to replace it.")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", str(start)]
    if end is not None:
        cmd += ["-t", str(end - (start or 0))]
    done = subprocess.run(cmd + ["-i", str(path), "-vn", "-ar", str(SR), str(SONG)])
    if done.returncode:
        sys.exit("Could not read that file.")
    print("Saved song.wav")


def peaks(curve, times, gap):
    """Local maxima, strongest first, at least gap seconds apart: (time, strength)."""
    top = np.flatnonzero((curve[1:-1] >= curve[:-2]) & (curve[1:-1] > curve[2:])) + 1
    out = []
    for i in top[np.argsort(-curve[top])]:
        if curve[i] <= 0:
            break
        if all(abs(times[i] - t) >= gap for t, _ in out):
            out.append((float(times[i]), float(curve[i])))
    return out


def rise(level, width):
    """How much louder it is than a moment ago (in log units)."""
    out = np.zeros_like(level)
    logs = np.log(level + 0.02 * np.percentile(level, 95) + 1e-9)
    out[width:] = logs[width:] - logs[:-width]
    return np.maximum(out, 0)


def smooth(x, secs):
    n = max(1, int(secs * SR / HOP))
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), np.ones(n) / n, "valid")


def find_beat(y, onset, times):
    """Seconds per beat and time of the first beat, for a steady tempo."""
    tempo, _ = librosa.beat.beat_track(onset_envelope=onset, sr=SR, hop_length=HOP, start_bpm=120)
    tempo = float(np.atleast_1d(tempo)[0])
    if not tempo > 0:
        tempo = 120.0
    best = (-1.0, 60 / tempo, 0.0)
    for bpm in np.arange(tempo * 0.96, tempo * 1.04, 0.05):
        beat = 60 / bpm
        for first in np.arange(0, beat, 0.01):
            score = np.interp(np.arange(first, times[-1], beat), times, onset).mean()
            if score > best[0]:
                best = (score, beat, first)
    return best[1], best[2]


def find_silence(loud, times, length):
    """Short gaps where the music stops: list of (start, end)."""
    quiet = loud < 0.16 * np.percentile(loud, 90)
    out, start = [], None
    for t, q in zip(times, quiet):
        if q and start is None:
            start = t
        elif not q and start is not None:
            if t - start >= 0.2 and start > 0.5 and t < length - 2:
                out.append((float(start), float(t)))
            start = None
    return out


def find_drop(low, loud, times, kicks, silences, length):
    """The moment the bass comes in hardest, or None if the song has no clear drop."""
    best = (0.0, None)
    power = low / (np.percentile(low, 90) + 1e-9)
    body = loud / (np.percentile(loud, 90) + 1e-9)
    for t, _ in kicks:
        if not 1.5 < t < length * 0.8:
            continue
        before = (times >= t - 2.5) & (times < t - 0.05)
        after = (times >= t) & (times < t + 2.5)
        jump = power[after].mean() - power[before].mean()
        jump += 0.5 * (body[after].mean() - body[before].mean())
        if any(0 <= t - end < 0.6 for _, end in silences):
            jump += 0.25                            # a pause right before makes it a real drop
        if jump > best[0]:
            best = (jump, t)
    return best[1] if best[0] > 0.3 else None


def find_lines(voice, times):
    """Where the singing comes back after a quieter moment."""
    out, last = [], -9.0
    for i, t in enumerate(times):
        if t < 0.8 or t - last < 1.5 or voice[i] < 0.55:
            continue
        recent = voice[(times >= t - 0.8) & (times < t)]
        if len(recent) and recent.min() < 0.36 and voice[i] - recent.min() > 0.25:
            out.append(float(t))
            last = t
    return out


def choose_moments(lines, kicks, length, silence, drop):
    """Good times for videos to pop up, spread over the song, best first."""
    def fits(t):
        if t < 1.5 or t > length - 2.8:
            return False
        if drop is not None:                        # keep the build-up and the drop free
            begin = drop if silence is None else silence
            return t < begin - 2.9 or t > drop + 1.4
        return True

    options = [(t, 1.0) for t in lines] + [(t, 0.0) for t in kicks]
    options = [o for o in options if fits(o[0])]
    chosen = []
    while options and len(chosen) < 8:
        def score(o):
            near = min([abs(o[0] - c) for c in chosen] + [abs(length - o[0]) + 1.5, 6.0])
            return near + 0.8 * o[1] - 0.02 * o[0]
        best = max(options, key=score)
        if chosen and min(abs(best[0] - c) for c in chosen) < 2.0:
            break
        chosen.append(best[0])
        options.remove(best)
    return chosen


def analyze(y):
    length = len(y) / SR
    spec = np.abs(librosa.stft(y, n_fft=2048, hop_length=HOP))
    freq = librosa.fft_frequencies(sr=SR, n_fft=2048)
    times = np.arange(spec.shape[1]) * HOP / SR

    def band(a, b):
        return np.sqrt((spec[(freq >= a) & (freq < b)] ** 2).sum(axis=0))

    low, loud = band(35, 130), band(35, 12000)
    voice = smooth(band(200, 4000), 0.17)
    voice = np.clip(voice / (np.percentile(voice, 95) + 1e-9), 0, 1)
    if loud.max() < 1e-3:
        sys.exit("This file is silent.")
    onset = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    beat, first = find_beat(y, onset, times)

    # kicks: sudden bass that is also loud enough to matter
    hits = peaks(rise(low, 6) * np.sqrt(np.clip(low / np.percentile(low, 95), 0, 1)), times, 0.28)
    if hits:
        strong = np.median([s for _, s in hits[:12]])
        hits = [(t, s / strong) for t, s in hits if s > 0.42 * strong]
    kicks = sorted(t for t, s in hits if s > 0.66)
    weak = [t for t, s in hits if s <= 0.66]

    # kicks can hide under a constant bass or be very light, so where there are none,
    # use the beats that have a clear hit on them
    typical = np.median([s for _, s in peaks(onset, times, 0.18)] or [0])
    full = smooth(low / np.percentile(low, 90), 1.0)
    clear = list(kicks)
    for t in np.arange(first, length - 0.3, beat):
        near = np.abs(times - t) < 0.045
        at = float(times[near][onset[near].argmax()])
        if onset[near].max() < typical or any(abs(at - k) < 1.6 * beat for k in clear):
            continue
        weak = [w for w in weak if abs(w - at) > 0.2]
        (kicks if np.interp(t, times, full) > 0.55 else weak).append(at)
    kicks.sort()

    silences = find_silence(smooth(loud, 0.03), times, length)
    drop = find_drop(low, loud, times, hits, silences, length)
    silence = back = None
    if drop is not None:
        before = [(a, b) for a, b in silences if b <= drop + 0.15 and drop - a < 6]
        if before:
            silence, back = max(before, key=lambda s: s[1] - s[0])
            if drop - back < 0.35:                  # the beat drops right out of the silence
                back = drop
    else:
        silences = []

    others = [(t, s) for t, s in peaks(onset, times, 0.18)
              if all(abs(t - k) > 0.16 for k in kicks)]
    limit = np.percentile(onset, 90)
    small = list(weak)
    for t, s in others[:max(4, len(kicks))]:
        if s > limit and all(abs(t - w) > 0.2 for w in small):
            small.append(t)
    small.sort()

    syllables = []
    if silence is not None and back < drop:
        inside = [t for t, _ in peaks(onset, times, 0.17) if back + 0.15 < t < drop - 0.25][:5]
        syllables = [back] + sorted(inside)
        kicks = [t for t in kicks if not silence - 0.05 < t < drop - 0.05]
        small = [t for t in small if not silence < t < drop]
    lines = [t for t in find_lines(voice, times)
             if drop is None or silence is None or not silence - 0.05 < t < drop + 1]

    def r(values):
        return [round(float(v), 2) for v in values]

    return {
        "length": round(length, 2),
        "first_beat": round(float(first), 3),
        "beat": round(float(beat), 4),
        "silence": None if silence is None else round(silence, 2),
        "voice": None if silence is None else round(back, 2),
        "drop": None if drop is None else round(drop, 2),
        "syllables": r(syllables),
        "kicks": r(kicks),
        "small_hits": r(small),
        "lines": r(lines),
        "moments": r(choose_moments(lines, kicks, length, silence, drop)),
    }


def save_check(y, found):
    """The song with sounds on top: high click = kick, low beep = line, long tone = drop."""
    out = 0.55 * y
    def add(at, pitch, secs, level):
        n = int(secs * SR)
        a = int(at * SR)
        tone = level * np.sin(2 * np.pi * pitch * np.arange(n) / SR) * np.linspace(1, 0, n) ** 2
        n = min(n, len(out) - a)
        if n > 0:
            out[a:a + n] += tone[:n]
    for t in found["kicks"]:
        add(t, 2000, 0.05, 0.4)
    for t in found["lines"]:
        add(t, 500, 0.25, 0.35)
    if found["drop"] is not None:
        add(found["drop"], 900, 0.9, 0.4)
    sf.write("timing_check.wav", np.clip(out, -1, 1), SR)


def main():
    ap = argparse.ArgumentParser(description="Find the timing of a song for the recap reels.")
    ap.add_argument("song", nargs="?", default="song.wav", help="audio or video file")
    ap.add_argument("--start", type=seconds, help="cut from here, like 0:42")
    ap.add_argument("--end", type=seconds, help="cut to here, like 1:18")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing song.wav")
    a = ap.parse_args()
    if a.end is not None and a.end <= (a.start or 0):
        sys.exit("--end has to be later than --start.")
    prepare(Path(a.song), a.start, a.end, a.overwrite)

    y, _ = librosa.load(str(SONG), sr=SR, mono=True)
    if len(y) < 8 * SR:
        sys.exit("The song is too short, use at least 8 seconds.")
    found = analyze(y)
    body = ",\n".join(f'  "{k}": {json.dumps(v)}' for k, v in found.items())
    Path("timing.json").write_text("{\n" + body + "\n}\n")
    save_check(y, found)

    def at(v):
        return "none found" if v is None else f"{v:.2f} s"
    print(f"Length:   {found['length']:.1f} s")
    print(f"Tempo:    {60 / found['beat']:.1f} BPM")
    print(f"Silence:  {at(found['silence'])}")
    print(f"Drop:     {at(found['drop'])}")
    print(f"Kicks:    {len(found['kicks'])}")
    print(f"Lines:    {len(found['lines'])}")
    print(f"Pop-ups:  {', '.join(f'{t:.1f}' for t in sorted(found['moments'])) or 'none'}")
    if found["length"] > 90:
        print("Long song: a reel of 30 to 60 seconds works better, see --start and --end.")
    print("Saved timing.json. Listen to timing_check.wav to check it.")


if __name__ == "__main__":
    main()