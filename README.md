# 2026 Recap Reels in Python

Python scripts that turn a folder of photos and videos into a year recap reel for Instagram. Everything moves with the music: the kicks, the singing, the silence and the drop.

I had about 85 photos and 22 videos from 2026 and wanted a recap reel, so I made it with code instead of a video editor.

| Script | What it makes | Output |
|---|---|---|
| `tunnel.py` | You stand inside a 3D tunnel made of your photos and fly through it | `tunnel.mp4` |
| `strips.py` | 10 film strips of photos slide left and right behind you | `strips.mp4` |

Both videos are 1080x1920 at 30 fps, and as long as the song. A third script, `analyze.py`, finds the timing of any other song.

## The song

I made these for one song: a 36-second clip of a Malayalam song, about 118 BPM. **The timing for that clip is built into the scripts**, worked out by hand:

| Time | In the song | In the video |
|---|---|---|
| 0:00 - 0:01.5 | Opening | Photos move with the voice |
| 0:01.5 - 0:01.9 | Short silence | Everything goes dark, only the text stays |
| 0:01.9 - 0:04.5 | Voice alone | Photos light up syllable by syllable |
| 0:04.5 | The beat drops | Flash and a big rush |
| 0:04.5 - 0:36 | Main part | A push on every kick, faster when the singing is louder |

Videos also pop up big, up to 4 at a time, at 6 points in the song.

The song is not in this repo because it isn't mine to share. For any other song, run `analyze.py` first.

## Using your own song

```bash
python analyze.py mysong.mp3 --start 0:42 --end 1:18
```

This cuts that part out, saves it as `song.wav`, and finds the tempo, kicks, sung lines, silence and drop. If you already have the right clip as `song.wav`, run `python analyze.py song.wav`.

It writes two files:

- **`timing.json`**: the times it found. `tunnel.py` and `strips.py` use this file when it is there, instead of the built-in timing.
- **`timing_check.wav`**: your song with sounds on top, to check it by ear. High click = kick, low beep = sung line, long tone = drop.

If something is off, change the time in `timing.json` and run the video script again:

| Value | Meaning |
|---|---|
| `length` | Length of the song in seconds |
| `first_beat`, `beat` | Time of the first beat, and seconds between beats |
| `silence`, `voice`, `drop` | When a silence starts, when the sound comes back, and when the beat drops. `null` = there is none |
| `syllables` | When photos light up, between `voice` and `drop` |
| `kicks`, `small_hits` | Strong and weaker hits |
| `lines` | When a new sung line starts |
| `moments` | When videos pop up, most important first |

It works best with a clear, steady beat, and with clips of 30 to 60 seconds. It can miss a drop, or find sung lines in music without singing. Without a drop, the video just moves with the kicks and the voice.

To go back to the built-in timing, delete `timing.json`.

## Setup

I used Python 3.12 on a Mac.

```bash
python3 -m venv venv
source venv/bin/activate
pip install numba numpy pillow pillow-heif imageio-ffmpeg soundfile librosa
```

You don't need to install ffmpeg, it comes with `imageio-ffmpeg`.

Put everything in one folder:

```
.
├── tunnel.py
├── strips.py
├── analyze.py
├── song.wav
├── person.png
└── photos/
    ├── IMG_0001.HEIC
    ├── IMG_0002.MOV
    └── ...
```

- **`photos/`**: your photos (HEIC, JPG, PNG) and videos (MOV, MP4, M4V). iPhone files work as they are, including HDR videos. If a photo and a video have the same name (a Live Photo), only the video is used.
- **`person.png`**: you from behind, cut out with a transparent background. Without it, `tunnel.py` draws a simple figure and `strips.py` shows nobody.

## Run

```bash
python tunnel.py
python strips.py
```

Each one takes a few minutes.

## Settings

They are at the top of each script. The most useful ones:

| Setting | What it does |
|---|---|
| `SHUFFLE` | Change the number to get a different mix of photos |
| `SPEED` | 0.7 = calmer, 1.3 = faster |
| `MOMENTS` | How many times videos pop up |
| `MOMENT_VIDEOS` | Choose which videos pop up, and in what order |
| `MOMENT_SIZE`, `MOMENT_OPACITY` | Size and transparency of the pop-ups |
| `PERSON_SIZE`, `PERSON_LIGHT` | Size and brightness of the person |
| `COLUMNS` (tunnel) | Photos around the tunnel, fewer = bigger |
| `STRIPS` (strips) | Number of strips, fewer = bigger photos |
| `DIRECTION` (strips) | `"left-right"` or `"up-down"` |
| `CURVE` (strips) | 0 = straight film, 1 = soft bend |

## How it works

1. **Loading:** photos are resized and their colours converted for video. Videos are cut to a few seconds from the middle, and HDR is converted to normal colours.
2. **Music:** the times of the hits and the loudness of the voice set the speed and brightness of every frame.
3. **Drawing:** Numba draws each frame. The tunnel works out where the line of sight through every pixel hits the inside of a tube, and shows the photo at that spot. The strips are long loops of film that slide sideways.
4. **Saving:** the frames go straight to ffmpeg, which adds the song and writes the MP4.