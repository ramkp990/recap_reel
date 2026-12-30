# 2026 Recap Reels in Python

Two Python scripts that turn a folder of photos and videos into a year recap reel for Instagram. Everything moves with the music: the kicks, the singing, the silence and the drop.

I had about 85 photos and 22 videos from 2026 and wanted a recap reel, so I made it with code instead of a video editor.

| Script | What it makes | Output |
|---|---|---|
| `tunnel.py` | You stand inside a 3D tunnel made of your photos and fly through it | `tunnel.mp4` |
| `strips.py` | 10 film strips of photos slide left and right behind you | `strips.mp4` |

Both videos are 1080x1920, 30 fps and 36 seconds long.

## It is made for one song

**The timing only works with this `song.wav`**: a 36-second clip of a Malayalam song, about 118 BPM. The times of the kicks, sung lines, silence and drop are written into the scripts. They are not detected automatically.

With another song, or the same song cut differently, the scripts still run, but the movement won't match the music. See [Using another song](#using-another-song).

| Time | In the song | In the video |
|---|---|---|
| 0:00 - 0:01.5 | Opening | Photos move with the voice |
| 0:01.5 - 0:01.9 | Short silence | Everything goes dark, only the text stays |
| 0:01.9 - 0:04.5 | Voice alone | Photos light up syllable by syllable |
| 0:04.5 | The beat drops | Flash and a big rush |
| 0:04.5 - 0:36 | Main part | A push on every kick, faster when the singing is louder |

Videos also pop up big, up to 4 at a time, at 6 points in the song.

## Setup

I used Python 3.12 on a Mac.

```bash
python3 -m venv venv
source venv/bin/activate
pip install numba numpy pillow pillow-heif imageio-ffmpeg soundfile
```

You don't need to install ffmpeg, it comes with `imageio-ffmpeg`.

Put everything in one folder:

```
.
├── tunnel.py
├── strips.py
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

## Using another song

Change the values under `# ---------- the music ----------` in the script:

| Value | Meaning |
|---|---|
| `AUDIO_LENGTH` | Length of the clip in seconds |
| `FIRST_BEAT`, `BEAT` | Time of the first beat, and seconds between beats (60 / BPM) |
| `SILENCE`, `VOICE`, `DROP` | When the silence starts, the voice comes back and the beat drops |
| `SYLLABLES` | When photos light up, between `VOICE` and `DROP` |
| `KICKS`, `SMALL_HITS` | Strong and weaker hits |
| `LINES` | When a new sung line starts |
| `MOMENT_TIMES` | When videos pop up, most important first |

`librosa` can help you find the tempo and the beats. Check them by ear too, because it sometimes reports half or double the real tempo.

## How it works

1. **Loading:** photos are resized and their colours converted for video. Videos are cut to a few seconds from the middle, and HDR is converted to normal colours.
2. **Music:** the kick times and the loudness of the voice set the speed and brightness of every frame.
3. **Drawing:** Numba draws each frame. The tunnel works out where the line of sight through every pixel hits the inside of a tube, and shows the photo at that spot. The strips are long loops of film that slide sideways.
4. **Saving:** the frames go straight to ffmpeg, which adds the song and writes the MP4.
