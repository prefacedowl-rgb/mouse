# Mouse

A desktop app for Windows and Mac that makes any object talk.

## Where things are

| Step | State |
|---|---|
| Cut out the object (BiRefNet V2, a closer second look, full-size edges) | Done |
| Transparent video from the command line, with lip sync (includes M1) | Done |
| M2: blinks, glances, eyebrows, moods (drawn faces, for older projects) | Done |
| M3: long recordings (splitting, one-hour tests) | Done |
| M4: app window, Home, Add Photo, Add Voice, Cut Out screen, projects | Done |
| M5: Face Editor, live preview, Test the voice | Done |
| M6: moods timeline | Done |
| M7: export screens | Done |
| M8: opening animation, settings, accessibility, design check | Done |
| M9: Windows app | Built and checked on GitHub, without a graphics card. `TRY_IT.md` has the tests for a real PC |
| Real face, video of yourself, Mouth Set, Go Live for OBS | Done on the Mac; `TRY_IT.md` has the tests that need a real camera, OBS or Windows |
| Mac app, 3D objects | Done |

## Set up (Mac)

    uv venv --python 3.11 .venv
    uv pip install -r requirements-dev.txt

FFmpeg and Rhubarb go in `bin/macos/` and the models in `assets/models/`. They are too
large for git; `THIRD_PARTY_LICENSES.md` lists where they came from. These two make the
programs and OpenCV for Apple Silicon from their official sources, with checked checksums:

    build_app/build_mac_programs.sh /tmp/mouse-programs
    build_app/build_mac_opencv.sh /tmp/mouse-opencv

## Open the app

    .venv/bin/python -m mouse

Add a photo, record or choose a video of yourself talking, fix the cut-out, place
your face, then export the video. "Save" keeps everything as a `.mouse` project.

- Your own eyes, nose and lips go onto the object, so the lips always fit the words.
- Look at the camera and keep your whole face in the picture. Phone videos work, also
  ones with uneven frame rates, turned sideways, or in HDR.
- The camera and microphone start only when you press the button, with a sign on screen.
- On "Your face", drag the picture to move the face. The sliders change its size, colour
  and movement. "Lips earlier or later" is only for fine-tuning; 0 is right.

### 3D objects

Instead of a photo you can choose a 3D model, as one `.glb` file. A photo has no sides, so it
turns only a little; a 3D object turns as far as you do.

- Turn and tilt it until you look at the side where the face should be. That is its front.
- Then drag the face to its place, once. There is nothing to cut out.
- It works in projects and in Go Live. Animations inside the model are not played.
- Models packed with Draco, Meshopt or KTX2 can't be read. Export those again without compression.
- Mouse brings no models. Check that the licence of yours allows what you want to do.

### Only a voice recording: the Mouth Set

If there is only a voice recording, choose "Use only a voice recording". The first time, Mouse
asks for your Mouth Set: a guided minute in front of the camera, one sound after another.

- Afterwards, choose a sound to see it again, record any one again, or delete everything.
- The recordings stay in Mouse's data folder on this computer (`mouth set`) and go nowhere else.
- M, B and P are found by comparing the recording with your own "pa, ba, ma" and "ta, da, ka".
- For English, typing what is said makes the lips more accurate.
- A video of yourself always looks better: it shows your real lips.

Projects made before this version open with their drawn face, without ears. The Face
Editor and the moods screen below are for those.

## Go Live, for OBS

On Home, press "Go Live", choose a camera and an object, then "Start". The setup guide on
that screen shows how to add the picture to OBS (Syphon on a Mac, Spout2 on Windows, or a
plain window on a green background). The sync test gives the delay to type into OBS.
Live video is never saved.

"Only my voice" is for when there is no camera. The microphone moves the lips, using your
Mouth Set. It is a guess from the sound and a moment late: closed lips and a wide open mouth
are usually right, sounds in between often are not. Use the camera whenever you can.

## The other screens

If the wrong thing was cut out, press "Pick the object" and draw a box around the
right one. "Try again" looks again around what is kept. The brushes fix details.

In the Face Editor:

- Drag a part to move it. Yellow corners tilt it, the side handle changes its
  size and the top handle turns it. "Tilt whole face" does this for everything.
- Shift-click or drag a box to choose several parts. Arrow keys nudge (Shift for
  bigger steps), Delete removes, Ctrl/Cmd+D duplicates, Ctrl/Cmd+A chooses all.
- Parts line up with each other; hold Ctrl/Cmd or Alt to place them freely.
- "Test the voice" plays three seconds with speech in them, moving as in the video.

On the moods screen:

- Drag a mood onto the timeline, or click it to add it at the playhead. Drag its
  middle to move it and its ends to resize it.
- Click a mouth on the Mouth track to choose another shape for it.
- "Suggest moods" only looks at how loud and high the voice is, and only suggests
  Calm or Excited. It does not detect feelings.
- Space plays and pauses. On the timeline, arrow keys move the chosen mood (Shift:
  one second, Alt: its end), Page Up/Down choose a mood, Enter chooses the mouth at
  the playhead, Delete removes.

On the export screen:

- Answer "Where will you use this video?", and Mouse picks the kind of file:

  | Answer | File | Transparent? |
  |---|---|---|
  | CapCut and most editing apps (chosen at first) | green screen MP4 | no, you remove the colour |
  | OBS and websites | WebM (VP9) | yes |
  | Premiere Pro | two MP4s: `name_color` and `name_mask` | with the mask |
  | Apps on a Mac (only on a Mac that can make it) | MOV (HEVC) | yes, but perhaps not on Windows |
  | Just a picture | PNG | yes |
  | Advanced: very large files | MOV (ProRes 4444), often more than 80 GB an hour | yes |

- "Quality" is Small, Balanced or High. "Maximum file size" starts at 10 GB; for videos longer than an hour
  it counts for each hour. Mouse aims for a quality, not for a size, so most videos are much smaller than that.
  If the limit is too small for a good picture, it says so and names a size that would do.
- The two MP4s in Premiere Pro: put `name_color` on a track above your background and `name_mask` on the track above
  that. Give `name_color` the effect Track Matte Key, set Matte to the track of the mask, and Composite Using to Matte Luma.
- For an object with fine hair, fur or spines, use WebM or the mask: a green screen leaves a little colour in them.
- "Fit" follows the object closely. In 9:16, 1:1 and 16:9, drag the object to place
  it and a yellow corner to resize it. Arrow keys nudge it (Shift: bigger steps).
- The expected size and time come from encoding eight short pieces of your own video, one of them the busiest.
- During an export you see the size so far and the size expected at the end. If it is going to be more than your limit,
  Mouse offers to start again smaller. It never changes the quality in the middle, or the length, pictures a second or resolution.
- An export can be paused and cancelled. The computer stays awake meanwhile. The file
  gets its name only when it is complete, and an export stops before the disk is full. If the computer stops in the
  middle, the next start of Mouse saves what was done of an MP4 or WebM as "name (unfinished)". An MP4 needs its size
  twice for a moment, while it is finished. Videos have 30 pictures a second.

"Make a video smaller…" on Home turns a large MOV from Mouse into a WebM, the two MP4s or a green screen MP4. The
original is never changed. The new file is checked for the same length, number of pictures, sound and transparency.

In Settings (on Home, or Cmd/Ctrl+comma): light or dark theme, the folder where saving
starts, the resolution of new projects, the graphics card, and the opening animation.
A click or any key skips the opening. It is left out when the computer is set to show
less movement.

Everything works with the keyboard: Tab moves on, Enter or Space presses, and a ring
shows where you are.

A saved project can also be exported from the command line:

    .venv/bin/python -m mouse.cli --project "My box.mouse" --out talk.mp4

Add `--format mask`, `--level small` (or `high`) and `--limit 5` (GB) if you like. To make a large video smaller:

    .venv/bin/python -m mouse.cli --shrink big.mov --out small.webm

A `.mouse` file is a zip with the photo and recording exactly as they were, the
cut-out before and after painting, and the settings. Unsaved work is kept every
30 seconds in `~/Library/Application Support/Mouse/unsaved` (on Windows
`%APPDATA%\Mouse\unsaved`) and offered again after a crash. Logs are next to it.

## The Mac app

It needs a Mac with Apple Silicon (M1 or newer) and macOS 14 or newer. Drag `Mouse.app` to
Applications. It is not signed by Apple, so the first time macOS says it can't check it:
open System Settings, "Privacy & Security", scroll down and choose "Open Anyway".

To build it, and to try it the way a new user would (without the camera or microphone):

    .venv/bin/python -m PyInstaller --noconfirm --distpath out/mac --workpath out/build build_app/mouse.spec
    .venv/bin/python build_app/make_test_project.py out/try/test.mouse
    cp samples/box.jpg samples/voice.wav out/try
    build_app/check_mac.sh out/mac/Mouse.app out/try out/mac-check

Without a camera, this shows whether pictures can go to OBS from this computer:

    .venv/bin/python -m mouse.cli --check-live 10

## The Windows app

Unzip `Mouse-Windows.zip` ("Extract All…") and open `Mouse.exe` in the `Mouse` folder. Keep
the whole folder together. Nothing has to be installed. The app is not signed, so Windows
may say "Windows protected your PC" the first time: choose "More info", then "Run anyway".
`mouse-cli.exe` in the same folder is the command line version.

It can only be built on Windows. GitHub does it when asked:

    gh workflow run windows.yml                            # only the app
    gh workflow run windows.yml -f tests=true -f app=false  # only the tests, without the ones that measure speed

The finished zip is under "Releases" in the GitHub repository, as a draft. To build it on
a Windows PC with Python 3.11 instead:

    pip install -r requirements-dev.txt
    python build_app/get_parts.py
    python -m PyInstaller --noconfirm --distpath out/dist --workpath out/build build_app/mouse.spec

## Make a talking object from the command line

    .venv/bin/python -m mouse.cli --photo samples/box.jpg --video me.mp4 --out out/talk.mov out/talk.webm out/talk.mp4

`me.mp4` is a video of you talking.

- `.mov` and `.webm` are transparent, `.mp4` has a flat green, blue or magenta
  background, and `.png` saves one picture (`--at 2.5` picks the time).

With `--audio voice.wav` instead of `--video`, the object gets a drawn face, as in older projects. These options are for that:

- For recordings not in English, add `--language hi` (or any other code).
- Rhubarb finds the mouth shapes, then Mouse checks each vowel against the sound and corrects clear mistakes.
- What Mouse is becoming, and the order of work, is in `SPEC.md`.
- Place the face with `--face-at 0.5,0.46` and `--face-size 1.3`.
- Add moods with `--moods 0:happy,4.5:sad`: each lasts until the next one.
  Moods: neutral, happy, sad, angry, surprised, calm, excited.
- `--blink`, `--brows` and `--bounce` go from 0 (none) to 100.
- `--seed 2` gives different random blinks and glances.
- See every option with `.venv/bin/python -m mouse.cli --help`.

Some video players show transparency as black. That is normal.

## Long recordings

Recordings over 75 seconds are split at quiet moments and worked on side by
side. Finished parts are saved, so a cancelled run carries on where it stopped.
Make a long test recording by repeating a short one (60 is minutes):

    .venv/bin/python tools/make_long_audio.py samples/voice.wav 60 out/hour.wav

Measured with one hour of speech, 1080p, on the development Mac (10 cores):

| Step | Time | Mouse's memory | Helper program's memory |
|---|---|---|---|
| Lip sync (English) | 17 min | up to 105 MB | up to 1.5 GB (nine at once) |

The memory figures are samples; cutting out a new photo briefly needs 9-10 GB.

One real hour of a talking person (drawn, every moment different) on a detailed object, 1080p, 30 pictures a second,
quality "Balanced", exported on the same Mac one after the other. The hard case never stops talking, moves fast and is
filmed with a grainy camera; the ordinary one has pauses and small movements.

| Kind | Hard: size | Bitrate | Time | Ordinary: size | Bitrate |
|---|---|---|---|---|---|
| Green screen MP4 | 2,484,722,510 bytes | 5.52 Mbit/s | 31 min | 2,661,787,821 bytes | 5.92 Mbit/s |
| Transparent WebM | 2,823,925,649 bytes | 6.28 Mbit/s | 85 min | 2,468,076,214 bytes | 5.48 Mbit/s |
| Video and mask, both files | 3,383,580,809 bytes | 7.52 Mbit/s | 30 min | 3,643,140,539 bytes | 8.10 Mbit/s |

- The size was guessed within 7%. The time was guessed within 30%.
- 4K, ten minutes of the hard case: MP4 0.90 GB, WebM 1.04 GB, video and mask 1.25 GB. That is 5.4, 6.3 and 7.5 GB for
  an hour, which was calculated and not exported.
- No picture was missing or at another moment, at the start, in the middle and at the end. In the ordinary hour the sound was
  0 ms off. The files were at most 8 ms longer than the recording.
- Memory during the ordinary hour did not grow: at most 0.3 GB for Mouse and 1 GB for FFmpeg.
- The same 30 seconds of the hard case need 729 MB as ProRes 4444, about 87 GB for an hour.

To repeat it (add `--calm` for the ordinary one, `--quality 2160` for 4K). Pictures beside ProRes: `tools/compare_formats.py`.

    .venv/bin/python tools/check_size.py 60 out/hour mp4 webm mask

Real face, with one hour of video (720p, uneven frame times, a drawn person): lips and sound were never
more than 27 ms apart, which is less than one picture (33 ms). Following the face took 5 minutes, the green
screen MP4 20 minutes, and memory stayed under 1.4 GB. To repeat it:

    .venv/bin/python tools/check_hour.py 60 out/hour

## Two hours live

Measured on a Mac with an M4, with a pretend camera (30 fps) and Syphon, but without OBS or a game:

- One reading a minute: 29.9-30.1 fps, except while the camera was unplugged. 2 pictures dropped, both in the first minute.
- 8-12 ms from camera picture to output, 13 ms at worst. The camera's own delay comes on top.
- Memory went down from 520 to 324 MB and did not grow in the last 80 minutes.
- The camera was "unplugged" once, for ten seconds. Mouse said so and carried on by itself.

To repeat it (120 is minutes): `.venv/bin/python tools/soak_live.py 120`

## Try the cut-out

    .venv/bin/python tools/compare_cutouts.py samples/*.jpg

The see-through pictures appear in `out/cutouts/`.

## Run the tests

    tools/run_tests.sh
