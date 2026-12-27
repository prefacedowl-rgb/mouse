# Mouse

A desktop app for Windows and Mac that makes any object talk.

## Where things are

| Step | State |
|---|---|
| Cut out the object (BiRefNet lite) | Done |
| Transparent video from the command line, with lip sync (includes M1) | Done |
| M2: blinks, glances, eyebrows, ears, moods | Done |
| M3: long recordings (splitting, one-hour tests) | In progress |
| App window, Cut Out screen, Face Editor, timeline, export screens | Not started |

## Set up (Mac)

    uv venv --python 3.11 .venv
    uv pip install -r requirements-dev.txt

Rhubarb goes in `bin/macos/` and the models in `assets/models/`. They are too
large for git; `THIRD_PARTY_LICENSES.md` lists where they came from.

## Make a talking object

    .venv/bin/python -m mouse.cli --photo samples/box.jpg --audio samples/voice.wav --out out/talk.mov out/talk.webm out/talk.mp4

- `.mov` and `.webm` are transparent, `.mp4` has a flat green, blue or magenta
  background, and `.png` saves one picture (`--at 2.5` picks the time).
- For recordings not in English, add `--language hi` (or any other code).
- Place the face with `--face-at 0.5,0.46` and `--face-size 1.3`.
- Add moods with `--moods 0:happy,4.5:sad`: each lasts until the next one.
  Moods: neutral, happy, sad, angry, surprised, calm, excited.
- `--blink`, `--brows`, `--ears` and `--bounce` go from 0 (none) to 100.
- `--seed 2` gives different random blinks and glances.
- See every option with `.venv/bin/python -m mouse.cli --help`.

Some video players show transparency as black. That is normal.

## Try the cut-out

    .venv/bin/python tools/compare_cutouts.py samples/*.jpg

The see-through pictures appear in `out/cutouts/`.

## Run the tests

    .venv/bin/python -m pytest
