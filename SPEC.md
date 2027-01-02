# Mouse: specification

Mouse makes any object talk. It is an offline desktop app for Windows and Mac.
The newest decisions win. This version includes the update "real face, correct lip sync, live streaming".

## Rules that always apply

- Everything runs on this computer: no accounts, paid services, tracking or internet use inside the app.
  ONNX Runtime stays at 1.28: newer official versions send usage reports. A test looks for that code.
- `design/` is final for layout, colours, fonts, spacing and wording. New screens follow it.
- No fake buttons or placeholder results. If something can't be done, say so and suggest an alternative.
- Ask before any download, and before creating or pushing a repository. Record source, version and checksum.
- List every licence in `THIRD_PARTY_LICENSES.md`. Don't use BRIA RMBG weights. Prefer an LGPL FFmpeg.
- `core`, `audio`, `lipsync`, `animation`, `render` and `export` never import `ui`. Preview and export share one renderer.
- Pass program arguments as lists, never through a shell. Check project files when opening them. Never show a raw traceback.
- Hindi, Gujarati and Czech file names work. The window never freezes.
- One step at a time: tests, README, git commit, then go on with the next (decided on 2026-12-31).
- `reference/` is only for judging the look. Nothing from it goes into the app.

## The look

- A real person's eyes, nose and mouth on the object, moving as they do. This is the only style for new projects.
- Small soft patches that fade into the object, colour matched to it, without colour stains. Lips, teeth and eyes stay natural.
- The face lies on the object's surface, turns with it, is always clipped to it, and fades where it turns away.
- Parts: eyes, nose (on/off and strength, on by default) and lips. **No ears and no separate cartoon eyebrows.**
- Things in the photo, like headphones, belong to the object and stay.
- Older projects still open, without ears.

## Three ways to drive the face

All give the renderer the same data: face patches, head position, expression values and a timestamp.

- **Live camera:** for streaming. Always the newest frame, never a queue.
- **Video file:** a recording of the person talking, with its own sound. Recommended for exported videos. Uses the file's real timestamps.
- **Audio only:** uses a Mouth Set recorded on this computer.

Tracking: Google's Face Landmarker model, bundled, one face, with the head's position. The model runs in ONNX Runtime: Google's own
MediaPipe program sends usage reports to Google and can't be told not to, so it is not used. Patches are straightened with
the face mesh. Head and patch positions use a One Euro filter; the picture inside the mouth is never smoothed or delayed.
Landmarks are only used with the frame they came from. A lost face holds, eases to the centre, and returns smoothly.
Controls: camera, resolution, 30/60 fps, mirror, brightness, colour match, edge softness, patch sizes, movement strength,
"Set my neutral position".

## Lip sync

- Frame time is always frame / fps. The mouth is never corrected with a hidden delay. A slider in milliseconds (default 0) is for fine-tuning only.
- Rhubarb's timing and closed lips are kept, and its vowels are checked against the sound (`mouse/lipsync/vowels.py`).
- Mouth Set: a guided one-minute recording of real mouth shapes, eyes and nose. Each shape can be replayed, recorded again and deleted.
  Shapes change by warping landmarks, not cross-fading. M, B and P close fully; F and V touch the lip. Quiet speech opens the mouth less.
- An optional English script improves accuracy.
- Live without a camera: shapes from short pieces of sound, with a clear note that a camera is better.

## Movement

- A photo becomes a gently curved surface that leans and turns up to about 20 to 25 degrees, easing into the limit.
- 3D mode (last): import a `.glb` model and place the face once.

## Renderer and exports

- One GPU renderer (moderngl) for preview, OBS and files, with true transparency.
- Green screen MP4 (H.264, chosen at first), transparent WebM (VP9), MP4 with a mask, transparent HEVC MOV on Macs that can, PNG, and
  ProRes 4444 under "Advanced".
- One hour is always planned to stay under 10 GB: never more than 90% of the limit, and never more than 20 Mbit/s for everything together.
- Encoders aim for a quality and have a ladder of six steps. Eight sections of exactly one keyframe group (2 seconds), one of them the busiest, are
  encoded first. If they would not fit, the next lower step is tried. This gives the size, the time and the settings (`mouse/export/plan.py`).
- Apple's encoder gets no bitrate cap: with one it aims much too low and the first seconds look bad. VP9's cap counts for the colours and
  the transparency separately, so the budget is divided by what each needed.
- The length, resolution and 30 pictures a second never change by themselves, and FFmpeg's `-fs` is never used.
- MP4s are written in pieces (`frag_keyframe+delay_moov`) and put together at the end without encoding again. HEVC with transparency is not: that loses it.

## Live streaming

- "Go Live" on Home: preview, camera, microphone, object, output, Start/Stop, fps, delay, dropped frames, "Hide camera preview".
- Outputs: Spout2 (Windows) and Syphon (Mac) with transparency, both named "Mouse"; and a plain "Mouse Output" window on green, blue or magenta.
- A setup guide, a sync test that gives the number for OBS, quality modes, and global hotkeys that are off by default.
- Never install OBS plugins, change OBS settings, or touch games.
- Targets, to be measured and never just claimed: 30 fps (60 optional), under 80 ms from camera frame to output, under 5% game fps loss, hours without growing memory.

## Privacy

- Camera and microphone start only when asked, with a clear sign. Live video is never saved unless Record is pressed.

## Order of work

| Step | What | State |
|---|---|---|
| 1 | Find and fix the lip sync bug | Done |
| 2 | Real-face prototype window, beside a reference frame | Done, not yet compared: `reference/look.mkv` is missing |
| 3 | OBS output, measured | Mac measured without OBS itself; Spout accepts pictures on Windows, speed not yet measured |
| 4 | Go Live screen, guide, sync test, hotkeys, quality modes | Done |
| 5 | Video file mode and export; ears removed everywhere | Done, tested with drawn faces; a real recording not yet tried |
| 6 | Mouth Set and audio-only mode, also live | Done, tested with a drawn person and computer voices; a real person not yet tried |
| 7 | Mac version, with Syphon | Done: `Mouse.app` for Apple Silicon, tried without camera and microphone. Not signed by Apple |
| 8 | Optional `.glb` objects | Done, tested with a mug made for the tests |
| 9 | Full tests, packaging, licences | Done, except the tests in `TRY_IT.md`, which need a person or a real PC |
| 10 | One hour under 10 GB: small formats, size limit, estimates, making a video smaller | Done: real hours of 2.5 to 3.6 GB at 1080p (README). 4K measured for ten minutes. Encoders of NVIDIA, Intel and AMD cards not yet tried |

## Tests that must pass at the end

- Mouth opens within one frame of the sound at the start, middle and end of 60 minutes.
- Video file mode stays within one frame throughout, also with variable frame rates.
- "Pa pa pa" and "ma ma ma" visibly close the lips every time.
- No ears anywhere. The face never appears outside the object.
- True transparency in OBS, with no coloured edge.
- Two hours live with steady fps and memory.
- A real hour at 1080p is under 10 GB as MP4, as WebM and as video with mask (both files together), guessed within 15% (`tools/check_size.py`).
- Glasses, beards, all skin tones and dim light work, or give a helpful message.
- All earlier tests pass.
