# Tests only you can do

These need your face, OBS, a game or a Windows PC, so they have not been done yet. If something
looks wrong, note the test and what you saw. A screen recording helps.

To open Mouse on the Mac, open `out/mac/Mouse.app`, or run this in the project folder:

```bash
.venv/bin/python -m mouse
```

## 1. Your real face (10 minutes)

1. On Home, press "Go Live". Under Object, press "Add a photo or 3D model…".
2. Choose your camera and press "Start". macOS asks for the camera the first time: allow it.
3. Say "pa pa pa", "ma ma ma" and "ba ba ba". The lips must close every time.
4. Turn your head, blink, raise your eyebrows and laugh. The face must stay on the object, with no
   ears and no hard edge.
5. Repeat step 3 with glasses, with less light, and with people who have a beard or a darker or
   lighter skin. It should work, or Mouse should say what to do.

## 2. A video of yourself (15 minutes)

1. Film yourself talking for a minute or longer with a phone.
2. In Mouse, add an object photo, choose this video, and export a green screen MP4.
3. Look at the lips and listen at the start, middle and end.

4. Import the video into the editing app you use, and remove the colour. In CapCut: Video, Remove BG, Chroma key (names can
   differ between versions). If you use Premiere Pro, also try "Premiere Pro" on the export screen, which makes two files.

## 3. OBS on the Mac (10 minutes)

1. Start Go Live in Mouse, and keep "OBS, through Syphon (transparent)" on.
2. In OBS, under Sources, press + and choose "Syphon Client". Choose "Mouse" as the source and switch on
   "Allow Transparency".
3. Put a white, then a black, then a colourful picture under it. There must be no green, black or white edge.
4. If the picture stays empty, choose OpenGL as the renderer in OBS under Settings, Advanced, and restart OBS.
5. In Mouse, press "Sync test" and follow it. Type its number into OBS, record 30 seconds in OBS,
   and check that lips and voice match.

## 4. The Mouth Set (10 minutes)

1. In Go Live, choose "Only my voice" and press "Your Mouth Set". Follow the guided minute.
2. Start and talk. The lips are a guess here, and a moment late. The camera is always better.

## 5. Windows and a game (45 minutes)

Use the download from 1 January 2027 or later. Older ones lack the real face, Go Live and many fixes.
It is under [Releases](https://github.com/prefacedowl-rgb/mouse/releases), as a draft: sign in to GitHub to see it.

1. Delete the old `Mouse` folder. Unzip the new one ("Extract All…"), open `Mouse.exe`, and do tests 1 and 2.
   If Windows says "Windows protected your PC", choose "More info", then "Run anyway".
2. Press "Setup guide" in Go Live and follow the steps for the Spout2 plugin. "Composite mode" must be
   "Premultiplied Alpha". Check the edges as in test 3.
3. Start your game and note its fps without Mouse. Start Go Live and note it again in the same place. The loss
   should be under 5%. If it is more, choose the quality "Light" and 30 pictures a second.
4. Press "Hotkeys", switch them on, and try them inside the game.
5. Stream or record for two hours. The fps shown in Mouse and its memory in Task Manager should stay steady.
