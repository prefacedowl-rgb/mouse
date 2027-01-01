#!/bin/sh
# Tries the packaged Mac app the way a new user would meet it: no Python or Homebrew, and a folder with foreign letters.
#     build_app/check_mac.sh out/dist/Mouse.app <folder with box.jpg, voice.wav, test.mouse> <folder for the results>
# It never turns on the camera or the microphone.
app=$1; samples=$2; results=$3; failed=0
check() { if [ "$2" = 0 ]; then echo "ok      $1"; else echo "FAILED  $1"; failed=1; fi; }
mkdir -p "$results"
place=$(mktemp -d)/"Test Můj हिन्दी ગુજરાતી"
mkdir -p "$place/data" "$place/cache"
cp -Rc "$app" "$place/Mouse.app" 2>/dev/null || cp -R "$app" "$place/Mouse.app"
cp "$samples/box.jpg" "$place/मेरा डिब्बा.jpg"; cp "$samples/voice.wav" "$place/hlas můj.wav"; cp "$samples/test.mouse" "$place/Krabička મારું.mouse"
inside="$place/Mouse.app/Contents"
tools="$inside/Frameworks/bin/macos"
clean() { env -i HOME="$place" TMPDIR="$place/cache" LANG=en_US.UTF-8 PATH=/usr/bin:/bin MOUSE_DATA="$place/data" MOUSE_CACHE="$place/cache" "$@"; }
seconds() { clean "$tools/ffprobe" -v error -show_entries format=duration -of csv=p=0 "$1"; }

echo "--- What is inside"
codesign --verify --deep --strict "$place/Mouse.app"; check "the app is whole and signed on this Mac" $?
for text in NSCameraUsageDescription NSMicrophoneUsageDescription; do
  /usr/libexec/PlistBuddy -c "Print $text" "$inside/Info.plist" >/dev/null 2>&1; check "$text is there" $?
done
for part in Frameworks/assets/models/birefnet-v2-dis5k.onnx Frameworks/assets/models/face_landmarker.task Frameworks/syphon/libs/Syphon.framework/Syphon Frameworks/licences/Syphon-LICENSE.txt; do
  [ -e "$inside/$part" ]; check "$part is there" $?
done
others=$(find "$inside" -type f \( -perm -u+x -o -name "*.so" -o -name "*.dylib" \) -print0 | xargs -0 file | grep "Mach-O" | grep -v "(for architecture" | grep -v arm64 | head -3)
[ -z "$others" ]; check "everything is made for Apple Silicon $others" $?
clean "$tools/ffmpeg" -hide_banner -L | grep -q "Lesser General Public"; check "FFmpeg's licence is LGPL" $?
encoders=$(clean "$tools/ffmpeg" -hide_banner -encoders)
for name in prores_ks libvpx-vp9 libopus pcm_s16le " aac " alac h264_videotoolbox; do echo "$encoders" | grep -q -- "$name"; check "FFmpeg has $name" $?; done

echo "--- Videos from the command line"
clean "$inside/MacOS/mouse-cli" --project "$place/Krabička મારું.mouse" --quality 720p --out "$place/वीडियो.mov" "$place/video ž.webm" "$place/વિડિઓ.mp4" "$place/obrázek.png" >"$results/cli.txt" 2>&1
check "exporting a project ended well" $?
! grep -q "lip sync failed" "$results/cli.txt"; check "the lip sync worked" $?
sound=$(seconds "$place/hlas můj.wav")
for file in "वीडियो.mov" "video ž.webm" "વિડિઓ.mp4"; do
  length=$(seconds "$place/$file")
  awk "BEGIN { d = ${length:-0} - $sound; exit !(d < 0.05 && d > -0.05) }"; check "$file is as long as the voice ($length s and $sound s)" $?
done
clean "$inside/MacOS/mouse-cli" --shrink "$place/वीडियो.mov" --out "$place/malé छोटा.webm" >"$results/small.txt" 2>&1
check "a large video becomes a small WebM" $?
clean "$inside/MacOS/mouse-cli" --shrink "$place/वीडियो.mov" --format mask --out "$place/malé छोटा.mp4" >>"$results/small.txt" 2>&1
check "a large video becomes a video and a mask" $?
[ -s "$place/malé छोटा_color.mp4" ] && [ -s "$place/malé छोटा_mask.mp4" ] && [ -s "$place/वीडियो.mov" ]; check "both files are there, and the original too" $?
cp "$samples/me.mp4" "$place/já मैं.mp4"
clean "$inside/MacOS/mouse-cli" --photo "$place/मेरा डिब्बा.jpg" --video "$place/já मैं.mp4" --quality 720p --out "$place/real.webm" "$results/real.png" >"$results/real.txt" 2>&1
check "a video of a person talks on a photo that was just cut out" $?
[ -s "$place/real.webm" ]; check "the video was made" $?
cp "$place/obrázek.png" "$results/picture.png"; cp "$place/video ž.webm" "$results/video.webm"

echo "--- Into OBS"
here=$(cd "$(dirname "$0")/.." && pwd)
"$here/.venv/bin/python" "$here/tests/syphon_receiver.py" 3 "$results/received.npz" & receiver=$!  # stands in for OBS
clean "$inside/MacOS/mouse-cli" --check-live 8 >"$results/live.txt" 2>&1; check "test pictures were sent: $(tail -n 1 "$results/live.txt")" $?
wait $receiver; check "another app received them" $?
"$here/.venv/bin/python" -c "
import sys, numpy as np
got = np.load(sys.argv[1]); a = got['last'][..., 3]
sys.exit(not (a[0, 0] == 0 and a[180, 320] == 255 and len(got['arrived']) > 60))" "$results/received.npz"; check "with real transparency, at full speed" $?

echo "--- The window"
(exec env -i HOME="$place" TMPDIR="$place/cache" LANG=en_US.UTF-8 PATH=/usr/bin:/bin MOUSE_DATA="$place/data" MOUSE_CACHE="$place/cache" \
  "$inside/MacOS/Mouse" "$place/Krabička મારું.mouse") >"$results/window.txt" 2>&1 &
window=$!
sleep 15
kill -0 $window 2>/dev/null; check "the window stays open" $?
others=$(lsof -p $window 2>/dev/null | awk '$4 == "txt" { $1=$2=$3=$4=$5=$6=$7=$8=""; print }' | sed 's/^ *//' | grep '\.dylib$\|\.so$' | grep -v "Mouse.app/\|^/usr/lib\|^/System\|^/Library/Apple" | head -3)
[ -z "$(lsof -a -p $window -i 2>/dev/null)" ]; check "the app has no connection to any network" $?
[ -z "$others" ]; check "every part comes from the app or from macOS $others" $?
ps -o rss= -p $window | awk '{ printf "Memory: %d MB\n", $1 / 1024 }'
kill $window 2>/dev/null
cat "$place"/data/logs/* >"$results/log.txt" 2>/dev/null
[ -z "$(find "$place/Library" -iname "*microsoft*" -o -iname "*onnx*" 2>/dev/null)" ]; check "no usage reports are kept anywhere" $?
! grep -iq "traceback" "$results/window.txt" "$results/log.txt"; check "nothing went wrong in the logs" $?
rm -rf "$(dirname "$place")"
exit $failed
