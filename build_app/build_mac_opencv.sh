#!/bin/sh
# Makes OpenCV for the Mac app from its official source, with only what Mouse uses.
#     build_app/build_mac_opencv.sh <work folder>
# The ready-made package for the Mac brings x264, x265 and other GPL libraries along, which would put their conditions
# on all of Mouse. This one has none of them, and is much smaller. It needs uv and Apple's command line tools.
set -e
work=$1; here=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$work/dl" "$work/src" "$work/made"
[ -n "$work" ] || { echo "Give a work folder."; exit 1; }
version=4.14.0.94
sum=4afa2ea1214453648be88259f035712454faa9039b686de7753569ba8eec1577
url=https://files.pythonhosted.org/packages/67/8a/51ff1c6287be0b6cd3070cf095875da4ff7d6eda38507e6ada5608786a78/opencv_python_headless-$version.tar.gz
[ -f "$work/dl/cv.tar.gz" ] || curl -fsSL -o "$work/dl/cv.tar.gz" "$url"
echo "$sum  $work/dl/cv.tar.gz" | shasum -a 256 -c
[ -f "$work/src/setup.py" ] || tar -xzf "$work/dl/cv.tar.gz" -C "$work/src" --strip-components 1
off=""
for name in FFMPEG GSTREAMER 1394 OPENCL OPENEXR AVIF JPEGXL TIFF OPENJPEG JASPER PROTOBUF QUIRC ITT EIGEN VTK KLEIDICV ADE OBSENSOR IMGCODEC_GIF; do off="$off -DWITH_$name=OFF"; done
for name in dnn gapi ml stitching video highgui photo features2d_test ts java python2 apps perf_tests tests docs examples; do off="$off -DBUILD_opencv_$name=OFF"; done
export CMAKE_ARGS="$off -DWITH_AVFOUNDATION=ON -DBUILD_ZLIB=ON -DBUILD_PNG=ON -DBUILD_JPEG=ON -DBUILD_WEBP=ON -DCMAKE_IGNORE_PREFIX_PATH=/opt/homebrew;/usr/local -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0"
export MACOSX_DEPLOYMENT_TARGET=14.0 ENABLE_HEADLESS=1 CMAKE_BUILD_PARALLEL_LEVEL=8 PATH="$HOME/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
echo "scikit-build==0.18.1" >"$work/tools.txt"  # newer ones can't read this setup.py
uv build --wheel --build-constraints "$work/tools.txt" --python "$here/.venv/bin/python" --out-dir "$work/made" "$work/src" >"$work/cv.log" 2>&1 || { tail -30 "$work/cv.log"; exit 1; }
wheel=$(ls "$work"/made/*.whl)
uv pip install --python "$here/.venv/bin/python" --reinstall --no-deps "$wheel"
packages=$(ls -d "$here"/.venv/lib/python3.*/site-packages/cv2)
if ls "$packages"/.dylibs >/dev/null 2>&1; then echo "It still brings other libraries along."; exit 1; fi
others=$(otool -L "$packages"/*.so | grep -v "/System/\|/usr/lib/\|:$" || true)
[ -z "$others" ] || { echo "It needs $others"; exit 1; }
echo "OpenCV $version is ready, without any other library."
