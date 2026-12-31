#!/bin/sh
# Builds the programs inside the Mac app from their official source code, for Apple Silicon and macOS 14 or newer.
#     build_app/build_mac_programs.sh [folder for the work]
# FFmpeg is built with LGPL parts only, so the app may be sold. Rhubarb is built because its own Mac download is for Intel.
# Needs Apple's command line tools and uv. Takes about 15 minutes and 3 GB. The app itself never downloads anything.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
work=${1:-"$root/out/mac-programs"}
mkdir -p "$work/dl" "$work/src" "$root/bin/macos"
cd "$work"
export MACOSX_DEPLOYMENT_TARGET=14.0
cores=$(sysctl -n hw.ncpu)

get() {  # file, checksum, address
  if ! echo "$2  dl/$1" | shasum -a 256 -c - >/dev/null 2>&1; then
    curl -fL --retry 5 -C - -o "dl/$1" "$3" || curl -fL --retry 5 -o "dl/$1" "$3"
    echo "$2  dl/$1" | shasum -a 256 -c -
  fi
}
get ffmpeg-9.1.tar.xz 1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433 https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz
get libvpx-1.17.0.tar.gz 1020f184046187baa2985dbde38e0691f49c44088bca7a1842b0236c6081dc0a https://github.com/webmproject/libvpx/archive/refs/tags/v1.17.0.tar.gz
get opus-1.6.1.tar.gz 6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1 https://downloads.xiph.org/releases/opus/opus-1.6.1.tar.gz
get rhubarb-1.14.0-src.tar.gz 45acd039782c26f563a331f59769a5be7e0f6f337d8ee99f0cfd8a10da40ccdf https://github.com/DanielSWolf/rhubarb-lip-sync/archive/refs/tags/v1.14.0.tar.gz
get boost_1_86_0.tar.bz2 1bed88e40401b2cb7a1f76d4bab499e352fa4d0c5f31c0dbae64e24d34d7513b https://archives.boost.io/release/1.86.0/source/boost_1_86_0.tar.bz2

[ -x tools/bin/cmake ] || { uv venv -q --python 3.11 tools; uv pip install -q --python tools/bin/python cmake==4.5.2 ninja==1.13.2 pkgconf==3.0.7.post0; }
PATH="$work/tools/bin:/usr/bin:/bin:/usr/sbin:/sbin"  # nothing from Homebrew may slip in
export PATH
for name in ffmpeg-9.1.tar.xz libvpx-1.17.0.tar.gz opus-1.6.1.tar.gz rhubarb-1.14.0-src.tar.gz; do
  folder=$(echo "$name" | sed -E 's/\.tar\..*//;s/^rhubarb-(.*)-src/rhubarb-lip-sync-\1/')
  [ -d "src/$folder" ] || tar -xf "dl/$name" -C src
done
[ -d src/boost_1_86_0 ] || tar -xjf dl/boost_1_86_0.tar.bz2 -C src boost_1_86_0/boost boost_1_86_0/LICENSE_1_0.txt

if [ ! -f made/lib/libopus.a ]; then
  (cd src/opus-1.6.1 && ./configure --prefix="$work/made" --disable-shared --disable-doc --disable-extra-programs >"$work/opus.log" && make -j"$cores" install >>"$work/opus.log" 2>&1)
fi
if [ ! -f made/lib/libvpx.a ]; then
  mkdir -p vpx
  (cd vpx && ../src/libvpx-1.17.0/configure --prefix="$work/made" --target=arm64-darwin23-gcc --disable-examples --disable-tools --disable-docs \
    --disable-unit-tests --enable-vp9-highbitdepth --enable-pic >"$work/vpx.log" && make -j"$cores" install >>"$work/vpx.log" 2>&1)
fi
if [ ! -f ffmpeg/ffmpeg ]; then
  mkdir -p ffmpeg
  (cd ffmpeg && PKG_CONFIG_PATH="$work/made/lib/pkgconfig" ../src/ffmpeg-9.1/configure --prefix="$work/made" --disable-autodetect --disable-network \
    --disable-doc --disable-debug --disable-ffplay --enable-zlib --enable-bzlib --enable-videotoolbox --enable-audiotoolbox --enable-libopus --enable-libvpx \
    --pkg-config-flags=--static >"$work/ffmpeg.log" && make -j"$cores" >>"$work/ffmpeg.log" 2>&1)
fi
grep -q '^License: LGPL' ffmpeg.log || { echo "This FFmpeg is not LGPL." >&2; exit 1; }
if [ ! -f rhubarb/rhubarb/rhubarb ]; then
  cmake -G Ninja -S src/rhubarb-lip-sync-1.14.0 -B rhubarb -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
    -DBoost_INCLUDE_DIR="$work/src/boost_1_86_0" -DBoost_NO_BOOST_CMAKE=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5 >rhubarb.log 2>&1
  cmake --build rhubarb --target rhubarb >>rhubarb.log 2>&1
fi

target="$root/bin/macos"
for file in ffmpeg/ffmpeg ffmpeg/ffprobe rhubarb/rhubarb/rhubarb; do
  strip -x -o "$target/$(basename $file).new" "$file"
  chmod 755 "$target/$(basename $file).new"
  codesign -s - -f "$target/$(basename $file).new"
  mv "$target/$(basename $file).new" "$target/$(basename $file)"
done
cp src/ffmpeg-9.1/COPYING.LGPLv2.1 "$target/FFmpeg-LICENSE.txt"
cp src/opus-1.6.1/COPYING "$target/Opus-LICENSE.txt"
cp src/libvpx-1.17.0/LICENSE "$target/libvpx-LICENSE.txt"
cp src/boost_1_86_0/LICENSE_1_0.txt "$target/Boost-LICENSE.txt"
sed -n '/^configuration/,$p;/^License/p' ffmpeg.log | head -3 >"$target/FFmpeg-build.txt"
file "$target/ffmpeg" "$target/ffprobe" "$target/rhubarb"
otool -L "$target/ffmpeg" "$target/rhubarb" | grep -v '/usr/lib/\|/System/' || true
