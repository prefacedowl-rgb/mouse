# Third-party software in Mouse

## Programs and models

| What | Version | Licence | Source | SHA-256 |
|---|---|---|---|---|
| Rhubarb Lip Sync (Mac, Intel) | 1.14.0 | MIT; its parts are MIT, BSD or similar (full text: `bin/macos/LICENSE.md`) | [GitHub release](https://github.com/DanielSWolf/rhubarb-lip-sync/releases/tag/v1.14.0) | zip `f991deacac6c973a14a4431a16a58b842f436531e120cfaea142c87c0d3ab4c5` |
| Rhubarb Lip Sync (Windows) | 1.14.0 | the same; full text: `bin/windows/Rhubarb-LICENSE.md` | [GitHub release](https://github.com/DanielSWolf/rhubarb-lip-sync/releases/tag/v1.14.0) | zip `62fa416a8d5e382a3828ee4bef358ce520d0b4cabdeaea75a7ac266d098d1fe3` |
| FFmpeg (Windows) | 9.1, commit `b19b76de55`, shared build of 2026-11-30 | **LGPL 3.0 or later** (full text: `bin/windows/FFmpeg-LICENSE.txt`) | [BtbN](https://github.com/BtbN/FFmpeg-Builds/releases/tag/autobuild-2026-11-30-12-45), linked from [ffmpeg.org](https://ffmpeg.org/download.html). Source code: [FFmpeg](https://github.com/FFmpeg/FFmpeg/commit/b19b76de55), [build scripts](https://github.com/BtbN/FFmpeg-Builds) | zip `6a8af335105d39a89a4314b03d913e5e2d37a54301ba3c88e9d4a02b04fdced7` |
| **BiRefNet V2** (`birefnet-v2-dis5k.onnx`), finds the object in photos | V2-DIS5K, float32 | MIT (`licences/BiRefNet-V2-LICENSE.txt`), and the **DINOv3 License** for the part made by Meta (`licences/DINOv3-LICENSE.md`) | [author's Hugging Face page](https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K), file `onnx/model.onnx` | `7d0e39e5daf93491f0266424908e6abd9ae1871bca5780459d347e2bea69576a` |
| BiRefNet lite (`birefnet-lite.onnx`): comparison only, no longer used by the app | general, swin_v1_tiny, epoch 232 | MIT | [rembg release v0.0.0](https://github.com/danielgatis/rembg/releases/tag/v0.0.0), from [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | `5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333` |
| IS-Net general use (`isnet-general-use.onnx`): comparison only, not used by the app | n/a | Code: Apache-2.0. Weights: no separate licence found | [rembg release v0.0.0](https://github.com/danielgatis/rembg/releases/tag/v0.0.0), from [DIS](https://github.com/xuebinqin/DIS) | `60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a` |
| FFmpeg (Mac) | 9.1 (Homebrew), development only | **GPL** build. Not to be shipped; the Mac app needs an LGPL build | already on the development Mac | n/a |

## Fonts

Both are from Google Fonts, commit `d50d12f162efc7bde4ce60f64b03949c56c9f317`. The SIL Open Font
License 1.1 allows including them in an app you sell. The fonts can't be sold on their own.

| Font | Source | Licence | SHA-256 |
|---|---|---|---|
| Atkinson Hyperlegible Next | [google/fonts](https://github.com/google/fonts/tree/main/ofl/atkinsonhyperlegiblenext) | OFL 1.1 (`assets/fonts/AtkinsonHyperlegibleNext-OFL.txt`) | `5a455d1cfa099b601ab70751bb9673e8fe1854dc4500c80e1a220d0d75e31745` |
| DynaPuff | [google/fonts](https://github.com/google/fonts/tree/main/ofl/dynapuff) | OFL 1.1 (`assets/fonts/DynaPuff-OFL.txt`) | `c3752fc6dd8aaa46a88637f061a9a4e6ab44c02c5f0afd65528b91ae8ff6f948` |

## Python packages

| Package | Licence |
|---|---|
| PySide6, including the FFmpeg inside Qt Multimedia (LGPL-2.1 or later), used to play recordings. Full texts: `licences/LGPL-3.0.txt`, `GPL-3.0.txt` (LGPL 3.0 refers to it) and `LGPL-2.1.txt` | LGPL-3.0 (or GPL) |
| skia-python, soundfile, NumPy, SciPy | BSD-style |
| OpenCV | Apache-2.0 |
| ONNX Runtime, pytest | MIT |
| Pillow | MIT-CMU |
| PyInstaller (build tool) | GPL-2.0 with an exception that allows selling apps built with it |

The full licence texts of the other packages are copied into the app when it is built.

## Before selling the app

- **BiRefNet training photos.** The weights are MIT and the author states in
  writing that commercial use is allowed. Some training photo sets (such as
  DIS5K) are for non-commercial use only. The author argues this does not bind
  people who use the weights, and says that is not legal advice. Ask a lawyer.
- **DINOv3 (Meta), inside BiRefNet V2.** Selling is allowed, with conditions.
  The licence text must come with the app, and your own terms must pass it on.
  It forbids military, weapons, nuclear and spying uses, and breaking trade
  sanctions. You must protect Meta if someone makes a claim because of your use.
  Show it to the same lawyer.
- **PySide6 (LGPL).** Selling is allowed, but users must be able to replace the
  Qt files, and the licence text must come with the app.
- **FFmpeg.** The Windows app has an LGPL build. Its files stay separate, so users can
  replace them. If you sell the app, keep a copy of FFmpeg's source code for that exact
  version, and offer it next to the download. H.264 and AAC may also need patent licences in
  some countries.
