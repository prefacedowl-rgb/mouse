# Third-party software in Mouse

## Programs and models

| What | Version | Licence | Source | SHA-256 |
|---|---|---|---|---|
| Rhubarb Lip Sync (Mac, Intel) | 1.14.0 | MIT; its parts are MIT, BSD or similar (full text: `bin/macos/LICENSE.md`) | [GitHub release](https://github.com/DanielSWolf/rhubarb-lip-sync/releases/tag/v1.14.0) | zip `f991deacac6c973a14a4431a16a58b842f436531e120cfaea142c87c0d3ab4c5` |
| BiRefNet lite (`birefnet-lite.onnx`) | general, swin_v1_tiny, epoch 232 | MIT | [rembg release v0.0.0](https://github.com/danielgatis/rembg/releases/tag/v0.0.0), from [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | `5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333` |
| IS-Net general use (`isnet-general-use.onnx`): comparison only, not used by the app | n/a | Code: Apache-2.0. Weights: no separate licence found | [rembg release v0.0.0](https://github.com/danielgatis/rembg/releases/tag/v0.0.0), from [DIS](https://github.com/xuebinqin/DIS) | `60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a` |
| FFmpeg | 9.1 (Homebrew), development only | **GPL** build. Not to be shipped; the app needs an LGPL build | already on the development Mac | n/a |

## Python packages

| Package | Licence |
|---|---|
| PySide6 | LGPL-3.0 (or GPL) |
| skia-python, soundfile, NumPy, SciPy | BSD-style |
| OpenCV | Apache-2.0 |
| ONNX Runtime, pytest | MIT |
| Pillow | MIT-CMU |
| PyInstaller (build tool) | GPL-2.0 with an exception that allows selling apps built with it |

## Before selling the app

- **BiRefNet training photos.** The weights are MIT and the author states in
  writing that commercial use is allowed. Some training photo sets (such as
  DIS5K) are for non-commercial use only. The author argues this does not bind
  people who use the weights, and says that is not legal advice. Ask a lawyer.
- **PySide6 (LGPL).** Selling is allowed, but users must be able to replace the
  Qt files, and the licence text must come with the app.
- **FFmpeg.** Ship an LGPL build. H.264 and AAC may also need patent licences in
  some countries.
