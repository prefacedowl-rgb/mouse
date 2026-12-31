# How PyInstaller packs the app. Windows: one folder with Mouse.exe, mouse-cli.exe and everything they need. Mac: Mouse.app.
#     python -m PyInstaller --noconfirm --distpath out/dist --workpath out/build build_app/mouse.spec
import re
import shutil
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT))
from mouse import __version__  # noqa: E402

MAC = sys.platform == "darwin"
icon = Path(workpath) / ("mouse.icns" if MAC else "mouse.ico")
icon.parent.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, str(ROOT / "build_app" / "make_icon.py"), str(icon)], check=True)

version = None
if not MAC:
    from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct,
                                                     VSVersionInfo)

    number = (*map(int, __version__.split(".")), 0)
    about = {"FileDescription": "Mouse", "ProductName": "Mouse", "FileVersion": __version__, "ProductVersion": __version__}
    version = VSVersionInfo(FixedFileInfo(filevers=number, prodvers=number), [
        StringFileInfo([StringTable("040904B0", [StringStruct(key, value) for key, value in about.items()])]),
        VarFileInfo([VarStruct("Translation", [1033, 1200])])])

# PySide6 (LGPL) brings no text of its own; it is in licences/.
PACKAGES = ["numpy", "scipy", "soundfile", "cffi", "pillow", "opencv-python-headless", "skia-python", "onnxruntime", "moderngl", "glcontext", "pyinstaller"]
# Into OBS. SpoutGL and Syphon bring no text that can be found this way; theirs are in licences/.
PACKAGES += ["pyobjc-core", "pyobjc-framework-cocoa", "pyobjc-framework-metal"] if MAC else []
UNUSED = ["tkinter", "pytest", "IPython", "matplotlib", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtPdf", "PySide6.QtVirtualKeyboard"]
# Parts of Qt and OpenCV that Mouse never uses. OpenCV's own FFmpeg is only for videos, which Mouse makes in another way.
SENDER = "syphon" if MAC else "SpoutGL"
NOT_NEEDED = ("opencv_videoio_ffmpeg", "opengl32sw", "Qt6Quick", "Qt6Qml", "Qt6Pdf", "Qt6VirtualKeyboard")


def analyse(script):
    found = Analysis([str(ROOT / "build_app" / script)], pathex=[str(ROOT)], excludes=UNUSED, hiddenimports=[SENDER, "glcontext"],
                     binaries=[] if MAC else collect_dynamic_libs(SENDER), noarchive=False)
    found.binaries = [item for item in found.binaries if not Path(item[0]).name.startswith(NOT_NEEDED)]
    found.datas = [item for item in found.datas if "translations" not in Path(item[0]).parts]
    return found


def python_licence():
    base = Path(sys.base_prefix)
    places = [base / "LICENSE.txt", base / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "LICENSE.txt"]
    return next(place for place in places if place.is_file())


def licence_texts():
    """The licence of Python and of every package inside, as they ask for."""
    found = [("licences/packages/Python/LICENSE.txt", str(python_licence()), "DATA")]
    for package in PACKAGES:
        for file in distribution(package).files:
            if re.match(r"(licen[sc]e|copying|thirdpartynotices)", file.name, re.IGNORECASE) and file.suffix.lower() in {"", ".txt", ".md", ".apache", ".bsd"}:
                found.append(("licences/packages/" + package + "/" + str(file).replace("..", "").replace("\\", "/"), str(file.locate()), "DATA"))
    kept = [file.name.lower() for file in (ROOT / "licences").iterdir()]  # texts that a package itself forgot to bring
    missing = [package for package in PACKAGES if not any(f"/{package}/" in name for name, *_ in found) and f"{package}-license.txt".lower() not in kept]
    if missing:
        raise SystemExit(f"No licence text was found for {', '.join(missing)}.")
    return found


app, cli = analyse("start_app.py"), analyse("start_cli.py")
# Libraries whose licence (GPL) would then count for all of Mouse, and the part of newer ONNX Runtimes that reports to Microsoft.
BANNED = re.compile(r"x26[45]|xvid|rubberband|vidstab|postproc|libcurl", re.IGNORECASE)
for name, path, _ in [*app.binaries, *cli.binaries]:
    if BANNED.search(Path(name).name):
        raise SystemExit(f"{name} must not be in the app. On a Mac, run build_app/build_mac_opencv.sh first.")
    if "onnxruntime" in Path(name).name and b"cpp-client-telemetry" in Path(path).read_bytes():
        raise SystemExit("This ONNX Runtime sends usage reports. Install the version in requirements.txt.")
app_exe = EXE(PYZ(app.pure), app.scripts, exclude_binaries=True, name="Mouse", console=False, icon=str(icon), version=version, upx=False)
cli_exe = EXE(PYZ(cli.pure), cli.scripts, exclude_binaries=True, name="mouse-cli", console=True, icon=str(icon), version=version, upx=False)
MODELS = ("birefnet-v2-dis5k.onnx", "face_landmarker.task")
files = [("THIRD_PARTY_LICENSES.md", str(ROOT / "THIRD_PARTY_LICENSES.md"), "DATA")]
files += [(f"assets/models/{name}", str(ROOT / "assets/models" / name), "DATA") for name in MODELS]
files += licence_texts()
PROGRAMS = "bin/macos" if MAC else "bin/windows"
folders = [Tree(str(ROOT / name), prefix=name, typecode="DATA") for name in ("assets/face_sets", "assets/fonts", PROGRAMS, "licences")]
folder = COLLECT(app_exe, cli_exe, app.binaries, app.datas, cli.binaries, cli.datas, files, *folders, name="Mouse", upx=False)
if MAC:
    bundle = BUNDLE(folder, name="Mouse.app", icon=str(icon), version=__version__, bundle_identifier="app.mouse.talkingobjects", info_plist={
        "CFBundleDisplayName": "Mouse",
        "LSMinimumSystemVersion": "14.0",
        "LSApplicationCategoryType": "public.app-category.video",
        "NSHighResolutionCapable": True,
        "NSCameraUsageDescription": "Mouse puts your own eyes, nose and lips on the object. The pictures stay on this Mac.",
        "NSMicrophoneUsageDescription": "Mouse records your voice for the talking object. The sound stays on this Mac.",
        "CFBundleDocumentTypes": [{"CFBundleTypeName": "Mouse project", "CFBundleTypeExtensions": ["mouse"], "CFBundleTypeRole": "Editor"}],
    })
    # The Syphon package holds copies where a framework needs links, and macOS refuses to sign that. So its proper shape is made here.
    import syphon

    made = Path(bundle.name)
    inside = made / "Contents" / "Frameworks" / "syphon" / "libs" / "Syphon.framework"
    source = Path(syphon.__file__).parent / "libs" / "Syphon.framework"
    shutil.copytree(source / "Versions" / "A", inside / "Versions" / "A")
    (inside / "Versions" / "Current").symlink_to("A")
    for name in ("Headers", "Modules", "Resources", "Syphon"):
        (inside / name).symlink_to(f"Versions/Current/{name}")
    for part in (inside, made):
        subprocess.run(["/usr/bin/codesign", "--force", "--deep", "--sign", "-", str(part)], check=True)
    shutil.rmtree(folder.name)  # the same files again, without being an app
