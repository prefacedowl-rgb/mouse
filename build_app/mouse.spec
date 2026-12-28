# How PyInstaller packs the Windows app: one folder with Mouse.exe, mouse-cli.exe and everything they need.
#     python -m PyInstaller --noconfirm --distpath out/dist --workpath out/build build_app/mouse.spec
import re
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

from PyInstaller.utils.win32.versioninfo import FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT))
from mouse import __version__  # noqa: E402

icon = Path(workpath) / "mouse.ico"
icon.parent.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, str(ROOT / "build_app" / "make_icon.py"), str(icon)], check=True)

number = (*map(int, __version__.split(".")), 0)
about = {"FileDescription": "Mouse", "ProductName": "Mouse", "FileVersion": __version__, "ProductVersion": __version__}
version = VSVersionInfo(FixedFileInfo(filevers=number, prodvers=number), [
    StringFileInfo([StringTable("040904B0", [StringStruct(key, value) for key, value in about.items()])]),
    VarFileInfo([VarStruct("Translation", [1033, 1200])])])

# PySide6 (LGPL) brings no text of its own; it is in licences/.
PACKAGES = ["numpy", "scipy", "soundfile", "cffi", "pillow", "opencv-python-headless", "skia-python", "onnxruntime", "pyinstaller"]
UNUSED = ["tkinter", "pytest", "IPython", "matplotlib", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtPdf", "PySide6.QtVirtualKeyboard"]
# Parts of Qt and OpenCV that Mouse never uses. OpenCV's own FFmpeg is only for videos, which Mouse makes in another way.
NOT_NEEDED = ("opencv_videoio_ffmpeg", "opengl32sw", "Qt6Quick", "Qt6Qml", "Qt6Pdf", "Qt6VirtualKeyboard")


def analyse(script):
    found = Analysis([str(ROOT / "build_app" / script)], pathex=[str(ROOT)], excludes=UNUSED, noarchive=False)
    found.binaries = [item for item in found.binaries if not Path(item[0]).name.startswith(NOT_NEEDED)]
    found.datas = [item for item in found.datas if "translations" not in Path(item[0]).parts]
    return found


def licence_texts():
    """The licence of Python and of every package inside, as they ask for."""
    found = [("licences/packages/Python/LICENSE.txt", str(Path(sys.base_prefix) / "LICENSE.txt"), "DATA")]
    for package in PACKAGES:
        for file in distribution(package).files:
            if re.match(r"(licen[sc]e|copying|thirdpartynotices)", file.name, re.IGNORECASE) and file.suffix.lower() in {"", ".txt", ".md", ".apache", ".bsd"}:
                found.append(("licences/packages/" + package + "/" + str(file).replace("..", "").replace("\\", "/"), str(file.locate()), "DATA"))
    missing = [package for package in PACKAGES if not any(f"/{package}/" in name for name, *_ in found)]
    if missing:
        raise SystemExit(f"No licence text was found for {', '.join(missing)}.")
    return found


app, cli = analyse("start_app.py"), analyse("start_cli.py")
app_exe = EXE(PYZ(app.pure), app.scripts, exclude_binaries=True, name="Mouse", console=False, icon=str(icon), version=version, upx=False)
cli_exe = EXE(PYZ(cli.pure), cli.scripts, exclude_binaries=True, name="mouse-cli", console=True, icon=str(icon), version=version, upx=False)
files = [("THIRD_PARTY_LICENSES.md", str(ROOT / "THIRD_PARTY_LICENSES.md"), "DATA"),
         ("assets/models/birefnet-v2-dis5k.onnx", str(ROOT / "assets/models/birefnet-v2-dis5k.onnx"), "DATA")]
files += licence_texts()
folders = [Tree(str(ROOT / name), prefix=name, typecode="DATA") for name in ("assets/face_sets", "assets/fonts", "bin/windows", "licences")]
COLLECT(app_exe, cli_exe, app.binaries, app.datas, cli.binaries, cli.datas, files, *folders, name="Mouse", upx=False)
