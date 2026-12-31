"""Draws the design's icon into an icon file for Windows or the Mac: make_icon.py mouse.ico, or mouse.icns"""

import os
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from mouse.ui.icons import app_icon  # noqa: E402

application = QApplication([])
pictures = []
mac = sys.argv[1].endswith(".icns")
for size in (1024, 512, 256, 128, 64, 32) if mac else (256, 128, 64, 48, 32, 16):
    drawn = app_icon().pixmap(size, size).toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    pictures.append(Image.frombytes("RGBA", (drawn.width(), drawn.height()), bytes(drawn.constBits()), "raw", "RGBA", drawn.bytesPerLine()))
if mac:
    pictures[0].save(sys.argv[1], format="ICNS", append_images=pictures[1:])
else:
    pictures[0].save(sys.argv[1], format="ICO", append_images=pictures[1:], sizes=[picture.size for picture in pictures])
