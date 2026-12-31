"""A drawn face for tests, so that nobody's photo is needed."""

import cv2
import numpy as np
import skia


def draw_face(width=1280, height=720, at=(640, 370), size=1.0, turn=0.0, mouth=0.0, blink=0.0, skin=(224, 172, 140), wide=1.0, teeth=False) -> np.ndarray:
    """RGB. `turn` tips the head in degrees; `mouth` and `blink` go from 0 to 1; `wide` makes the lips narrower or wider."""
    surface = skia.Surface(width, height)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorSetRGB(70, 90, 105))
    canvas.translate(*at)
    canvas.rotate(turn)
    canvas.scale(size, size)
    r, g, b = skin

    def paint(shade=1.0, blur=0.0, alpha=255, colour=None):
        c = colour or (r, g, b)
        made = skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(alpha, *(min(255, int(v * shade)) for v in c)))
        if blur:
            made.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
        return made

    oval = lambda x, y, w, h: skia.Rect.MakeXYWH(x - w / 2, y - h / 2, w, h)  # noqa: E731
    canvas.drawRect(oval(0, 230, 130, 220), paint(0.75))
    canvas.drawOval(oval(0, -40, 330, 400), paint(colour=(60, 42, 32)))  # hair
    canvas.drawOval(oval(0, 10, 280, 370), paint())
    canvas.drawOval(oval(0, 10, 240, 330), paint(1.08, 25))
    canvas.drawOval(oval(0, 150, 150, 50), paint(0.9, 14))
    for side in (-1, 1):
        x = side * 62
        canvas.drawOval(oval(x, -32, 92, 54), paint(0.84, 9))
        canvas.save()
        canvas.clipPath(skia.Path().addOval(oval(x, -28, 58, max(3, 25 * (1 - blink)))), doAntiAlias=True)
        canvas.drawOval(oval(x, -28, 58, 25), paint(colour=(240, 238, 235)))
        canvas.drawCircle(x, -28, 13, paint(colour=(88, 62, 40)))
        canvas.drawCircle(x, -28, 6, paint(colour=(15, 12, 10)))
        canvas.restore()
        line = paint(colour=(50, 32, 24))
        line.setStyle(skia.Paint.kStroke_Style)
        line.setStrokeWidth(4)
        canvas.drawArc(oval(x, -28, 60, 27 * (1 - blink) + 2), 185, 170, False, line)
        line.setStrokeWidth(11)
        canvas.drawArc(oval(x, -52, 86, 40), 205, 130, False, line)
    canvas.drawOval(oval(12, 18, 22, 90), paint(0.86, 9))
    canvas.drawOval(oval(0, 52, 60, 30), paint(0.93, 6))
    for side in (-1, 1):
        canvas.drawOval(oval(side * 14, 62, 15, 8), paint(0.4, 2))
    opened = 55 * mouth
    canvas.drawOval(oval(0, 112 + opened / 2, (104 - 14 * mouth) * wide, 32 + opened), paint(colour=(186, 84, 84)))
    if mouth > 0.05:
        canvas.save()
        canvas.clipPath(skia.Path().addOval(oval(0, 112 + opened / 2, (80 - 12 * mouth) * wide, 4 + opened)), doAntiAlias=True)
        canvas.drawPaint(paint(colour=(46, 14, 16)))
        canvas.drawRect(oval(0, 108, 80, 70 if teeth else 18), paint(colour=(238, 234, 222)))
        canvas.drawOval(oval(0, 124 + opened, 60, 34), paint(colour=(190, 80, 84)))
        canvas.restore()
    else:
        canvas.drawRect(oval(0, 113, 78, 2.5), paint(colour=(90, 30, 32)))
    picture = surface.toarray(colorType=skia.kRGBA_8888_ColorType)[..., :3]
    return cv2.GaussianBlur(np.ascontiguousarray(picture), (3, 3), 0)
