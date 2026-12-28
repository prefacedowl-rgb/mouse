"""A stage whose picture can be zoomed and moved around. The brushes and the Face Editor build on it."""

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal

from mouse.ui.stage import Stage

SMALLEST_ZOOM, LARGEST_ZOOM = 0.5, 32.0


class ZoomCanvas(Stage):
    zoomed = Signal(int)  # percent; 100 fits the window

    def __init__(self, name: str):
        super().__init__(name)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAcceptDrops(False)
        self.photo_size: tuple[int, int] | None = None  # width and height in photo pixels, once there is something to show
        self._zoom, self._middle = 1.0, QPointF(0.5, 0.5)  # the part of the photo in the middle of the stage
        self._mouse: QPointF | None = None
        self._space = False
        self._drag: QPointF | None = None

    @property
    def zoom_percent(self) -> int:
        return round(self._zoom * 100)

    def fit(self) -> None:
        self._zoom, self._middle = 1.0, QPointF(0.5, 0.5)
        self.zoomed.emit(100)
        self.update()

    def zoom_by(self, factor: float, at: QPointF | None = None) -> None:
        """Zoom, keeping the point under `at` where it is."""
        if self.photo_size is None:
            return
        at = at or QRectF(self.rect()).center()
        point = self.photo_point(at)
        self._zoom = min(LARGEST_ZOOM, max(SMALLEST_ZOOM, self._zoom * factor))
        if abs(self._zoom - 1) < 0.02:
            self._zoom = 1.0
        self.move_by(at - self.stage_point(point))
        self.zoomed.emit(self.zoom_percent)

    def move_by(self, distance: QPointF) -> None:
        if self.photo_size is None:
            return
        box = self.photo_box()
        x = self._middle.x() - distance.x() / box.width()
        y = self._middle.y() - distance.y() / box.height()
        self._middle = QPointF(min(1.0, max(0.0, x)), min(1.0, max(0.0, y)))
        self.update()

    def photo_box(self) -> QRectF:
        """Where the photo is on the stage now."""
        whole = self.fitted(*self.photo_size)
        w, h = whole.width() * self._zoom, whole.height() * self._zoom
        return QRectF(whole.center().x() - self._middle.x() * w, whole.center().y() - self._middle.y() * h, w, h)

    def photo_point(self, position: QPointF) -> QPointF:
        """A place on the stage, in photo pixels."""
        box, (width, height) = self.photo_box(), self.photo_size
        return QPointF((position.x() - box.left()) / box.width() * width, (position.y() - box.top()) / box.height() * height)

    def stage_point(self, point: QPointF) -> QPointF:
        """A photo pixel's place on the stage."""
        box, (width, height) = self.photo_box(), self.photo_size
        return QPointF(box.left() + point.x() / width * box.width(), box.top() + point.y() / height * box.height())

    @property
    def pixels_per_point(self) -> float:
        return self.photo_size[0] / self.photo_box().width()

    # Moving around: hold Space or the middle button and drag, or use a touchpad. Subclasses add their own tool.

    def press_tool(self, event) -> None:
        """The left button went down, and it isn't for moving around."""

    def move_tool(self, event) -> None:
        """The mouse moved, and it isn't for moving around."""

    def release_tool(self, event) -> None:
        """The left button came up."""

    @property
    def is_using_tool(self) -> bool:
        return False

    def tool_cursor(self) -> Qt.CursorShape:
        return Qt.CursorShape.ArrowCursor

    def mousePressEvent(self, event) -> None:
        if self.photo_size is None:
            return
        if event.button() == Qt.MouseButton.MiddleButton or self._space:
            self._drag = event.position()
        elif event.button() == Qt.MouseButton.LeftButton:
            self.press_tool(event)
        self.show_cursor()

    def mouseMoveEvent(self, event) -> None:
        self._mouse = event.position()
        if self._drag is not None:
            self.move_by(event.position() - self._drag)
            self._drag = event.position()
        elif self.photo_size is not None:
            self.move_tool(event)
        self.show_cursor()
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        self._drag = None
        if event.button() == Qt.MouseButton.LeftButton:
            self.release_tool(event)
        self.show_cursor()

    def leaveEvent(self, event) -> None:
        self._mouse = None
        self.update()

    def show_cursor(self) -> None:
        if self._drag is not None:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self._space:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(self.tool_cursor())

    def wheelEvent(self, event) -> None:
        zooming = event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
        if event.pixelDelta().isNull() or zooming:
            self.zoom_by(1.0015 ** event.angleDelta().y(), event.position())
        else:
            self.move_by(QPointF(event.pixelDelta()))

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.NativeGesture and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
            self.zoom_by(1 + event.value(), event.position())
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        steps = {Qt.Key.Key_Left: (40, 0), Qt.Key.Key_Right: (-40, 0), Qt.Key.Key_Up: (0, 40), Qt.Key.Key_Down: (0, -40)}
        if event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat() and not self.is_using_tool:
                self._space = True
                self.show_cursor()
                self.update()
        elif event.key() in steps:
            self.move_by(QPointF(*steps[event.key()]))
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space = False
            self.show_cursor()
            self.update()
        else:
            super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:
        self._space = False
        super().focusOutEvent(event)
