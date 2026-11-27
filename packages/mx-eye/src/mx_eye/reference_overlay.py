"""Reference overlays: show frames from earlier recordings over the live source view.

Display-only aid for putting the camera back where it was. A frame from each
reference video (or image) is blended over the GUI preview; acquisition,
tracking, recording and transmitted samples never see the overlay. Each
reference also gets a translation estimate (phase correlation) between the live
preview and that reference, in source pixels.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import av
import cv2
import numpy as np
from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

MODES = ("Blend", "Difference", "Edges")
COLORS = ((80, 220, 255), (255, 120, 200), (120, 255, 140), (255, 180, 70), (190, 150, 255))
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
# Phase correlation runs on a downscaled copy; this bounds its cost per update.
SHIFT_WIDTH = 320
SHIFT_INTERVAL_S = 0.2


def video_duration(path: str) -> float:
    """Return the video duration in seconds (0 when unknown or for images)."""
    if Path(path).suffix.lower() in IMAGE_SUFFIXES:
        return 0.0
    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError(f"{Path(path).name} has no video stream.")
        stream = container.streams.video[0]
        if stream.duration is not None and stream.time_base is not None:
            return max(0.0, float(stream.duration * stream.time_base))
        if container.duration:
            return max(0.0, container.duration / av.time_base)
    return 0.0


def read_frame_at(path: str, seconds: float) -> tuple[np.ndarray, float]:
    """Decode the first frame at or after ``seconds`` (BGR) and its media time.

    Images return themselves at time 0. Seeking lands on the preceding keyframe
    and decodes forward; recorded MJPEG/FFV1 files are intra-only, so this is fast.
    Seconds past the end return the last decodable frame.
    """
    if Path(path).suffix.lower() in IMAGE_SUFFIXES:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image {Path(path).name}.")
        return image, 0.0
    with av.open(path) as container:
        if not container.streams.video:
            raise ValueError(f"{Path(path).name} has no video stream.")
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        start = float(stream.start_time * stream.time_base) if (
            stream.start_time is not None and stream.time_base is not None) else 0.0
        seconds = max(0.0, float(seconds))
        if seconds > 0 and stream.time_base is not None:
            try:
                container.seek(int((start + seconds) / stream.time_base),
                               stream=stream, backward=True, any_frame=False)
            except av.error.FFmpegError:
                container.seek(0)
        last = None
        for frame in container.decode(stream):
            media = (float(frame.pts * frame.time_base) - start
                     if frame.pts is not None and frame.time_base is not None else 0.0)
            last = (frame, media)
            if media >= seconds - 1e-6:
                break
        if last is None:
            if seconds > 0:
                return read_frame_at(path, 0.0)
            raise ValueError(f"{Path(path).name} contains no decodable frames.")
        frame, media = last
        return frame.to_ndarray(format="bgr24"), max(0.0, media)


def estimate_shift(reference_gray: np.ndarray, live_gray: np.ndarray) -> tuple[float, float, float]:
    """Translation of the live image relative to the reference, in input pixels.

    A positive dx means features appear further right in the live image than in
    the reference (positive dy: further down). The response is the phase
    correlation peak strength (roughly 0–1); low values mean no reliable match,
    for example after rotation, a large zoom change or a different scene.
    """
    if reference_gray.shape != live_gray.shape:
        live_gray = cv2.resize(live_gray, reference_gray.shape[::-1], interpolation=cv2.INTER_AREA)
    h, w = reference_gray.shape
    factor = min(1.0, SHIFT_WIDTH / w)
    if factor < 1.0:
        size = (max(16, round(w * factor)), max(16, round(h * factor)))
        reference_gray = cv2.resize(reference_gray, size, interpolation=cv2.INTER_AREA)
        live_gray = cv2.resize(live_gray, size, interpolation=cv2.INTER_AREA)
        factor = size[0] / w
    a = reference_gray.astype(np.float32)
    b = live_gray.astype(np.float32)
    window = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a - a.mean(), b - b.mean(), window)
    return dx / factor, dy / factor, float(response)


@dataclass
class Reference:
    path: str
    color: tuple[int, int, int]
    duration: float = 0.0
    position: float = 0.0
    image: np.ndarray | None = None
    enabled: bool = True
    mode: str = "Blend"
    opacity: float = 0.5
    # Gain applied to the reference pixels only (like Settings > image brightness,
    # which brightens the live preview but never the recorded video).
    brightness: float = 1.0
    shift: tuple[float, float, float] | None = None
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def name(self) -> str:
        return Path(self.path).name if Path(self.path).name != "video.mkv" else (
            f"{Path(self.path).parent.name}/video.mkv")

    def load(self, seconds: float) -> None:
        self.image, self.position = read_frame_at(self.path, seconds)
        self._cache.clear()
        self.shift = None

    def prepared(self, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reference BGR, gray and edge mask resized to a live frame shape (h, w)."""
        key = (shape, self.brightness)
        if key not in self._cache:
            assert self.image is not None
            bgr = self.image
            if bgr.shape[:2] != shape:
                bgr = cv2.resize(bgr, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
            if self.brightness != 1.0:
                bgr = cv2.convertScaleAbs(bgr, alpha=self.brightness)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            median = float(np.median(blurred))
            edges = cv2.Canny(blurred, int(max(0, 0.66 * median)), int(min(255, 1.33 * median) or 50))
            edges = cv2.dilate(edges, np.ones((2, 2), np.uint8)) > 0
            self._cache = {key: (bgr, gray, edges)}
        return self._cache[key]


def compose(frame: np.ndarray, references: list[Reference]) -> np.ndarray:
    """Return a copy of the BGR preview frame with every enabled reference drawn on it."""
    active = [r for r in references if r.enabled and r.image is not None and r.opacity > 0]
    if not active or frame.ndim != 3:
        return frame
    out = np.ascontiguousarray(frame).copy()
    shape = out.shape[:2]
    for ref in active:
        bgr, _, edges = ref.prepared(shape)
        a = float(min(1.0, max(0.0, ref.opacity)))
        if ref.mode == "Edges":
            color = np.array(ref.color[::-1], dtype=np.float32)  # RGB -> BGR
            out[edges] = (out[edges] * (1 - a) + color * a).astype(np.uint8)
        elif ref.mode == "Difference":
            cv2.addWeighted(out, 1 - a, cv2.absdiff(out, bgr), a, 0, dst=out)
        else:
            cv2.addWeighted(out, 1 - a, bgr, a, 0, dst=out)
    return out


def _swatch(color: tuple[int, int, int]) -> G.QIcon:
    pixmap = G.QPixmap(14, 14)
    pixmap.fill(G.QColor(*color))
    return G.QIcon(pixmap)


class ReferenceOverlayWindow(W.QMainWindow):
    """Non-modal list of reference videos drawn over the live source view."""

    changed = C.Signal()

    def __init__(self, parent=None, start_dir: str = "", live_brightness=None) -> None:
        super().__init__(parent)
        # Returns the live image-brightness multiplier, so new references match the preview.
        self.live_brightness = live_brightness or (lambda: 1.0)
        self.setWindowTitle("mx_eye · Reference overlay")
        self.resize(520, 560)
        self.references: list[Reference] = []
        self.start_dir = start_dir
        self._loading = False
        self._last_shift = 0.0
        self._live_shape: tuple[int, int] | None = None

        central = W.QWidget(self)
        self.setCentralWidget(central)
        layout = W.QVBoxLayout(central)
        intro = W.QLabel(
            "Overlay frames from earlier recordings on the live source view, then move "
            "the camera until they line up. Display only: tracking, recording and the "
            "network stream are unaffected."
        )
        intro.setWordWrap(True)
        intro.setObjectName("muted")
        layout.addWidget(intro)

        buttons = W.QHBoxLayout()
        self.add_button = W.QPushButton("Add videos…")
        self.add_button.setToolTip("Add one or more recorded videos (video.mkv) or still images.")
        self.add_button.clicked.connect(self.add_dialog)
        self.remove_button = W.QPushButton("Remove")
        self.remove_button.clicked.connect(self.remove_selected)
        self.show_all = W.QCheckBox("Show overlays")
        self.show_all.setChecked(True)
        self.show_all.setToolTip("Hide or show every reference without removing it.")
        self.show_all.toggled.connect(self._emit)
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)
        buttons.addStretch()
        buttons.addWidget(self.show_all)
        layout.addLayout(buttons)

        self.list = W.QListWidget()
        self.list.setToolTip("Tick to show a reference. Select one to change its frame and style.")
        self.list.currentRowChanged.connect(self._select)
        self.list.itemChanged.connect(self._item_changed)
        layout.addWidget(self.list, 1)

        self.details = W.QGroupBox("Selected reference")
        form = W.QFormLayout(self.details)
        position_row = W.QHBoxLayout()
        self.position = W.QSlider(C.Qt.Horizontal)
        self.position.setToolTip("Which moment of the reference video to overlay. Released positions are decoded.")
        self.position.sliderReleased.connect(self._position_released)
        self.position.valueChanged.connect(self._position_moved)
        self.position_label = W.QLabel("—")
        self.position_label.setMinimumWidth(110)
        position_row.addWidget(self.position, 1)
        position_row.addWidget(self.position_label)
        form.addRow("Frame", position_row)
        self.mode = W.QComboBox()
        self.mode.addItems(MODES)
        self.mode.setToolTip(
            "Blend: semi-transparent reference image. Difference: aligned areas turn dark. "
            "Edges: outlines in the reference colour (best for several references)."
        )
        self.mode.currentTextChanged.connect(self._style_changed)
        form.addRow("Style", self.mode)
        opacity_row = W.QHBoxLayout()
        self.opacity = W.QSlider(C.Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.valueChanged.connect(self._style_changed)
        self.opacity_label = W.QLabel("50%")
        self.opacity_label.setMinimumWidth(40)
        opacity_row.addWidget(self.opacity, 1)
        opacity_row.addWidget(self.opacity_label)
        form.addRow("Opacity", opacity_row)
        brightness_row = W.QHBoxLayout()
        self.brightness = W.QSlider(C.Qt.Horizontal)
        self.brightness.setRange(10, 400)
        self.brightness.setToolTip(
            "Brighten or darken this reference only (0.1–4×). New references start at the "
            "live image brightness, because recordings keep the unbrightened camera pixels."
        )
        self.brightness.valueChanged.connect(self._style_changed)
        self.brightness_label = W.QLabel("1.00×")
        self.brightness_label.setMinimumWidth(40)
        self.brightness_reset = W.QToolButton()
        self.brightness_reset.setText("Match live")
        self.brightness_reset.setToolTip("Use the current live image brightness (Settings).")
        self.brightness_reset.clicked.connect(
            lambda: self.brightness.setValue(round(self._live_brightness() * 100)))
        brightness_row.addWidget(self.brightness, 1)
        brightness_row.addWidget(self.brightness_label)
        brightness_row.addWidget(self.brightness_reset)
        form.addRow("Brightness", brightness_row)
        self.color_button = W.QPushButton("Colour…")
        self.color_button.setToolTip("Colour of the edge outline and list swatch.")
        self.color_button.clicked.connect(self._pick_color)
        form.addRow("Colour", self.color_button)
        self.info = W.QLabel("")
        self.info.setWordWrap(True)
        self.info.setObjectName("muted")
        form.addRow(self.info)
        layout.addWidget(self.details)

        self.alignment = W.QLabel("Add a reference to see the alignment estimate.")
        self.alignment.setWordWrap(True)
        self.alignment.setTextFormat(C.Qt.RichText)
        self.alignment.setToolTip(
            "Translation of the live image relative to each reference, in source pixels, "
            "from phase correlation. It ignores rotation and zoom; a low match means the "
            "estimate is unreliable. Use it together with the visual overlay."
        )
        layout.addWidget(self.alignment)
        self._update_details()

    # ----- list management -------------------------------------------------
    def add_dialog(self) -> None:
        paths, _ = W.QFileDialog.getOpenFileNames(
            self,
            "Add reference videos",
            self.start_dir,
            "Videos and images (*.mkv *.mp4 *.avi *.mov *.png *.jpg *.jpeg *.bmp *.tif *.tiff);;All files (*)",
        )
        if paths:
            self.start_dir = str(Path(paths[0]).parent.parent)
        errors = []
        for path in paths:
            try:
                self.add_reference(path)
            except (OSError, ValueError, av.error.FFmpegError) as exc:
                errors.append(f"{Path(path).name}: {exc}")
        if errors:
            W.QMessageBox.warning(self, "mx_eye", "Could not add:\n" + "\n".join(errors))

    def add_reference(self, path: str, seconds: float = 0.0) -> Reference:
        ref = Reference(path=str(path), color=COLORS[len(self.references) % len(COLORS)],
                        brightness=self._live_brightness())
        ref.duration = video_duration(ref.path)
        ref.load(seconds)
        if self.references:
            # Several references are easier to compare as coloured outlines.
            ref.mode = "Edges"
            ref.opacity = 0.8
        self.references.append(ref)
        self._loading = True
        item = W.QListWidgetItem(_swatch(ref.color), ref.name)
        item.setFlags(item.flags() | C.Qt.ItemIsUserCheckable)
        item.setCheckState(C.Qt.Checked)
        item.setToolTip(ref.path)
        self.list.addItem(item)
        self._loading = False
        self.list.setCurrentRow(len(self.references) - 1)
        self._emit()
        return ref

    def remove_selected(self) -> None:
        row = self.list.currentRow()
        if 0 <= row < len(self.references):
            self.references.pop(row)
            self.list.takeItem(row)
            self._update_details()
            self._emit()

    def current(self) -> Reference | None:
        row = self.list.currentRow()
        return self.references[row] if 0 <= row < len(self.references) else None

    def _item_changed(self, item: W.QListWidgetItem) -> None:
        if self._loading:
            return
        row = self.list.row(item)
        if 0 <= row < len(self.references):
            self.references[row].enabled = item.checkState() == C.Qt.Checked
            self._emit()

    def _select(self, _row: int) -> None:
        self._update_details()

    def _update_details(self) -> None:
        ref = self.current()
        self.details.setEnabled(ref is not None)
        self.remove_button.setEnabled(ref is not None)
        if ref is None:
            self.position_label.setText("—")
            self.info.setText("")
            return
        self._loading = True
        steps = max(0, round(ref.duration * 10))
        self.position.setRange(0, steps)
        self.position.setEnabled(steps > 0)
        self.position.setValue(min(steps, round(ref.position * 10)))
        self.mode.setCurrentText(ref.mode)
        self.opacity.setValue(round(ref.opacity * 100))
        self.opacity_label.setText(f"{round(ref.opacity * 100)}%")
        self.brightness.setValue(round(ref.brightness * 100))
        self.brightness_label.setText(f"{ref.brightness:.2f}×")
        self._loading = False
        self._show_position(ref.position, ref.duration)
        assert ref.image is not None
        h, w = ref.image.shape[:2]
        text = f"{w}×{h} px · {ref.path}"
        if self._live_shape is not None and self._live_shape != (h, w):
            text += (f"\nLive source is {self._live_shape[1]}×{self._live_shape[0]} px: the "
                     "reference is stretched to fit, so only use it for coarse alignment.")
        self.info.setText(text)

    def _show_position(self, seconds: float, duration: float) -> None:
        self.position_label.setText(
            "still image" if duration <= 0 else f"{seconds:.1f} s / {duration:.1f} s")

    def _position_moved(self, value: int) -> None:
        ref = self.current()
        if self._loading or ref is None:
            return
        self._show_position(value / 10, ref.duration)
        if not self.position.isSliderDown():
            self._position_released()

    def _position_released(self) -> None:
        ref = self.current()
        if ref is None:
            return
        try:
            ref.load(self.position.value() / 10)
        except (OSError, ValueError, av.error.FFmpegError) as exc:
            W.QMessageBox.warning(self, "mx_eye", f"Could not decode that frame: {exc}")
        self._show_position(ref.position, ref.duration)
        self._emit()

    def _style_changed(self, *_args) -> None:
        ref = self.current()
        if self._loading or ref is None:
            return
        ref.mode = self.mode.currentText()
        ref.opacity = self.opacity.value() / 100
        self.opacity_label.setText(f"{self.opacity.value()}%")
        ref.brightness = self.brightness.value() / 100
        self.brightness_label.setText(f"{ref.brightness:.2f}×")
        self._emit()

    def _live_brightness(self) -> float:
        try:
            value = float(self.live_brightness())
        except (TypeError, ValueError):
            return 1.0
        return min(4.0, max(0.1, value)) if math.isfinite(value) else 1.0

    def _pick_color(self) -> None:
        ref = self.current()
        if ref is None:
            return
        color = W.QColorDialog.getColor(G.QColor(*ref.color), self, "Reference colour")
        if color.isValid():
            ref.color = (color.red(), color.green(), color.blue())
            self.list.item(self.list.currentRow()).setIcon(_swatch(ref.color))
            self._emit()

    def _emit(self, *_args) -> None:
        self.changed.emit()

    # ----- live preview ----------------------------------------------------
    @property
    def active(self) -> bool:
        return self.show_all.isChecked() and any(
            r.enabled and r.image is not None for r in self.references)

    def overlay_caption(self) -> str:
        count = sum(r.enabled and r.image is not None for r in self.references)
        if not self.show_all.isChecked() or not count:
            return ""
        return f"Reference overlay · {count} reference{'s' if count != 1 else ''}"

    def compose(self, frame: np.ndarray, scale: float = 1.0, fresh: bool = True) -> np.ndarray:
        """Draw active references on a preview frame and refresh the alignment estimate."""
        if frame.ndim == 3:
            shape = frame.shape[:2]
            source_shape = (round(shape[0] / (scale or 1)), round(shape[1] / (scale or 1)))
            if source_shape != self._live_shape:
                self._live_shape = source_shape
                self._update_details()
        if fresh and self.isVisible():
            now = time.monotonic()
            if now - self._last_shift >= SHIFT_INTERVAL_S:
                self._last_shift = now
                self._update_alignment(frame, scale)
        return compose(frame, self.references) if self.show_all.isChecked() else frame

    def _update_alignment(self, frame: np.ndarray, scale: float) -> None:
        enabled = [r for r in self.references if r.enabled and r.image is not None]
        if not enabled or frame.ndim != 3:
            self.alignment.setText("Add or tick a reference to see the alignment estimate."
                                   if not enabled else "")
            return
        live = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rows = []
        for ref in enabled:
            _, gray, _ = ref.prepared(live.shape)
            dx, dy, response = estimate_shift(gray, live)
            scale = scale or 1.0
            ref.shift = (dx / scale, dy / scale, response)
            sx, sy = ref.shift[:2]
            distance = math.hypot(sx, sy)
            if response < 0.05:
                verdict = "<span style='color:#f0ad74'>no reliable match</span>"
            elif distance < 2:
                verdict = "<span style='color:#7bd88f'>aligned</span>"
            else:
                horizontal = "right" if sx > 0 else "left"
                vertical = "down" if sy > 0 else "up"
                verdict = (f"live image is {abs(sx):.1f} px {horizontal}, {abs(sy):.1f} px "
                           f"{vertical} of the reference")
            r, g, b = ref.color
            rows.append(
                f"<span style='color:rgb({r},{g},{b})'>■</span> {ref.name}: "
                f"Δx {sx:+.1f}, Δy {sy:+.1f} px · match {response:.2f} · {verdict}"
            )
        self.alignment.setText("<br>".join(rows))
