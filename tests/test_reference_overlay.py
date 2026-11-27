"""Reference overlays for returning the camera to a recorded position."""

from fractions import Fraction

import av
import cv2
import numpy as np
import pytest
from mx_eye.reference_overlay import (
    Reference,
    compose,
    estimate_shift,
    read_frame_at,
    video_duration,
)


def texture(width=640, height=480, seed=3):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (height // 8, width // 8), dtype=np.uint8)
    image = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    cv2.circle(image, (300, 220), 60, 20, -1)
    return image


def shifted(image, dx, dy):
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REFLECT)


def write_video(path, frames=30, fps=10):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "bgr0"
        stream.time_base = Fraction(1, 1000)
        for index in range(frames):
            image = np.full((48, 64, 3), index * 8, np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = index * 1000 // fps
            frame.time_base = stream.time_base
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


@pytest.mark.parametrize("dx,dy", [(7, -3), (-12.5, 4), (0, 0)])
def test_shift_reports_live_displacement_in_source_pixels(dx, dy):
    reference = texture()
    live = shifted(reference, dx, dy)
    sx, sy, response = estimate_shift(reference, live)
    assert sx == pytest.approx(dx, abs=1.0)
    assert sy == pytest.approx(dy, abs=1.0)
    assert response > 0.2


def test_frames_are_decoded_at_the_requested_time(tmp_path):
    path = tmp_path / "video.mkv"
    write_video(path)
    assert video_duration(str(path)) == pytest.approx(3.0, abs=0.15)
    for seconds, index in [(0, 0), (1.0, 10), (2.05, 21), (99, 29)]:
        image, media = read_frame_at(str(path), seconds)
        assert int(image[0, 0, 0]) == index * 8
        assert media == pytest.approx(index / 10, abs=1e-3)


def test_images_are_accepted_as_references(tmp_path):
    path = tmp_path / "still.png"
    cv2.imwrite(str(path), np.full((10, 12, 3), 77, np.uint8))
    image, media = read_frame_at(str(path), 5)
    assert image.shape == (10, 12, 3) and media == 0
    assert video_duration(str(path)) == 0


def test_compose_is_display_only_and_respects_modes():
    live = np.zeros((48, 64, 3), np.uint8)
    original = live.copy()
    ref = Reference(path="ref.png", color=(255, 0, 0), image=np.full((24, 32, 3), 200, np.uint8))
    blended = compose(live, [ref])
    assert np.array_equal(live, original), "the live frame must never be modified"
    assert blended.shape == live.shape and int(blended[10, 10, 0]) == 100
    ref.mode = "Difference"
    ref.opacity = 1.0
    assert int(compose(live, [ref])[5, 5, 1]) == 200
    ref.enabled = False
    assert compose(live, [ref]) is live


def test_edges_use_reference_colour():
    image = np.zeros((48, 64, 3), np.uint8)
    cv2.rectangle(image, (16, 12), (48, 36), (255, 255, 255), -1)
    ref = Reference(path="ref.png", color=(255, 0, 0), image=image, mode="Edges", opacity=1.0)
    out = compose(np.zeros_like(image), [ref])
    drawn = out.reshape(-1, 3)[out.reshape(-1, 3).any(axis=1)]
    assert len(drawn) and np.all(drawn == (0, 0, 255))  # red in BGR


def test_window_lists_references_and_estimates_alignment(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from mx_eye.reference_overlay import ReferenceOverlayWindow
    from mx_eye.widgets import EyeView
    from PySide6 import QtWidgets as W

    app = W.QApplication.instance() or W.QApplication([])
    reference = cv2.cvtColor(texture(), cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(tmp_path / "a.png"), reference)
    cv2.imwrite(str(tmp_path / "b.png"), reference)
    window = ReferenceOverlayWindow()
    window.show()
    first = window.add_reference(str(tmp_path / "a.png"))
    second = window.add_reference(str(tmp_path / "b.png"))
    assert (first.mode, second.mode) == ("Blend", "Edges")
    assert window.overlay_caption() == "Reference overlay · 2 references"
    live = shifted(reference, 5, 9)
    out = window.compose(live, 1.0)
    assert not np.array_equal(out, live)
    assert first.shift[0] == pytest.approx(5, abs=1) and first.shift[1] == pytest.approx(9, abs=1)
    assert "px right" in window.alignment.text() and "px down" in window.alignment.text()
    window.list.item(0).setCheckState(window.list.item(0).checkState().__class__.Unchecked)
    assert not first.enabled
    window.show_all.setChecked(False)
    assert window.compose(live, 1.0, fresh=False) is live
    assert window.overlay_caption() == ""
    view = EyeView()
    view.resize(320, 240)
    view.overlay_caption = "Reference overlay · 1 reference"
    view.set_frame(out, {})
    view.grab()
    window.close()
    app.processEvents()


def test_reference_brightness_scales_only_the_reference():
    ref = Reference(path="ref.png", color=(255, 0, 0), image=np.full((48, 64, 3), 60, np.uint8),
                    opacity=1.0)
    live = np.zeros((48, 64, 3), np.uint8)
    assert int(compose(live, [ref])[0, 0, 0]) == 60
    ref.brightness = 2.0
    assert int(compose(live, [ref])[0, 0, 0]) == 120
    ref.brightness = 5.0
    assert int(compose(live, [ref])[0, 0, 0]) == 255
    assert int(ref.image[0, 0, 0]) == 60, "the decoded reference itself is unchanged"


def test_new_references_start_at_live_brightness(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from mx_eye.reference_overlay import ReferenceOverlayWindow
    from PySide6 import QtWidgets as W

    app = W.QApplication.instance() or W.QApplication([])
    cv2.imwrite(str(tmp_path / "a.png"), np.full((10, 12, 3), 50, np.uint8))
    live = {"value": 2.5}
    window = ReferenceOverlayWindow(live_brightness=lambda: live["value"])
    ref = window.add_reference(str(tmp_path / "a.png"))
    assert ref.brightness == 2.5 and window.brightness_label.text() == "2.50×"
    window.brightness.setValue(150)
    assert ref.brightness == 1.5
    live["value"] = 3.0
    window.brightness_reset.click()
    assert ref.brightness == 3.0
    window.close()
    app.processEvents()
