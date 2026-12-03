"""Live task screen in the calibration window, from MXBI Flow stimulus events."""

import math
import time

import pytest
from mx_eye.calibration import CalibrationProfile, CalibrationStore
from mx_eye.experiment_events import EventJournal, TaskScreen
from mx_eye.service import Service
from py_mx_eye import ExperimentEvent


def event(kind, **fields):
    return ExperimentEvent(kind=kind, timestamp_ns=time.time_ns(), run_id="run",
                           visit_id="visit", **fields)


def test_shown_changed_hidden_and_clear():
    screen = TaskScreen()
    assert screen.snapshot().revision == 0
    screen.apply(event("animal_entered", animal="m1", stage="fixation", trial_id=1,
                       screen_dimensions=(1024, 600)))
    screen.apply(event("stimulus_shown", stimulus_id="fixation", stimulus_type="circle",
                       position=(512, 300), size=(40, 40)))
    screen.apply(event("stimulus_shown", stimulus_id="target", stimulus_type="gif",
                       position=(200, 300), size=(150, 100)))
    state = screen.snapshot()
    assert [s.stimulus_id for s in state.stimuli] == ["fixation", "target"]
    assert (state.animal, state.stage, state.trial_id, state.screen_dimensions) == (
        "m1", "fixation", 1, (1024, 600))
    screen.apply(event("stimulus_changed", stimulus_id="target", stimulus_type="gif",
                       position=(800, 300), size=(150, 100)))
    screen.apply(event("stimulus_hidden", stimulus_id="fixation"))
    state = screen.snapshot()
    assert [(s.stimulus_id, s.position) for s in state.stimuli] == [("target", (800, 300))]
    screen.apply(event("animal_left"))
    assert screen.snapshot().stimuli == ()
    assert screen.snapshot().revision == 6


def test_stimulus_without_position_is_kept_but_has_no_place():
    screen = TaskScreen()
    screen.apply(event("stimulus_shown", stimulus_id="sound"))
    (stimulus,) = screen.snapshot().stimuli
    assert stimulus.stimulus_type == "unknown"
    assert all(math.isnan(v) for v in stimulus.position)


def test_service_updates_the_screen_for_every_new_event(tmp_path, monkeypatch):
    monkeypatch.setenv("MX_EYE_DATA_DIR", str(tmp_path))
    service = Service.__new__(Service)
    service.run = None
    service.experiment_events = EventJournal()
    service.task_screen = TaskScreen()
    service._event_visit = service._event_directory = None
    service.snapshot = lambda: None
    shown = event("stimulus_shown", stimulus_id="fixation", stimulus_type="circle",
                  position=(512, 300), size=(40, 40))
    service._experiment_event(shown)
    service._experiment_event(shown)  # A retried delivery changes nothing.
    state = service.task_screen.snapshot()
    assert state.revision == 1 and state.stimuli[0].stimulus_id == "fixation"


def test_window_draws_circles_and_labelled_boxes(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets as W
    from mx_eye.calibration_gui import CalibrationWindow

    app = W.QApplication.instance() or W.QApplication([])
    screen = TaskScreen()
    window = CalibrationWindow(CalibrationStore(tmp_path), CalibrationProfile(animal_id="m1"),
                               task_screen=screen)
    window._refresh_task()
    assert window.task_label.text() == "Task: no events from MXBI Flow yet"
    screen.apply(event("animal_entered", animal="m1", stage="fixation", trial_id=3,
                       screen_dimensions=(1024, 600)))
    screen.apply(event("stimulus_shown", stimulus_id="fixation", stimulus_type="circle",
                       position=(512, 300), size=(40, 40)))
    screen.apply(event("stimulus_shown", stimulus_id="target", stimulus_type="gif",
                       position=(200, 100), size=(150, 80)))
    window._refresh_task()
    circle, circle_label, box, box_label = window._task_items
    assert isinstance(circle, W.QGraphicsEllipseItem) and isinstance(box, W.QGraphicsRectItem)
    # Display point of screen (x, y) is (y, width - x); a box's sides swap.
    centre = circle.rect().center()
    assert (centre.x(), centre.y(), circle.rect().width()) == pytest.approx((300, 512, 40))
    rect = box.rect()
    assert (rect.center().x(), rect.center().y()) == pytest.approx((100, 824))
    assert (rect.width(), rect.height()) == pytest.approx((80, 150))
    assert box_label.textItem.toPlainText() == "target\ngif"
    assert window.task_label.text() == "Task: m1 · fixation · trial 3 · 2 stimuli"
    # Unchanged state is not redrawn; turning the switch off removes the shapes.
    items = list(window._task_items)
    window._refresh_task()
    assert window._task_items == items
    window.show_task.setChecked(False)
    assert window._task_items == []
    window.show_task.setChecked(True)
    screen.apply(event("animal_left", screen_dimensions=(1280, 800)))
    window._refresh_task()
    assert window._task_items == []
    assert "task screen 1280 × 800 differs" in window.task_label.text()
    window.close()
    app.processEvents()


def test_window_without_task_screen_hides_the_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets as W
    from mx_eye.calibration_gui import CalibrationWindow

    app = W.QApplication.instance() or W.QApplication([])
    window = CalibrationWindow(CalibrationStore(tmp_path))
    assert window.show_task.isHidden() and window.task_label.isHidden()
    window.close()
    app.processEvents()


def test_window_redraws_when_an_event_arrives_without_polling(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    import threading

    from PySide6 import QtWidgets as W
    from mx_eye.calibration_gui import CalibrationWindow

    app = W.QApplication.instance() or W.QApplication([])
    screen = TaskScreen()
    window = CalibrationWindow(CalibrationStore(tmp_path), CalibrationProfile(animal_id="m1"),
                               task_screen=screen)
    window._task_timer.stop()  # Only the event notification may redraw.
    window.show()
    app.processEvents()
    # Events are applied on mx_eye's event thread, not the GUI thread.
    worker = threading.Thread(target=screen.apply, args=(event(
        "stimulus_shown", stimulus_id="fixation", stimulus_type="circle",
        position=(512, 300), size=(40, 40)),))
    worker.start()
    worker.join()
    app.processEvents()
    assert len(window._task_items) == 2
    # A closed window stops listening; reopening catches up at once.
    window.close()
    screen.apply(event("stimulus_hidden", stimulus_id="fixation"))
    app.processEvents()
    assert len(window._task_items) == 2
    assert len(screen._listeners) == 0
    window.show()
    app.processEvents()
    assert window._task_items == [] and len(screen._listeners) == 1
    window.close()
    app.processEvents()


def test_a_failing_listener_does_not_break_event_handling():
    screen = TaskScreen()
    seen = []
    screen.subscribe(lambda: 1 / 0)
    unsubscribe = screen.subscribe(lambda: seen.append(screen.snapshot().revision))
    screen.apply(event("stimulus_shown", stimulus_id="a"))
    assert seen == [1] and screen.snapshot().revision == 1
    unsubscribe()
    screen.apply(event("stimulus_hidden", stimulus_id="a"))
    assert seen == [1]
