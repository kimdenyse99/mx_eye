"""Load calibration… accepts profiles and mx-eye configuration files."""

import json

import pytest
from mx_eye import config as cfg
from mx_eye.calibration import CalibrationProfile, CalibrationStore, read_calibration_file


def profile(**changes):
    values = dict(animal_id="m1", gain_x=-54.88, gain_y=30.49, rotation_deg=90,
                  offset_x=174, offset_y=146)
    values.update(changes)
    return CalibrationProfile(**values)


def configuration(path, calibration):
    store = cfg.MxEyeConfigStore.defaults()
    store.value.calibration = calibration
    store.save(path)
    return path


def test_profile_file_is_read_as_a_profile(tmp_path):
    path = tmp_path / "profile.json"
    expected = profile(head_comp_x_slope=0.35, head_comp_x_ref=640.0)
    path.write_text(expected.model_dump_json())
    assert read_calibration_file(path) == (expected, False)


def test_configuration_file_gives_its_calibration(tmp_path):
    stored = profile(head_comp_x_slope=0.2, head_comp_x_ref=500.0)
    path = configuration(tmp_path / "mx_eye_config.json", stored)
    assert json.loads(path.read_text())["format"] == "mx-eye"
    assert read_calibration_file(path) == (stored, True)
    # The store imports it like a profile file.
    store = CalibrationStore(tmp_path / "local")
    assert store.import_profile(path) == stored
    assert store.load_last_active() == stored


def test_configuration_without_calibration_explains_what_to_do(tmp_path):
    path = configuration(tmp_path / "settings.json", None)
    with pytest.raises(ValueError, match="configuration file") as error:
        read_calibration_file(path)
    assert "Load configuration" in str(error.value)
    assert "Export profile" in str(error.value)


@pytest.mark.parametrize("content", ['{"format": "something-else"}', "[1, 2]"])
def test_other_files_get_one_short_message(tmp_path, content):
    path = tmp_path / "other.json"
    path.write_text(content)
    with pytest.raises(ValueError, match="not an mx-eye calibration profile") as error:
        read_calibration_file(path)
    assert "validation error" not in str(error.value)


def test_invalid_json_is_reported(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json")
    with pytest.raises(ValueError, match="not a JSON file"):
        read_calibration_file(path)


def test_window_asks_before_using_a_configuration_calibration(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets as W
    from mx_eye.calibration_gui import CalibrationWindow

    app = W.QApplication.instance() or W.QApplication([])
    store = CalibrationStore(tmp_path / "local")
    window = CalibrationWindow(store)
    stored = profile()
    path = configuration(tmp_path / "mx_eye_config.json", stored)
    monkeypatch.setattr(W.QFileDialog, "getOpenFileName", lambda *a: (str(path), "JSON"))
    questions = []
    answer = [W.QMessageBox.StandardButton.No]

    def ask(*args, **kwargs):
        questions.append(args[2])
        return answer[0]

    monkeypatch.setattr(W.QMessageBox, "question", ask)
    window._import_profile()
    assert "configuration file" in questions[0] and "no head compensation" in questions[0]
    assert store.load_last_active() is None and window.profile != stored
    answer[0] = W.QMessageBox.StandardButton.Yes
    window._import_profile()
    assert window.profile == stored and store.load_last_active() == stored
    assert "from configuration" in window.status.text()
    window.close()
    app.processEvents()
