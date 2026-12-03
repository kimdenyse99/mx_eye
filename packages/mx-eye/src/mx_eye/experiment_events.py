"""Durable experiment event journal, separate from the video writer process."""

import hashlib
import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from mx_eye_protocol.events import ExperimentEvent

from .paths import data_root

logger = logging.getLogger(__name__)


class EventJournal:
    def __init__(self):
        self.latest = None
        self.path = ""
        self._seen = set()

    def contains(self, event):
        return event.event_id in self._seen

    def save(self, event: ExperimentEvent, recording_directory: str | None):
        # The run ID is user data, never a filesystem path.
        key = hashlib.sha256(event.run_id.encode()).hexdigest()[:24]
        path = data_root() / "events" / f"{key}.jsonl"
        row = {
            "received_ns": time.time_ns(),
            "recording_directory": recording_directory,
            "event": event.model_dump(mode="json"),
        }
        encoded = json.dumps(row, allow_nan=False) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(encoded)
        if recording_directory:
            with (Path(recording_directory) / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(encoded)
        self._seen.add(event.event_id)
        self.latest, self.path = event, str(path)


@dataclass(frozen=True)
class ScreenStimulus:
    """One stimulus as described by MXBI Flow, in game-screen pixels."""

    stimulus_id: str
    stimulus_type: str
    position: tuple[float, float]  # Bounding-box center.
    size: tuple[float, float]  # Bounding-box width and height.


@dataclass(frozen=True)
class ScreenState:
    revision: int
    stimuli: tuple[ScreenStimulus, ...]
    screen_dimensions: tuple[int, int] | None
    animal: str | None
    stage: str | None
    trial_id: int | None


class TaskScreen:
    """What the task is showing now, rebuilt from MXBI Flow's stimulus events.

    Follows mx_calibrator's rules: stimulus_shown/changed place a stimulus with
    the event's position and size, stimulus_hidden removes it, and an animal
    leaving or the run ending clears the screen. Updated on the event thread,
    read on the GUI thread, so readers get an immutable snapshot. Subscribers
    are called (on the event thread) after every change, so a view can redraw
    at once instead of polling.
    """

    STIMULUS_KINDS = {"stimulus_shown", "stimulus_changed", "stimulus_hidden"}

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stimuli: dict[str, ScreenStimulus] = {}
        self._context: dict[str, object] = {}
        self._screen: tuple[int, int] | None = None
        self._revision = 0
        self._listeners: list = []

    def subscribe(self, callback):
        """Call ``callback()`` after every change; returns a function that unsubscribes."""
        with self._lock:
            self._listeners.append(callback)

        def unsubscribe() -> None:
            with self._lock:
                if callback in self._listeners:
                    self._listeners.remove(callback)

        return unsubscribe

    def apply(self, event: ExperimentEvent) -> None:
        kind = str(event.kind)
        with self._lock:
            for key in ("animal", "stage", "trial_id"):
                value = getattr(event, key)
                if value is not None:
                    self._context[key] = value
            if event.screen_dimensions is not None:
                self._screen = tuple(event.screen_dimensions)
            if kind in self.STIMULUS_KINDS and event.stimulus_id:
                if kind == "stimulus_hidden":
                    self._stimuli.pop(event.stimulus_id, None)
                else:
                    self._stimuli[event.stimulus_id] = ScreenStimulus(
                        stimulus_id=event.stimulus_id,
                        stimulus_type=event.stimulus_type or "unknown",
                        position=tuple(event.position) if event.position else (math.nan, math.nan),
                        size=tuple(event.size) if event.size else (0.0, 0.0),
                    )
            elif kind in ("animal_left", "run_ended"):
                self._stimuli.clear()
            self._revision += 1
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener()
            except Exception:  # noqa: BLE001 - a view must never break event handling
                logger.exception("Task screen listener failed")

    def snapshot(self) -> ScreenState:
        with self._lock:
            return ScreenState(
                revision=self._revision,
                stimuli=tuple(self._stimuli.values()),
                screen_dimensions=self._screen,
                animal=self._context.get("animal"),
                stage=self._context.get("stage"),
                trial_id=self._context.get("trial_id"),
            )
