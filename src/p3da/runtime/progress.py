"""Single-writer immutable event log for physical separation sampling progress."""

from __future__ import annotations
from pathlib import Path
import re
from typing import cast
from p3da.runtime.jsonio import publish_new_object
from p3da.runtime.jsonio import read_object




PROGRESS_PROTOCOL = "p3da-sampling-progress-events-v1"


EVENT_DIRECTORY = "progress_events"


EVENT_NAME = re.compile(r"progress_([0-9]{8})\.json")


def _events(directory: Path) -> list[Path]:
    """Return finalized progress event files in the sampling event directory."""
    try:
        paths = list((directory / EVENT_DIRECTORY).iterdir())
    except FileNotFoundError:
        return []
    return [path for path in paths if EVENT_NAME.fullmatch(path.name) is not None]


def read_latest_progress(directory: Path) -> dict[str, object]:
    """Read the latest finalized sampling progress event."""
    declaration = read_object(directory / "sampling_progress.json")
    protocol = declaration.get("progress_protocol")
    if protocol != PROGRESS_PROTOCOL or declaration.get("event_directory") != EVENT_DIRECTORY:
        raise ValueError("Sampling progress protocol or event directory declaration mismatch.")
    events = _events(directory)
    if events:
        latest = max(events, key=lambda path: path.name)
        state = read_object(latest)
        expected = int(latest.stem.removeprefix("progress_"))
        if type(state.get("event_index")) is not int or state["event_index"] != expected:
            raise ValueError(f"Sampling progress event index does not match filename: {latest}")
        return state
    initial = declaration.get("initial_state")
    if not isinstance(initial, dict):
        raise ValueError("Sampling progress declaration is missing a valid initial_state object.")
    return cast(dict[str, object], initial)


class EventLogProgressWriter:
    """Append-only progress publisher owned by a single sampling coordinator."""

    directory: Path
    sequence: int
    initialized: bool
    failure: OSError | None

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.sequence = 0
        self.initialized = (directory / "sampling_progress.json").exists()
        self.failure = None
        if self.initialized:
            declaration = read_object(directory / "sampling_progress.json")
            if (
                declaration.get("progress_protocol") != PROGRESS_PROTOCOL
                or declaration.get("event_directory") != EVENT_DIRECTORY
            ):
                raise ValueError(
                    "Legacy sampling progress cannot be converted in place; use a fresh resume directory."
                )
            events = _events(directory)
            if events:
                self.sequence = int(
                    max(events, key=lambda path: path.name).stem.removeprefix("progress_")
                )

    def publish(self, state: dict[str, object]) -> None:
        """Publish the next immutable sequence event without overwriting prior files."""
        if self.failure is not None:
            raise RuntimeError(
                "Previous sampling progress publish failed; writer is halted."
            ) from self.failure
        try:
            if not self.initialized:
                publish_new_object(
                    self.directory / "sampling_progress.json",
                    {
                        "progress_protocol": PROGRESS_PROTOCOL,
                        "event_directory": EVENT_DIRECTORY,
                        "initial_state": state,
                    },
                )
                self.initialized = True
            sequence = self.sequence + 1
            publish_new_object(
                self.directory / EVENT_DIRECTORY / f"progress_{sequence:08d}.json",
                {**state, "event_index": sequence},
            )
        except OSError as exc:
            self.failure = exc
            raise
        self.sequence = sequence



SamplingProgressWriter = EventLogProgressWriter


read_sampling_progress = read_latest_progress
