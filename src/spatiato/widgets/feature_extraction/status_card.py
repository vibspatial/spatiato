from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from spatiato.widgets.common.status_card import StatusCardKind, validate_status_card_kind
from spatiato.widgets.common.text import format_feedback_identifier

_FeatureExtractionTableBlocker = Literal["choose_table", "no_eligible", "invalid", "create_invalid"] | None
_COORDINATE_SYSTEM_STATUS_MAX_LENGTH = 28
# A card lists at most this many extraction targets, then "and N more": the list
# of coordinate systems above shows every one of them.
_MAX_LISTED_ENTRIES = 5

# The blocking reasons of an extraction target that ask for the next choice. Any
# other reason, such as incompatible channel names, is a problem with the input.
BLOCKING_REASON_CHOOSE_LABELS = "choose a labels element"
BLOCKING_REASON_CHOOSE_IMAGE = "choose an image"
BLOCKING_REASON_SELECT_CHANNEL = "select at least one channel"
_NEXT_STEP_BLOCKING_REASONS = frozenset(
    {BLOCKING_REASON_CHOOSE_LABELS, BLOCKING_REASON_CHOOSE_IMAGE, BLOCKING_REASON_SELECT_CHANNEL}
)


@dataclass(frozen=True)
class _FeatureExtractionStatusCardEntry:
    coordinate_system: str
    labels_name: str | None
    image_name: str | None
    blocking_reason: str | None = None

    @property
    def is_valid(self) -> bool:
        return self.blocking_reason is None

    @property
    def waits_for_next_step(self) -> bool:
        """Return whether the target only waits for the user's next choice."""
        return self.blocking_reason in _NEXT_STEP_BLOCKING_REASONS


@dataclass(frozen=True)
class _FeatureExtractionStatusCardSpec:
    title: str
    lines: tuple[str, ...]
    kind: StatusCardKind
    tooltip_message: str | None = None

    def __post_init__(self) -> None:
        validate_status_card_kind(self.kind)


def build_feature_extraction_status_card_entries(
    checked_coordinate_systems: Sequence[str],
    *,
    labels_names_by_coordinate_system: Mapping[str, str | None],
    image_names_by_coordinate_system: Mapping[str, str | None],
    blocking_reasons_by_coordinate_system: Mapping[str, str | None],
) -> tuple[_FeatureExtractionStatusCardEntry, ...]:
    return tuple(
        _FeatureExtractionStatusCardEntry(
            coordinate_system=coordinate_system,
            labels_name=labels_names_by_coordinate_system.get(coordinate_system),
            image_name=image_names_by_coordinate_system.get(coordinate_system),
            blocking_reason=blocking_reasons_by_coordinate_system.get(coordinate_system),
        )
        for coordinate_system in checked_coordinate_systems
    )


def build_feature_extraction_selection_status_card_spec(
    *,
    has_spatialdata: bool,
    checked_coordinate_systems: Sequence[str],
    entries: Sequence[_FeatureExtractionStatusCardEntry],
    table_blocker: _FeatureExtractionTableBlocker = None,
    table_tooltip_message: str | None = None,
) -> _FeatureExtractionStatusCardSpec:
    if not has_spatialdata:
        return _FeatureExtractionStatusCardSpec(
            title="No SpatialData Loaded",
            lines=(
                'Load a SpatialData object through the Spatiato Viewer widget, reader, or "Interactive(sdata)".',
                "This form updates automatically from the shared Spatiato state.",
            ),
            kind="info",
        )

    if not checked_coordinate_systems:
        return _FeatureExtractionStatusCardSpec(
            title="Choose Coordinate Systems",
            lines=("Choose one or more coordinate systems to start building extraction targets.",),
            kind="info",
        )

    blocked_entries = [entry for entry in entries if not entry.is_valid]
    if blocked_entries:
        # Only the targets that are not complete: they say what is left to do.
        lines, tooltip_message = _build_entry_card_lines(blocked_entries)
        waits_for_next_step = all(entry.waits_for_next_step for entry in blocked_entries)
        return _FeatureExtractionStatusCardSpec(
            title="Batch Incomplete",
            lines=lines,
            kind="info" if waits_for_next_step else "warning",
            tooltip_message=tooltip_message,
        )

    if table_blocker is not None:
        return _build_table_blocker_card_spec(
            table_blocker=table_blocker,
            entries=entries,
            table_tooltip_message=table_tooltip_message,
        )

    lines, tooltip_message = _build_entry_card_lines(entries)
    return _FeatureExtractionStatusCardSpec(
        title="Batch Ready",
        lines=lines,
        kind="success",
        tooltip_message=tooltip_message,
    )


def build_feature_extraction_controller_feedback_card_spec(
    *,
    is_visible: bool,
    message: str,
    kind: StatusCardKind,
) -> _FeatureExtractionStatusCardSpec | None:
    if not is_visible or not message:
        return None

    title_by_kind = {
        "error": "Feature Extraction Error",
        "warning": "Feature Extraction Warning",
        "success": "Feature Extraction Ready",
        "info": "Feature Extraction",
    }
    return _FeatureExtractionStatusCardSpec(
        title=title_by_kind.get(kind, "Feature Extraction"),
        lines=(message.removeprefix("Feature extraction: ").strip(),),
        kind=kind,
    )


def _build_table_blocker_card_spec(
    *,
    table_blocker: _FeatureExtractionTableBlocker,
    entries: Sequence[_FeatureExtractionStatusCardEntry],
    table_tooltip_message: str | None,
) -> _FeatureExtractionStatusCardSpec:
    if table_blocker == "choose_table":
        title = "Batch Incomplete"
        lines = ("Choose a table that annotates all staged labels elements.",)
    elif table_blocker == "no_eligible":
        title = "Batch Incomplete"
        lines = ("No table annotates all currently staged labels elements.",)
    elif table_blocker == "create_invalid":
        title = "Table Not Ready"
        lines = (table_tooltip_message or "Enter a new table name.",)
    else:
        title = "Table Not Ready"
        lines = ("Selected table cannot currently be used for all staged labels elements.",)

    tooltip_lines = _build_entry_tooltip_lines(entries)
    if table_tooltip_message:
        tooltip_lines.append(table_tooltip_message)
    tooltip_message = "\n".join(tooltip_lines) if tooltip_lines else None
    return _FeatureExtractionStatusCardSpec(
        title=title,
        lines=lines,
        # Choosing a table is the next step; the other blockers are problems.
        kind="info" if table_blocker == "choose_table" else "warning",
        tooltip_message=tooltip_message,
    )


def _build_entry_card_lines(
    entries: Sequence[_FeatureExtractionStatusCardEntry],
) -> tuple[tuple[str, ...], str | None]:
    """Return a line for each of the first 5 entries, then "and N more" for the others.

    The tooltip gives the listed lines with whole names, when a line shortens one.
    """
    listed_entries = entries[:_MAX_LISTED_ENTRIES]
    visible_lines: list[str] = []
    tooltip_lines: list[str] = []
    any_shortened = False
    for entry in listed_entries:
        visible_line, shortened = _format_entry_line(entry, shorten=True)
        visible_lines.append(visible_line)
        tooltip_lines.append(_format_entry_line(entry, shorten=False)[0])
        any_shortened = any_shortened or shortened

    more_line = _format_more_line(len(entries) - len(listed_entries))
    if more_line is not None:
        visible_lines.append(more_line)
        tooltip_lines.append(more_line)
    return tuple(visible_lines), "\n".join(tooltip_lines) if any_shortened else None


def _build_entry_tooltip_lines(entries: Sequence[_FeatureExtractionStatusCardEntry]) -> list[str]:
    """Return a line with whole names for each of the first 5 entries, then "and N more" for the others."""
    listed_entries = entries[:_MAX_LISTED_ENTRIES]
    lines = [_format_entry_line(entry, shorten=False)[0] for entry in listed_entries]
    more_line = _format_more_line(len(entries) - len(listed_entries))
    if more_line is not None:
        lines.append(more_line)
    return lines


def _format_more_line(unlisted_count: int) -> str | None:
    return None if unlisted_count == 0 else f"and {unlisted_count} more"


def _format_entry_line(
    entry: _FeatureExtractionStatusCardEntry,
    *,
    shorten: bool,
) -> tuple[str, bool]:
    coordinate_system, coordinate_shortened = _format_coordinate_system(entry.coordinate_system, shorten=shorten)
    if entry.blocking_reason is not None:
        if shorten or entry.labels_name is None:
            return f"{coordinate_system}: {entry.blocking_reason}", coordinate_shortened

        labels_name, label_shortened = _format_identifier(entry.labels_name, shorten=shorten)
        return (
            f"{coordinate_system}: {labels_name} ({entry.blocking_reason})",
            coordinate_shortened or label_shortened,
        )

    labels_name, label_shortened = _format_identifier(entry.labels_name or "unknown labels element", shorten=shorten)
    if entry.image_name is None:
        return f"{coordinate_system}: {labels_name} (no image)", coordinate_shortened or label_shortened

    image_text, image_shortened = _format_identifier(entry.image_name, shorten=shorten)
    return f"{coordinate_system}: {labels_name} and {image_text}", (
        coordinate_shortened or label_shortened or image_shortened
    )


def _format_identifier(name: str, *, shorten: bool) -> tuple[str, bool]:
    if not shorten:
        return name, False
    return format_feedback_identifier(name)


def _format_coordinate_system(name: str, *, shorten: bool) -> tuple[str, bool]:
    if not shorten:
        return name, False
    return format_feedback_identifier(name, max_length=_COORDINATE_SYSTEM_STATUS_MAX_LENGTH)
