from __future__ import annotations

import pytest

from spatiato.widgets.feature_extraction.status_card import (
    BLOCKING_REASON_ADD_CHANNEL,
    BLOCKING_REASON_CHOOSE_IMAGE,
    BLOCKING_REASON_CHOOSE_LABELS,
    _FeatureExtractionControllerStatus,
    build_feature_extraction_status_card_entries,
    build_feature_extraction_status_card_spec,
)

_CHANNEL_PROBLEM = "selected images have incompatible channel names"
_READY = _FeatureExtractionControllerStatus(message="Feature extraction: ready to calculate.", kind="success")
_TABLE_BUSY = 'Table "table" is busy: Annotation is still writing canonical centers.'


def _status_spec(
    blocking_reasons: dict[str, str | None],
    *,
    has_features: bool = True,
    table_blocker: str | None = None,
    table_tooltip_message: str | None = None,
    has_feature_key: bool = True,
    table_busy_message: str | None = None,
    controller_status: _FeatureExtractionControllerStatus | None = _READY,
):
    coordinate_systems = tuple(blocking_reasons)
    entries = build_feature_extraction_status_card_entries(
        coordinate_systems,
        labels_names_by_coordinate_system=dict.fromkeys(coordinate_systems, "blobs_labels"),
        image_names_by_coordinate_system=dict.fromkeys(coordinate_systems, "blobs_image"),
        blocking_reasons_by_coordinate_system=blocking_reasons,
    )
    return build_feature_extraction_status_card_spec(
        has_spatialdata=True,
        checked_coordinate_systems=coordinate_systems,
        entries=entries,
        has_features=has_features,
        table_blocker=table_blocker,
        table_tooltip_message=table_tooltip_message,
        has_feature_key=has_feature_key,
        table_busy_message=table_busy_message,
        controller_status=controller_status,
    )


@pytest.mark.parametrize("has_spatialdata", [False, True])
def test_status_card_without_spatialdata_or_coordinate_systems_is_a_next_step(has_spatialdata: bool) -> None:
    spec = build_feature_extraction_status_card_spec(
        has_spatialdata=has_spatialdata,
        checked_coordinate_systems=(),
        entries=(),
        has_features=False,
        table_blocker="no_eligible",
        table_tooltip_message=None,
        has_feature_key=False,
        table_busy_message=None,
        controller_status=None,
    )

    assert spec.title == ("Choose Coordinate Systems" if has_spatialdata else "No SpatialData Loaded")
    assert spec.kind == "info"


@pytest.mark.parametrize(
    "blocking_reason",
    [BLOCKING_REASON_CHOOSE_LABELS, BLOCKING_REASON_CHOOSE_IMAGE, BLOCKING_REASON_ADD_CHANNEL],
)
def test_incomplete_batch_that_waits_for_a_choice_is_a_next_step(blocking_reason: str) -> None:
    spec = _status_spec({"global": blocking_reason, "aligned": None})

    assert spec.title == "Batch Incomplete"
    assert spec.kind == "info"


def test_incomplete_batch_with_a_channel_problem_is_a_warning() -> None:
    spec = _status_spec({"global": BLOCKING_REASON_CHOOSE_IMAGE, "aligned": _CHANNEL_PROBLEM})

    assert spec.title == "Batch Incomplete"
    assert spec.kind == "warning"


def test_incomplete_batch_lists_only_the_targets_left_to_complete() -> None:
    spec = _status_spec({"global": BLOCKING_REASON_CHOOSE_LABELS, "aligned": None})

    assert spec.lines == ("global: choose a labels element",)


def test_status_card_lists_five_targets_then_counts_the_others() -> None:
    sample_names = [f"sample_{index}" for index in range(1, 61)]
    ready = _status_spec(dict.fromkeys(sample_names))
    incomplete = _status_spec(
        {name: BLOCKING_REASON_CHOOSE_LABELS if index < 8 else None for index, name in enumerate(sample_names)}
    )

    assert ready.title == "Batch Ready"
    assert ready.lines == (
        "Ready to calculate.",
        "sample_1: blobs_labels and blobs_image",
        "sample_2: blobs_labels and blobs_image",
        "sample_3: blobs_labels and blobs_image",
        "sample_4: blobs_labels and blobs_image",
        "sample_5: blobs_labels and blobs_image",
        "and 55 more",
    )
    assert incomplete.lines == (
        "sample_1: choose a labels element",
        "sample_2: choose a labels element",
        "sample_3: choose a labels element",
        "sample_4: choose a labels element",
        "sample_5: choose a labels element",
        "and 3 more",
    )


@pytest.mark.parametrize(
    ("table_blocker", "table_tooltip_message", "expected_kind"),
    [
        ("choose_table", None, "info"),
        ("no_eligible", None, "warning"),
        ("invalid", "The table has duplicate instance ids.", "warning"),
        ("create_empty", "Enter a new table name.", "info"),
        ("create_invalid", 'Table "table" already exists. Choose a different table name.', "warning"),
    ],
)
def test_table_blocker_tone_follows_its_reason(
    table_blocker: str,
    table_tooltip_message: str | None,
    expected_kind: str,
) -> None:
    spec = _status_spec({"global": None}, table_blocker=table_blocker, table_tooltip_message=table_tooltip_message)

    assert spec.kind == expected_kind


def test_invalid_new_table_name_says_why_it_is_invalid() -> None:
    message = 'Table "table" already exists. Choose a different table name.'

    spec = _status_spec({"global": None}, table_blocker="create_invalid", table_tooltip_message=message)

    assert spec.lines == (message,)
    with pytest.raises(ValueError, match="needs the message"):
        _status_spec({"global": None}, table_blocker="create_invalid")


def test_status_card_says_the_first_thing_left_to_do_in_the_order_of_the_form() -> None:
    # A busy table throughout: the wait for it comes after everything the form asks for.
    nothing_done = {
        "has_features": False,
        "table_blocker": "choose_table",
        "has_feature_key": False,
        "table_busy_message": _TABLE_BUSY,
    }

    incomplete = _status_spec({"global": BLOCKING_REASON_CHOOSE_LABELS}, **nothing_done)
    no_features = _status_spec({"global": None}, **nothing_done)
    no_table = _status_spec(
        {"global": None}, table_blocker="choose_table", has_feature_key=False, table_busy_message=_TABLE_BUSY
    )
    no_feature_key = _status_spec({"global": None}, has_feature_key=False, table_busy_message=_TABLE_BUSY)
    table_busy = _status_spec({"global": None}, table_busy_message=_TABLE_BUSY)

    assert incomplete.title == "Batch Incomplete"
    assert (no_features.title, no_features.kind) == ("Choose Features", "info")
    assert (no_table.title, no_table.kind) == ("Batch Incomplete", "info")
    assert no_table.lines == ("Choose a table that annotates all staged labels elements.",)
    assert (no_feature_key.title, no_feature_key.kind) == ("Enter a Feature Matrix Key", "info")
    # Then the wait, before the controller's message.
    assert table_busy.title == "Table Busy"


def test_busy_table_is_a_wait_that_names_the_targets_in_the_tooltip() -> None:
    spec = _status_spec({"global": None, "aligned": None}, table_busy_message=_TABLE_BUSY)

    assert (spec.title, spec.kind) == ("Table Busy", "info")
    assert spec.lines == (_TABLE_BUSY,)
    assert spec.tooltip_message == "global: blobs_labels and blobs_image\naligned: blobs_labels and blobs_image"


def test_complete_batch_that_waits_for_a_choice_names_its_targets_in_the_tooltip() -> None:
    spec = _status_spec({"global": None, "aligned": None}, has_features=False)

    assert spec.lines == ("Add at least one intensity or morphology feature to calculate.",)
    assert spec.tooltip_message == "global: blobs_labels and blobs_image\naligned: blobs_labels and blobs_image"


def test_ready_batch_is_one_green_card_with_the_controller_message_first() -> None:
    create_table = _FeatureExtractionControllerStatus(
        message='Feature extraction: ready to create table "features_table" and calculate.',
        kind="success",
    )

    spec = _status_spec({"global": None}, controller_status=create_table)

    assert (spec.title, spec.kind) == ("Batch Ready", "success")
    assert spec.lines == (
        'Ready to create table "features_table" and calculate.',
        "global: blobs_labels and blobs_image",
    )


@pytest.mark.parametrize(
    ("kind", "expected_title"),
    [
        ("info", "Feature Extraction"),
        ("warning", "Feature Extraction Warning"),
        ("error", "Feature Extraction Error"),
    ],
)
def test_other_controller_messages_take_the_card_and_name_the_targets_in_the_tooltip(
    kind: str,
    expected_title: str,
) -> None:
    controller_status = _FeatureExtractionControllerStatus(message="Feature extraction: something to say.", kind=kind)

    spec = _status_spec({"global": None}, controller_status=controller_status)

    assert (spec.title, spec.kind) == (expected_title, kind)
    assert spec.lines == ("Something to say.",)
    assert spec.tooltip_message == "global: blobs_labels and blobs_image"


def test_ready_batch_gives_the_message_and_the_whole_names_in_the_tooltip_when_a_name_is_shortened() -> None:
    long_name = "a_coordinate_system_with_a_very_long_name"

    shortened = _status_spec({long_name: None})
    whole = _status_spec({"global": None})

    assert shortened.lines[1].startswith("a_coordinate_system_with")
    assert long_name not in shortened.lines[1]
    assert shortened.tooltip_message == f"Ready to calculate.\n{long_name}: blobs_labels and blobs_image"
    assert whole.tooltip_message is None


def test_missing_feature_matrix_key_names_the_targets_in_the_tooltip() -> None:
    spec = _status_spec({"global": None, "aligned": None}, has_feature_key=False)

    assert spec.lines == ("Enter the key to store the feature matrix under in the table.",)
    assert spec.tooltip_message == "global: blobs_labels and blobs_image\naligned: blobs_labels and blobs_image"


def test_ready_batch_without_a_bound_controller_names_its_targets() -> None:
    spec = _status_spec({"global": None}, controller_status=None)

    assert (spec.title, spec.kind) == ("Batch Ready", "success")
    assert spec.lines == ("global: blobs_labels and blobs_image",)
