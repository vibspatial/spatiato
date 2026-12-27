from __future__ import annotations

import pytest

from spatiato.widgets.feature_extraction.status_card import (
    BLOCKING_REASON_CHOOSE_IMAGE,
    BLOCKING_REASON_CHOOSE_LABELS,
    BLOCKING_REASON_SELECT_CHANNEL,
    build_feature_extraction_selection_status_card_spec,
    build_feature_extraction_status_card_entries,
)

_CHANNEL_PROBLEM = "selected images have incompatible channel names"


def _selection_spec(blocking_reasons: dict[str, str | None], **kwargs):
    coordinate_systems = tuple(blocking_reasons)
    entries = build_feature_extraction_status_card_entries(
        coordinate_systems,
        labels_names_by_coordinate_system=dict.fromkeys(coordinate_systems, "blobs_labels"),
        image_names_by_coordinate_system=dict.fromkeys(coordinate_systems, "blobs_image"),
        blocking_reasons_by_coordinate_system=blocking_reasons,
    )
    return build_feature_extraction_selection_status_card_spec(
        has_spatialdata=True,
        checked_coordinate_systems=coordinate_systems,
        entries=entries,
        **kwargs,
    )


def test_selection_status_without_spatialdata_or_coordinate_systems_is_a_next_step() -> None:
    no_sdata = build_feature_extraction_selection_status_card_spec(
        has_spatialdata=False,
        checked_coordinate_systems=(),
        entries=(),
    )
    no_coordinate_systems = build_feature_extraction_selection_status_card_spec(
        has_spatialdata=True,
        checked_coordinate_systems=(),
        entries=(),
    )

    assert no_sdata.kind == "info"
    assert no_coordinate_systems.kind == "info"


@pytest.mark.parametrize(
    "blocking_reason",
    [BLOCKING_REASON_CHOOSE_LABELS, BLOCKING_REASON_CHOOSE_IMAGE, BLOCKING_REASON_SELECT_CHANNEL],
)
def test_incomplete_batch_that_waits_for_a_choice_is_a_next_step(blocking_reason: str) -> None:
    spec = _selection_spec({"global": blocking_reason, "aligned": None})

    assert spec.title == "Batch Incomplete"
    assert spec.kind == "info"


def test_incomplete_batch_with_a_channel_problem_is_a_warning() -> None:
    spec = _selection_spec({"global": BLOCKING_REASON_CHOOSE_IMAGE, "aligned": _CHANNEL_PROBLEM})

    assert spec.title == "Batch Incomplete"
    assert spec.kind == "warning"


def test_incomplete_batch_lists_only_the_targets_left_to_complete() -> None:
    spec = _selection_spec({"global": BLOCKING_REASON_CHOOSE_LABELS, "aligned": None})

    assert spec.lines == ("global: choose a labels element",)


def test_status_card_lists_five_targets_then_counts_the_others() -> None:
    sample_names = [f"sample_{index}" for index in range(1, 61)]
    ready = _selection_spec(dict.fromkeys(sample_names))
    incomplete = _selection_spec(
        {name: BLOCKING_REASON_CHOOSE_LABELS if index < 8 else None for index, name in enumerate(sample_names)}
    )

    assert ready.title == "Batch Ready"
    assert ready.lines == (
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
    ("table_blocker", "expected_kind"),
    [("choose_table", "info"), ("no_eligible", "warning"), ("invalid", "warning"), ("create_invalid", "warning")],
)
def test_table_blocker_tone_follows_its_reason(table_blocker: str, expected_kind: str) -> None:
    spec = _selection_spec({"global": None}, table_blocker=table_blocker)

    assert spec.kind == expected_kind
