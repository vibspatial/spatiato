from __future__ import annotations

from collections.abc import Mapping, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from spatialdata import SpatialData

from spatiato.core.class_palette import GODSNOT_102, default_categorical_colors
from spatiato.core.object_classification.annotation import (
    USER_CLASS_COLORS_KEY,
    USER_CLASS_COLUMN,
    AddClass,
    AnnotationStateChange,
    ClassEdit,
    RemoveClass,
    RenameClass,
    UserClassStateChange,
    add_annotation_class,
    count_annotation_classes,
    count_predicted_classes,
    create_annotation_column,
    edit_annotation_classes,
    get_annotation_column_names,
    get_number_class_column_names,
    read_annotation_classes,
    remove_annotation_class,
    rename_annotation_class,
    set_annotation_class_for_rows,
    set_user_class_for_rows,
)
from spatiato.core.object_classification.columns import CLASSIFIER_CONFIG_KEY

TABLE_NAME = "table"


def _make_table(
    values: Sequence[int] | Sequence[str | None] | None = None,
    *,
    categories: Sequence[int] | None = None,
    colors: Sequence[str] | None = None,
) -> ad.AnnData:
    index = [f"cell_{index}" for index in range(3)]
    obs = pd.DataFrame(index=index)
    if values is not None:
        if categories is None:
            data = values.array if isinstance(values, pd.Series) else values
            obs[USER_CLASS_COLUMN] = pd.Series(data, index=index, name=USER_CLASS_COLUMN)
        else:
            obs[USER_CLASS_COLUMN] = pd.Categorical(values, categories=categories)

    table = ad.AnnData(obs=obs)
    if colors is not None:
        table.uns[USER_CLASS_COLORS_KEY] = list(colors)
    return table


def _row_mask(table: ad.AnnData, *labels: str) -> pd.Series:
    return pd.Series(table.obs.index.isin(labels), index=table.obs.index)


def _assert_user_classes(table: ad.AnnData, expected: list[int | None], categories: list[int]) -> None:
    values = table.obs[USER_CLASS_COLUMN]
    assert values.isna().tolist() == [value is None for value in expected]
    assert [None if pd.isna(value) else int(value) for value in values] == expected
    assert list(values.cat.categories) == categories


def test_set_user_class_for_rows_existing_class_preserves_valid_palette() -> None:
    colors = ["#123456"]
    table = _make_table([pd.NA, 1, pd.NA], categories=[1], colors=colors)

    state_change = set_user_class_for_rows(table, _row_mask(table, "cell_2"), 1)

    _assert_user_classes(table, [None, 1, 1], [1])
    assert table.uns[USER_CLASS_COLORS_KEY] == colors
    assert state_change == UserClassStateChange(
        user_class_changed=True,
        palette_changed=False,
    )


def test_set_user_class_for_rows_appends_new_category_and_preserves_existing_color() -> None:
    table = _make_table([pd.NA, 1, pd.NA], categories=[1], colors=["#123456"])

    state_change = set_user_class_for_rows(table, _row_mask(table, "cell_0"), 3)

    _assert_user_classes(table, [3, 1, None], [1, 3])
    assert table.uns[USER_CLASS_COLORS_KEY] == ["#123456", default_categorical_colors(2)[1]]
    assert state_change == UserClassStateChange(
        user_class_changed=True,
        palette_changed=True,
    )


def test_set_user_class_for_rows_preserves_nonascending_category_order() -> None:
    colors = ["#123456", "#654321"]
    table = _make_table([3, 1, pd.NA], categories=[3, 1], colors=colors)

    set_user_class_for_rows(table, _row_mask(table, "cell_2"), 2)

    _assert_user_classes(table, [3, 1, 2], [3, 1, 2])
    assert table.uns[USER_CLASS_COLORS_KEY] == [*colors, default_categorical_colors(3)[2]]


def test_set_user_class_for_rows_same_value_is_a_no_op() -> None:
    colors = ["#123456"]
    table = _make_table([1, pd.NA, pd.NA], categories=[1], colors=colors)

    state_change = set_user_class_for_rows(table, _row_mask(table, "cell_0"), 1)

    _assert_user_classes(table, [1, None, None], [1])
    assert table.uns[USER_CLASS_COLORS_KEY] == colors
    assert state_change == UserClassStateChange(
        user_class_changed=False,
        palette_changed=False,
    )


def test_set_user_class_for_rows_initializes_missing_column() -> None:
    table = _make_table()

    state_change = set_user_class_for_rows(table, _row_mask(table, "cell_1"), 3)

    _assert_user_classes(table, [None, 3, None], [3])
    assert table.uns[USER_CLASS_COLORS_KEY] == default_categorical_colors(1)
    assert state_change == UserClassStateChange(
        user_class_changed=True,
        palette_changed=True,
    )


def test_set_user_class_for_rows_clearing_only_labeled_object_retains_vocabulary() -> None:
    colors = ["#123456"]
    table = _make_table([pd.NA, 3, pd.NA], categories=[3], colors=colors)

    state_change = set_user_class_for_rows(table, _row_mask(table, "cell_1"), None)

    _assert_user_classes(table, [None, None, None], [3])
    assert table.uns[USER_CLASS_COLORS_KEY] == colors
    assert state_change == UserClassStateChange(
        user_class_changed=True,
        palette_changed=False,
    )


def test_set_user_class_for_rows_retains_unused_category_when_replacing_class() -> None:
    table = _make_table([pd.NA, 3, pd.NA], categories=[3], colors=["#123456"])

    set_user_class_for_rows(table, _row_mask(table, "cell_1"), 4)

    _assert_user_classes(table, [None, 4, None], [3, 4])
    assert table.uns[USER_CLASS_COLORS_KEY] == ["#123456", default_categorical_colors(2)[1]]


def test_set_user_class_for_rows_rejects_non_categorical_state() -> None:
    table = _make_table(pd.Series([2, pd.NA, pd.NA], dtype="Int64"))

    with pytest.raises(ValueError, match="categorical dtype"):
        set_user_class_for_rows(table, _row_mask(table, "cell_1"), 4)


def test_set_user_class_for_rows_rejects_legacy_class_zero() -> None:
    table = _make_table([0, 1, 0], categories=[0, 1])

    with pytest.raises(ValueError, match="positive integer"):
        set_user_class_for_rows(table, _row_mask(table, "cell_2"), 1)


def test_set_user_class_for_rows_resyncs_misaligned_palette() -> None:
    table = _make_table([pd.NA, 1, pd.NA], categories=[1], colors=["#ffffffff", "#000000ff"])

    state_change = set_user_class_for_rows(table, _row_mask(table, "cell_2"), 1)

    _assert_user_classes(table, [None, 1, 1], [1])
    assert table.uns[USER_CLASS_COLORS_KEY] == default_categorical_colors(1)
    assert state_change == UserClassStateChange(
        user_class_changed=True,
        palette_changed=True,
    )


def test_set_user_class_for_rows_rejects_non_series_row_mask() -> None:
    table = _make_table([pd.NA, 1, pd.NA], categories=[1], colors=default_categorical_colors(1))

    try:
        set_user_class_for_rows(table, [True, False, False], 2)
    except TypeError as error:
        assert "`rows` must be a boolean pandas Series" in str(error)
    else:  # pragma: no cover
        raise AssertionError("Expected non-Series row mask to be rejected.")


def test_set_user_class_for_rows_rejects_missing_row_mask_values() -> None:
    table = _make_table([pd.NA, 1, pd.NA], categories=[1], colors=default_categorical_colors(1))
    rows = pd.Series([True, pd.NA, False], index=table.obs.index, dtype="boolean")

    try:
        set_user_class_for_rows(table, rows, 2)
    except ValueError as error:
        assert "`rows` contains missing mask values" in str(error)
    else:  # pragma: no cover
        raise AssertionError("Expected missing row mask value to be rejected.")


def test_set_user_class_for_rows_rejects_non_boolean_row_mask() -> None:
    table = _make_table([pd.NA, 1, pd.NA], categories=[1], colors=default_categorical_colors(1))
    rows = pd.Series([1, 0, 0], index=table.obs.index)

    try:
        set_user_class_for_rows(table, rows, 2)
    except TypeError as error:
        assert "`rows` must be a boolean mask" in str(error)
    else:  # pragma: no cover
        raise AssertionError("Expected non-boolean row mask to be rejected.")


def _put_column(
    sdata: SpatialData,
    column_name: str,
    classes: Sequence[object],
    *,
    values_at: Mapping[int, object] | None = None,
    colors: Sequence[str] | None = None,
) -> None:
    """Put a categorical column with `classes` in the table; rows not in `values_at` are missing."""
    table = sdata[TABLE_NAME]
    values: list[object] = [pd.NA] * table.n_obs
    for position, value in (values_at or {}).items():
        values[position] = value
    table.obs[column_name] = pd.Categorical(values, categories=pd.Index(classes))
    if colors is not None:
        table.uns[f"{column_name}_colors"] = list(colors)


def _rows_at(sdata: SpatialData, *positions: int) -> pd.Series:
    table = sdata[TABLE_NAME]
    mask = np.zeros(table.n_obs, dtype=bool)
    mask[list(positions)] = True
    return pd.Series(mask, index=table.obs.index)


def _annotated(sdata: SpatialData, column_name: str) -> dict[int, str]:
    """Return the annotated rows of a column, by row position."""
    values = sdata[TABLE_NAME].obs[column_name]
    annotated: dict[int, str] = {}
    for position, value in enumerate(values):
        if not pd.isna(value):
            annotated[position] = str(value)
    return annotated


def _colors(sdata: SpatialData, column_name: str) -> list[str]:
    return list(sdata[TABLE_NAME].uns[f"{column_name}_colors"])


def test_get_annotation_column_names_lists_columns_with_class_names(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+", "other"], values_at={0: "CD8+"})
    _put_column(sdata_blobs, "no_classes_yet", pd.Index([], dtype="int64"))
    _put_column(sdata_blobs, USER_CLASS_COLUMN, [1, 2], values_at={0: 1})
    _put_column(sdata_blobs, "cd14_pred", ["CD14+", "other"], values_at={0: "CD14+"})
    _put_column(sdata_blobs, "blank", [""])
    table = sdata_blobs[TABLE_NAME]
    table.uns[CLASSIFIER_CONFIG_KEY] = {"cd14_pred": {"pred_class_column": "cd14_pred"}}
    table.obs["score"] = np.linspace(0.0, 1.0, table.n_obs)

    # The region and instance columns, the integer classes, the prediction
    # column, the empty class name and the float column are left out.
    assert get_annotation_column_names(sdata_blobs, TABLE_NAME) == ["cd8", "no_classes_yet"]


def test_get_number_class_column_names_lists_columns_whose_classes_are_all_numbers(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+", "other"], values_at={0: "CD8+"})
    _put_column(sdata_blobs, "no_classes_yet", pd.Index([], dtype="int64"))
    _put_column(sdata_blobs, USER_CLASS_COLUMN, [1, 2], values_at={0: 1})
    _put_column(sdata_blobs, "is_tumor", [False, True])
    _put_column(sdata_blobs, "user_class_pred", [1, 2], values_at={0: 1})
    table = sdata_blobs[TABLE_NAME]
    table.uns[CLASSIFIER_CONFIG_KEY] = {"user_class_pred": {"pred_class_column": "user_class_pred"}}
    table.obs["score"] = np.linspace(0.0, 1.0, table.n_obs)

    assert get_number_class_column_names(sdata_blobs, TABLE_NAME) == [USER_CLASS_COLUMN]


@pytest.mark.parametrize(
    ("column_name", "reason"),
    [
        ("missing", "the table has no such column"),
        ("region", "it is the region column"),
        ("instance_id", "it is the instance column"),
        (USER_CLASS_COLUMN, "its class 1 is not a name"),
        ("cd14_pred", "it is a prediction column"),
        ("score", "it is not categorical"),
    ],
)
def test_read_annotation_classes_refuses_columns_that_cannot_be_annotation_columns(
    sdata_blobs: SpatialData,
    column_name: str,
    reason: str,
) -> None:
    _put_column(sdata_blobs, USER_CLASS_COLUMN, [1, 2])
    _put_column(sdata_blobs, "cd14_pred", ["CD14+"])
    table = sdata_blobs[TABLE_NAME]
    table.uns[CLASSIFIER_CONFIG_KEY] = {"cd14_pred": {"pred_class_column": "cd14_pred"}}
    table.obs["score"] = np.linspace(0.0, 1.0, table.n_obs)

    with pytest.raises(ValueError, match=f"cannot be an annotation column: {reason}"):
        read_annotation_classes(sdata_blobs, TABLE_NAME, column_name)


def test_read_and_count_annotation_classes_follow_the_category_order(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["other", "CD8+", "unsure"], values_at={0: "CD8+", 1: "CD8+", 4: "other"})

    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == ["other", "CD8+", "unsure"]
    assert count_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == {"other": 1, "CD8+": 2, "unsure": 0}


def test_count_annotation_classes_of_one_region(sdata_blobs_multi_region: SpatialData) -> None:
    table = sdata_blobs_multi_region["table_multi"]
    in_region = (table.obs["region"] == "blobs_labels").to_numpy()
    classes = np.where(in_region, "CD8+", "other")
    table.obs["cd8"] = pd.Categorical(classes, categories=["other", "CD8+", "unsure"])

    counts = count_annotation_classes(sdata_blobs_multi_region, "table_multi", "cd8", region="blobs_labels")

    assert counts == {"other": 0, "CD8+": int(in_region.sum()), "unsure": 0}


def test_count_predicted_classes_has_the_classes_of_the_predictions(sdata_blobs: SpatialData) -> None:
    """ "other" was removed from the annotations after the training, and "unsure" was added."""
    _put_column(sdata_blobs, "cd8", ["CD8+", "unsure"], values_at={0: "CD8+"})
    assert count_predicted_classes(sdata_blobs, TABLE_NAME, "cd8") == {}

    predictions = {0: "CD8+", 1: "CD8+", 4: "other"}
    _put_predictions(sdata_blobs, ["CD8+", "other", "NK"], values_at=predictions, colors=default_categorical_colors(3))

    assert count_predicted_classes(sdata_blobs, TABLE_NAME, "cd8") == {"CD8+": 2, "other": 1, "NK": 0}


def test_count_predicted_classes_leaves_out_a_column_of_the_user(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"], values_at={0: "CD8+"})
    _put_predictions(
        sdata_blobs, ["CD8+"], values_at={0: "CD8+"}, colors=["#1f77b4"], entry_annotation_column="another_column"
    )

    assert count_predicted_classes(sdata_blobs, TABLE_NAME, "cd8") == {}


def test_count_predicted_classes_of_one_region(sdata_blobs_multi_region: SpatialData) -> None:
    table = sdata_blobs_multi_region["table_multi"]
    in_region = (table.obs["region"] == "blobs_labels").to_numpy()
    table.obs["cd8_pred"] = pd.Categorical(np.where(in_region, "CD8+", "other"))
    table.uns[CLASSIFIER_CONFIG_KEY] = {"cd8_pred": {"annotation_column": "cd8"}}

    counts = count_predicted_classes(sdata_blobs_multi_region, "table_multi", "cd8", region="blobs_labels")

    assert counts == {"CD8+": int(in_region.sum()), "other": 0}


def test_create_annotation_column_writes_one_class_and_no_annotation(sdata_blobs: SpatialData) -> None:
    state_change = create_annotation_column(sdata_blobs, TABLE_NAME, "cd8", "CD8+")

    assert state_change == AnnotationStateChange(annotation_changed=True, palette_changed=True)
    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == ["CD8+"]
    assert _annotated(sdata_blobs, "cd8") == {}
    assert _colors(sdata_blobs, "cd8") == default_categorical_colors(1)
    assert get_annotation_column_names(sdata_blobs, TABLE_NAME) == ["cd8"]


@pytest.mark.parametrize("column_name", ["region", "cd8"])
def test_create_annotation_column_refuses_an_existing_column(sdata_blobs: SpatialData, column_name: str) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"])

    with pytest.raises(ValueError, match=f"already has a column `{column_name}`"):
        create_annotation_column(sdata_blobs, TABLE_NAME, column_name, "CD8+")


def test_create_annotation_column_refuses_a_name_that_differs_only_in_letter_case(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"])

    with pytest.raises(ValueError, match="already has a column `cd8`.*upper and lower case"):
        create_annotation_column(sdata_blobs, TABLE_NAME, "CD8", "CD8+")
    assert "CD8" not in sdata_blobs[TABLE_NAME].obs


def test_create_annotation_column_refuses_the_name_of_a_prediction_column(sdata_blobs: SpatialData) -> None:
    sdata_blobs[TABLE_NAME].uns[CLASSIFIER_CONFIG_KEY] = {"cd8_pred": {"pred_class_column": "cd8_pred"}}

    with pytest.raises(ValueError, match="belongs to a prediction column"):
        create_annotation_column(sdata_blobs, TABLE_NAME, "cd8_pred", "CD8+")
    assert "cd8_pred" not in sdata_blobs[TABLE_NAME].obs


@pytest.mark.parametrize(
    ("column_name", "first_class", "message"),
    [
        ("", "CD8+", "A column name cannot be empty"),
        ("   ", "CD8+", "A column name cannot be empty"),
        (" cd8", "CD8+", "A column name cannot start or end with whitespace"),
        ("cd8", "", "A class name cannot be empty"),
        ("cd8", "CD8+ ", "A class name cannot start or end with whitespace"),
    ],
)
def test_create_annotation_column_refuses_empty_or_padded_names(
    sdata_blobs: SpatialData,
    column_name: str,
    first_class: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        create_annotation_column(sdata_blobs, TABLE_NAME, column_name, first_class)
    assert list(sdata_blobs[TABLE_NAME].obs.columns) == ["instance_id", "region"]


def test_create_annotation_column_refuses_a_class_that_is_not_a_string(sdata_blobs: SpatialData) -> None:
    with pytest.raises(TypeError, match="A class name must be a string"):
        create_annotation_column(sdata_blobs, TABLE_NAME, "cd8", 1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("edit", "classes", "annotated", "palette_changed"),
    [
        (AddClass("NK"), ["CD8+", "other", "NK"], {0: "CD8+", 1: "other"}, True),
        (RenameClass("other", "negative"), ["CD8+", "negative"], {0: "CD8+", 1: "negative"}, False),
        (RemoveClass("other"), ["CD8+"], {0: "CD8+"}, True),
    ],
)
def test_edit_annotation_classes_makes_each_edit(
    sdata_blobs: SpatialData,
    edit: ClassEdit,
    classes: list[str],
    annotated: dict[int, str],
    palette_changed: bool,
) -> None:
    _put_column(
        sdata_blobs,
        "cd8",
        ["CD8+", "other"],
        values_at={0: "CD8+", 1: "other"},
        colors=["#111111", "#222222"],
    )

    state_change = edit_annotation_classes(sdata_blobs, TABLE_NAME, "cd8", edit)

    assert state_change == AnnotationStateChange(annotation_changed=True, palette_changed=palette_changed)
    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == classes
    assert _annotated(sdata_blobs, "cd8") == annotated


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (AddClass("other"), 'already has a class "other"'),
        (RenameClass("CD8+", "other"), 'already has a class "other"'),
        (RemoveClass("NK"), 'has no class "NK"'),
    ],
)
def test_edit_annotation_classes_leaves_the_table_as_it_was_when_it_refuses(
    sdata_blobs: SpatialData, edit: ClassEdit, message: str
) -> None:
    _put_column(
        sdata_blobs,
        "cd8",
        ["CD8+", "other"],
        values_at={0: "CD8+", 1: "other"},
        colors=["#111111", "#222222"],
    )

    with pytest.raises(ValueError, match=message):
        edit_annotation_classes(sdata_blobs, TABLE_NAME, "cd8", edit)

    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == ["CD8+", "other"]
    assert _annotated(sdata_blobs, "cd8") == {0: "CD8+", 1: "other"}
    assert _colors(sdata_blobs, "cd8") == ["#111111", "#222222"]


def test_edit_annotation_classes_refuses_anything_but_an_edit(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"])

    with pytest.raises(TypeError, match="Unsupported edit"):
        edit_annotation_classes(sdata_blobs, TABLE_NAME, "cd8", "NK")  # type: ignore[arg-type]


def test_add_annotation_class_appends_a_class_and_a_color(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"], values_at={0: "CD8+"}, colors=["#123456"])

    state_change = add_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "other")

    assert state_change == AnnotationStateChange(annotation_changed=True, palette_changed=True)
    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == ["CD8+", "other"]
    assert _annotated(sdata_blobs, "cd8") == {0: "CD8+"}
    assert _colors(sdata_blobs, "cd8") == ["#123456", GODSNOT_102[0]]


def test_add_annotation_class_gives_a_column_without_classes_its_first_class(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", pd.Index([], dtype="int64"))

    add_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "CD8+")

    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == ["CD8+"]
    assert _colors(sdata_blobs, "cd8") == default_categorical_colors(1)


def test_add_annotation_class_after_a_removal_takes_the_free_color(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["a", "b", "c"], colors=default_categorical_colors(3))
    remove_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "b")

    add_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "d")

    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == ["a", "c", "d"]
    assert _colors(sdata_blobs, "cd8") == [GODSNOT_102[0], GODSNOT_102[2], GODSNOT_102[1]]


def test_add_annotation_class_refuses_a_class_the_column_has(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"])

    with pytest.raises(ValueError, match='already has a class "CD8\\+"'):
        add_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "CD8+")


def test_add_annotation_class_refuses_a_column_with_integer_classes(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, USER_CLASS_COLUMN, [1])

    with pytest.raises(ValueError, match="its class 1 is not a name"):
        add_annotation_class(sdata_blobs, TABLE_NAME, USER_CLASS_COLUMN, "CD8+")
    assert list(sdata_blobs[TABLE_NAME].obs[USER_CLASS_COLUMN].cat.categories) == [1]


def test_remove_annotation_class_without_rows_keeps_the_annotations(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+", "unsure", "other"], values_at={0: "CD8+", 2: "other"})

    state_change = remove_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "unsure")

    assert state_change == AnnotationStateChange(annotation_changed=True, palette_changed=True)
    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == ["CD8+", "other"]
    assert _annotated(sdata_blobs, "cd8") == {0: "CD8+", 2: "other"}
    assert _colors(sdata_blobs, "cd8") == [GODSNOT_102[0], GODSNOT_102[2]]


def test_remove_annotation_class_clears_the_rows_that_have_it(sdata_blobs: SpatialData) -> None:
    _put_column(
        sdata_blobs,
        "cd8",
        ["CD8+", "other"],
        values_at={0: "CD8+", 1: "CD8+", 2: "other"},
        colors=["#111111", "#222222"],
    )

    remove_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "CD8+")

    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == ["other"]
    assert _annotated(sdata_blobs, "cd8") == {2: "other"}
    assert _colors(sdata_blobs, "cd8") == ["#222222"]


def test_remove_annotation_class_can_remove_the_last_class(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"], values_at={0: "CD8+"})

    remove_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "CD8+")

    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == []
    assert _annotated(sdata_blobs, "cd8") == {}
    assert _colors(sdata_blobs, "cd8") == []
    assert get_annotation_column_names(sdata_blobs, TABLE_NAME) == ["cd8"]


def test_remove_annotation_class_refuses_a_class_the_column_does_not_have(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"])

    with pytest.raises(ValueError, match='has no class "other"'):
        remove_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "other")


def test_rename_annotation_class_keeps_place_color_and_rows(sdata_blobs: SpatialData) -> None:
    _put_column(
        sdata_blobs,
        "cd8",
        ["CD8+", "other"],
        values_at={0: "CD8+", 1: "other"},
        colors=["#111111", "#222222"],
    )

    state_change = rename_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "CD8+", "CD8 positive")

    assert state_change == AnnotationStateChange(annotation_changed=True, palette_changed=False)
    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == ["CD8 positive", "other"]
    assert _annotated(sdata_blobs, "cd8") == {0: "CD8 positive", 1: "other"}
    assert _colors(sdata_blobs, "cd8") == ["#111111", "#222222"]


def test_remove_annotation_class_keeps_the_order_and_colors_of_the_others(sdata_blobs: SpatialData) -> None:
    # pandas sorts the remaining categories when it removes one itself.
    _put_column(
        sdata_blobs,
        "cd8",
        ["a", "c", "b"],
        values_at={0: "c", 1: "b"},
        colors=["#111111", "#222222", "#333333"],
    )

    remove_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "a")

    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == ["c", "b"]
    assert _colors(sdata_blobs, "cd8") == ["#222222", "#333333"]
    assert _annotated(sdata_blobs, "cd8") == {0: "c", 1: "b"}


def test_rename_annotation_class_to_its_own_name_changes_nothing(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"], values_at={0: "CD8+"}, colors=["#111111"])

    state_change = rename_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "CD8+", "CD8+")

    assert state_change == AnnotationStateChange(annotation_changed=False, palette_changed=False)
    assert _annotated(sdata_blobs, "cd8") == {0: "CD8+"}


def test_rename_annotation_class_refuses_a_name_in_use(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+", "other"], values_at={0: "CD8+", 1: "other"})

    with pytest.raises(ValueError, match='already has a class "other"'):
        rename_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "CD8+", "other")
    assert _annotated(sdata_blobs, "cd8") == {0: "CD8+", 1: "other"}


@pytest.mark.parametrize(
    ("class_name", "new_class_name", "error", "message"),
    [
        ("missing", "x", ValueError, 'has no class "missing"'),
        ("CD8+", "", ValueError, "A class name cannot be empty"),
        ("CD8+", " CD8", ValueError, "A class name cannot start or end with whitespace"),
        ("CD8+", 2, TypeError, "A class name must be a string"),
    ],
)
def test_rename_annotation_class_refuses_invalid_names(
    sdata_blobs: SpatialData,
    class_name: str,
    new_class_name: object,
    error: type[Exception],
    message: str,
) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"])

    with pytest.raises(error, match=message):
        rename_annotation_class(sdata_blobs, TABLE_NAME, "cd8", class_name, new_class_name)  # type: ignore[arg-type]
    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == ["CD8+"]


def test_rename_annotation_class_replaces_colors_that_do_not_line_up(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+", "other"], colors=["#111111"])

    state_change = rename_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "other", "rest")

    assert state_change == AnnotationStateChange(annotation_changed=True, palette_changed=True)
    assert _colors(sdata_blobs, "cd8") == default_categorical_colors(2)


def _put_predictions(
    sdata: SpatialData,
    classes: Sequence[str],
    *,
    values_at: Mapping[int, str],
    colors: Sequence[str],
    entry_annotation_column: str | None = "cd8",
) -> None:
    """Put `cd8_pred` with confidence 0.5 on its predicted rows; its entry records `entry_annotation_column`."""
    _put_column(sdata, "cd8_pred", classes, values_at=values_at, colors=colors)
    table = sdata[TABLE_NAME]
    confidences = np.full(table.n_obs, np.nan)
    confidences[list(values_at)] = 0.5
    table.obs["cd8_pred_confidence"] = confidences
    table.uns[CLASSIFIER_CONFIG_KEY] = {"cd8_pred": {"annotation_column": entry_annotation_column}}


def _confident_rows(sdata: SpatialData) -> list[int]:
    confidences = sdata[TABLE_NAME].obs["cd8_pred_confidence"]
    return [position for position, value in enumerate(confidences) if not pd.isna(value)]


def test_rename_annotation_class_renames_it_in_the_prediction_column(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+", "other"], values_at={0: "CD8+"}, colors=["#111111", "#222222"])
    _put_predictions(
        sdata_blobs,
        ["CD8+", "other"],
        values_at={0: "CD8+", 1: "CD8+", 2: "other"},
        colors=["#111111", "#222222"],
    )

    state_change = rename_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "CD8+", "CD8 positive")

    assert state_change == AnnotationStateChange(
        annotation_changed=True,
        palette_changed=False,
        prediction_changed=True,
    )
    assert list(sdata_blobs[TABLE_NAME].obs["cd8_pred"].cat.categories) == ["CD8 positive", "other"]
    assert _annotated(sdata_blobs, "cd8_pred") == {0: "CD8 positive", 1: "CD8 positive", 2: "other"}
    assert _colors(sdata_blobs, "cd8_pred") == ["#111111", "#222222"]
    assert _confident_rows(sdata_blobs) == [0, 1, 2]


@pytest.mark.parametrize("entry_annotation_column", [None, "cd14"])
def test_rename_annotation_class_leaves_a_prediction_column_of_another_column_alone(
    sdata_blobs: SpatialData,
    entry_annotation_column: str | None,
) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"], values_at={0: "CD8+"})
    _put_predictions(
        sdata_blobs,
        ["CD8+"],
        values_at={1: "CD8+"},
        colors=["#111111"],
        entry_annotation_column=entry_annotation_column,
    )

    state_change = rename_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "CD8+", "CD8 positive")

    assert state_change == AnnotationStateChange(annotation_changed=True, palette_changed=True)
    assert list(sdata_blobs[TABLE_NAME].obs["cd8_pred"].cat.categories) == ["CD8+"]


def test_rename_annotation_class_leaves_predictions_without_the_class_alone(sdata_blobs: SpatialData) -> None:
    # "new" was added after the last training, so no prediction has it.
    _put_column(sdata_blobs, "cd8", ["CD8+", "new"], colors=["#111111", "#333333"])
    _put_predictions(sdata_blobs, ["CD8+"], values_at={1: "CD8+"}, colors=["#111111"])

    state_change = rename_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "new", "CD14+")

    assert state_change == AnnotationStateChange(annotation_changed=True, palette_changed=False)
    assert list(sdata_blobs[TABLE_NAME].obs["cd8_pred"].cat.categories) == ["CD8+"]


def test_rename_annotation_class_to_a_removed_class_clears_its_stale_predictions(sdata_blobs: SpatialData) -> None:
    # "other" was removed from the annotations after the last training, so
    # the predictions still have it.
    _put_column(sdata_blobs, "cd8", ["CD8+"], values_at={0: "CD8+"}, colors=["#111111"])
    _put_predictions(
        sdata_blobs,
        ["CD8+", "other"],
        values_at={0: "CD8+", 1: "other", 2: "other"},
        colors=["#111111", "#222222"],
    )

    state_change = rename_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "CD8+", "other")

    assert state_change == AnnotationStateChange(
        annotation_changed=True,
        palette_changed=False,
        prediction_changed=True,
        prediction_confidence_changed=True,
        prediction_palette_changed=True,
    )
    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == ["other"]
    assert list(sdata_blobs[TABLE_NAME].obs["cd8_pred"].cat.categories) == ["other"]
    assert _annotated(sdata_blobs, "cd8_pred") == {0: "other"}
    assert _colors(sdata_blobs, "cd8_pred") == ["#111111"]
    assert _confident_rows(sdata_blobs) == [0]


def test_rename_annotation_class_that_was_never_predicted_clears_the_stale_predictions_of_its_new_name(
    sdata_blobs: SpatialData,
) -> None:
    # After the last training, "z" was removed and "new" added. The other
    # classes are not in alphabetical order, and keep their order and colors.
    _put_column(sdata_blobs, "cd8", ["b", "a", "new"], colors=["#111111", "#222222", "#444444"])
    _put_predictions(
        sdata_blobs,
        ["z", "b", "a"],
        values_at={0: "b", 1: "z", 2: "a"},
        colors=["#333333", "#111111", "#222222"],
    )

    state_change = rename_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "new", "z")

    assert state_change == AnnotationStateChange(
        annotation_changed=True,
        palette_changed=False,
        prediction_changed=True,
        prediction_confidence_changed=True,
        prediction_palette_changed=True,
    )
    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == ["b", "a", "z"]
    assert _colors(sdata_blobs, "cd8") == ["#111111", "#222222", "#444444"]
    assert list(sdata_blobs[TABLE_NAME].obs["cd8_pred"].cat.categories) == ["b", "a"]
    assert _annotated(sdata_blobs, "cd8_pred") == {0: "b", 2: "a"}
    assert _colors(sdata_blobs, "cd8_pred") == ["#111111", "#222222"]
    assert _confident_rows(sdata_blobs) == [0, 2]


@pytest.mark.parametrize(
    ("class_name", "color"),
    [
        # The predictions still have "other" in the second default color.
        ("unsure", GODSNOT_102[2]),
        # "other" itself gets that color back.
        ("other", GODSNOT_102[1]),
    ],
)
def test_add_annotation_class_leaves_the_color_of_a_removed_class_to_its_predictions(
    sdata_blobs: SpatialData,
    class_name: str,
    color: str,
) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+", "other"], colors=default_categorical_colors(2))
    _put_predictions(
        sdata_blobs,
        ["CD8+", "other"],
        values_at={0: "CD8+", 1: "other"},
        colors=default_categorical_colors(2),
    )
    remove_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "other")

    state_change = add_annotation_class(sdata_blobs, TABLE_NAME, "cd8", class_name)

    assert state_change == AnnotationStateChange(annotation_changed=True, palette_changed=True)
    assert _colors(sdata_blobs, "cd8") == [GODSNOT_102[0], color]
    assert _annotated(sdata_blobs, "cd8_pred") == {0: "CD8+", 1: "other"}
    assert _colors(sdata_blobs, "cd8_pred") == default_categorical_colors(2)


@pytest.mark.parametrize(
    ("first_class", "entry_annotation_column", "color"),
    [
        # A predicted class has the first default color.
        ("unsure", "cd8", GODSNOT_102[2]),
        # A predicted class has the same color in the annotations.
        ("other", "cd8", GODSNOT_102[1]),
        # The predictions belong to another annotation column.
        ("unsure", "cd14", GODSNOT_102[0]),
    ],
)
def test_create_annotation_column_takes_the_colors_of_its_predictions_into_account(
    sdata_blobs: SpatialData,
    first_class: str,
    entry_annotation_column: str,
    color: str,
) -> None:
    # A classifier was applied to a table without annotations.
    _put_predictions(
        sdata_blobs,
        ["CD8+", "other"],
        values_at={0: "CD8+", 1: "other"},
        colors=default_categorical_colors(2),
        entry_annotation_column=entry_annotation_column,
    )

    create_annotation_column(sdata_blobs, TABLE_NAME, "cd8", first_class)

    assert _colors(sdata_blobs, "cd8") == [color]
    assert _annotated(sdata_blobs, "cd8_pred") == {0: "CD8+", 1: "other"}
    assert _colors(sdata_blobs, "cd8_pred") == default_categorical_colors(2)


def test_add_annotation_class_does_not_take_a_prediction_color_another_class_has(sdata_blobs: SpatialData) -> None:
    # The predictions still have "other", in the color "CD8+" has now.
    _put_column(sdata_blobs, "cd8", ["CD8+"], colors=["#1ce6ff"])
    _put_predictions(sdata_blobs, ["other"], values_at={0: "other"}, colors=["#1CE6FF"])

    add_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "other")

    assert _colors(sdata_blobs, "cd8") == ["#1ce6ff", GODSNOT_102[0]]


def test_add_annotation_class_ignores_the_colors_of_a_column_that_is_not_its_predictions(
    sdata_blobs: SpatialData,
) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"], colors=default_categorical_colors(1))
    _put_predictions(
        sdata_blobs,
        ["other"],
        values_at={0: "other"},
        colors=[GODSNOT_102[1]],
        entry_annotation_column="cd14",
    )

    add_annotation_class(sdata_blobs, TABLE_NAME, "cd8", "unsure")

    assert _colors(sdata_blobs, "cd8") == default_categorical_colors(2)


def test_set_annotation_class_for_rows_assigns_and_clears_classes(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+", "other"], values_at={0: "CD8+"}, colors=["#111111", "#222222"])

    assigned = set_annotation_class_for_rows(sdata_blobs, TABLE_NAME, "cd8", _rows_at(sdata_blobs, 1, 2), "other")
    cleared = set_annotation_class_for_rows(sdata_blobs, TABLE_NAME, "cd8", _rows_at(sdata_blobs, 0), None)

    assert assigned == AnnotationStateChange(annotation_changed=True, palette_changed=False)
    assert cleared == AnnotationStateChange(annotation_changed=True, palette_changed=False)
    assert _annotated(sdata_blobs, "cd8") == {1: "other", 2: "other"}
    assert read_annotation_classes(sdata_blobs, TABLE_NAME, "cd8") == ["CD8+", "other"]
    assert _colors(sdata_blobs, "cd8") == ["#111111", "#222222"]


@pytest.mark.parametrize(
    ("positions", "class_name"),
    [
        ((), "CD8+"),
        ((0,), "CD8+"),
        ((1,), None),
    ],
)
def test_set_annotation_class_for_rows_without_effect_changes_nothing(
    sdata_blobs: SpatialData,
    positions: tuple[int, ...],
    class_name: str | None,
) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"], values_at={0: "CD8+"}, colors=["#111111"])

    state_change = set_annotation_class_for_rows(
        sdata_blobs,
        TABLE_NAME,
        "cd8",
        _rows_at(sdata_blobs, *positions),
        class_name,
    )

    assert state_change == AnnotationStateChange(annotation_changed=False, palette_changed=False)
    assert _annotated(sdata_blobs, "cd8") == {0: "CD8+"}


def test_set_annotation_class_for_rows_refuses_a_class_the_column_does_not_have(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"])

    with pytest.raises(ValueError, match='has no class "other"'):
        set_annotation_class_for_rows(sdata_blobs, TABLE_NAME, "cd8", _rows_at(sdata_blobs, 0), "other")
    assert _annotated(sdata_blobs, "cd8") == {}


def test_set_annotation_class_for_rows_replaces_colors_that_do_not_line_up(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"], colors=["#111111", "#222222"])

    state_change = set_annotation_class_for_rows(sdata_blobs, TABLE_NAME, "cd8", _rows_at(sdata_blobs, 3), "CD8+")

    assert state_change == AnnotationStateChange(annotation_changed=True, palette_changed=True)
    assert _colors(sdata_blobs, "cd8") == default_categorical_colors(1)


def test_set_annotation_class_for_rows_refuses_a_row_mask_that_is_not_a_series(sdata_blobs: SpatialData) -> None:
    _put_column(sdata_blobs, "cd8", ["CD8+"])

    with pytest.raises(TypeError, match="`rows` must be a boolean pandas Series"):
        set_annotation_class_for_rows(sdata_blobs, TABLE_NAME, "cd8", [True], "CD8+")  # type: ignore[arg-type]
