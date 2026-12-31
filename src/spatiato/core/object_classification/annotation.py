"""Object Classification annotation columns: their classes and the annotated rows.

An annotation column is a categorical `obs` column whose categories are the
class names, with its colors in `uns[f"{column}_colors"]`, aligned to the
categories. The class list is the categories, so a class can exist before a row
has it; a row without a class is missing (`pd.NA`).

The functions change the table in memory only. Their caller publishes the
changed table paths and writes the table.

`docs/development/annotation_columns.md` has the contract between an
annotation column, its classes, their colors and its predictions. Read it
before changing what an edit does to any of them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba

from spatiato.core.class_palette import (
    default_categorical_colors,
    extend_categorical_palette,
    next_unused_default_color,
    normalize_class_values,
    normalize_color_sequence,
    resolve_table_categorical_palette,
)
from spatiato.core.object_classification.columns import (
    CLASSIFIER_CONFIG_KEY,
    prediction_column,
    prediction_confidence_column,
)
from spatiato.core.spatialdata import SpatialDataTableMetadata, get_table, get_table_metadata

if TYPE_CHECKING:
    from anndata import AnnData
    from spatialdata import SpatialData

USER_CLASS_COLUMN = "user_class"
USER_CLASS_COLORS_KEY = f"{USER_CLASS_COLUMN}_colors"


@dataclass(frozen=True)
class UserClassStateChange:
    """Describe the effective user-class column and palette mutations."""

    user_class_changed: bool
    palette_changed: bool

    @property
    def changed(self) -> bool:
        return self.user_class_changed or self.palette_changed


def _to_user_class_values(values: pd.Series) -> pd.Series:
    return normalize_class_values(values, column_name=USER_CLASS_COLUMN)


def set_user_class_for_rows(
    table: AnnData,
    rows: pd.Series,
    class_id: int | None,
) -> UserClassStateChange:
    """Assign or clear a user class for selected observation rows.

    Parameters
    ----------
    table
        AnnData table whose in-memory ``user_class`` column and companion
        ``user_class_colors`` palette may be mutated.
    rows
        Boolean Series selecting rows by ``table.obs`` index. The mask is
        aligned to the current observation index before assignment.
    class_id
        Positive non-boolean integer to assign, or ``None`` to remove the
        annotation by assigning ``pd.NA``.

    Returns
    -------
    UserClassStateChange
        Flags identifying whether the ``user_class`` observation column and
        its stored palette changed.

    Raises
    ------
    TypeError
        If ``rows`` is not a Boolean pandas Series.
    ValueError
        If ``class_id`` is not a positive integer, the row mask contains
        missing values, or an existing ``user_class`` column violates the
        positive-integer categorical contract.

    Notes
    -----
    This function mutates only the in-memory AnnData table. Its caller owns
    dirty-state publication and persistence. An empty selection, clearing an
    absent column, or assigning values already present is a no-op.
    """
    if class_id is not None:
        if isinstance(class_id, (bool, np.bool_)) or not isinstance(class_id, Integral) or class_id <= 0:
            raise ValueError("Class ids must be positive integers.")
        class_id = int(class_id)

    row_mask = _coerce_row_mask(rows, table.obs.index)
    if not bool(row_mask.any()):
        return UserClassStateChange(
            user_class_changed=False,
            palette_changed=False,
        )

    if USER_CLASS_COLUMN not in table.obs:
        if class_id is None:
            return UserClassStateChange(
                user_class_changed=False,
                palette_changed=False,
            )

        replacement = pd.Series(
            pd.Categorical([pd.NA] * table.n_obs, categories=[class_id]),
            index=table.obs.index,
            name=USER_CLASS_COLUMN,
        )
        replacement.loc[row_mask] = class_id
        table.obs[USER_CLASS_COLUMN] = replacement
        table.uns[USER_CLASS_COLORS_KEY] = default_categorical_colors(1)
        return UserClassStateChange(
            user_class_changed=True,
            palette_changed=True,
        )

    user_class = table.obs[USER_CLASS_COLUMN]
    categories = _read_user_class_categories(user_class)

    selected_values = user_class.loc[row_mask]
    if class_id is None and bool(selected_values.isna().all()):
        return UserClassStateChange(
            user_class_changed=False,
            palette_changed=False,
        )
    if class_id is not None and bool(selected_values.eq(class_id).all()):
        return UserClassStateChange(
            user_class_changed=False,
            palette_changed=False,
        )

    _, resolved_palette = resolve_table_categorical_palette(
        table=table,
        column_name=USER_CLASS_COLUMN,
        categories=categories,
    )
    next_categories = list(categories)
    replacement = user_class.copy()
    if class_id is not None and class_id not in categories:
        next_categories.append(class_id)
        replacement = replacement.cat.add_categories([class_id])

    replacement.loc[row_mask] = pd.NA if class_id is None else class_id
    next_palette = extend_categorical_palette(
        resolved_palette,
        current_categories=categories,
        next_categories=next_categories,
    )
    stored_palette = normalize_color_sequence(table.uns.get(USER_CLASS_COLORS_KEY))
    palette_changed = stored_palette != next_palette

    table.obs[USER_CLASS_COLUMN] = replacement
    if palette_changed:
        table.uns[USER_CLASS_COLORS_KEY] = next_palette
    return UserClassStateChange(
        user_class_changed=True,
        palette_changed=palette_changed,
    )


def _coerce_row_mask(rows: pd.Series, index: pd.Index) -> pd.Series:
    if not isinstance(rows, pd.Series):
        raise TypeError("`rows` must be a boolean pandas Series aligned to table.obs.")

    row_mask = rows.reindex(index, fill_value=False)
    if row_mask.isna().any():
        raise ValueError("`rows` contains missing mask values.")

    if row_mask.dtype != bool and str(row_mask.dtype) != "boolean":
        raise TypeError("`rows` must be a boolean mask.")

    return row_mask.astype(bool)


def _read_user_class_categories(values: pd.Series) -> list[int]:
    if not isinstance(values.dtype, pd.CategoricalDtype):
        raise ValueError(
            f"`{USER_CLASS_COLUMN}` must use a categorical dtype with positive integer categories before annotation."
        )

    categories: list[int] = []
    for category in values.cat.categories:
        if isinstance(category, (bool, np.bool_)) or not isinstance(category, (int, np.integer)) or int(category) <= 0:
            raise ValueError(
                f"`{USER_CLASS_COLUMN}` must use a categorical dtype with positive integer categories before "
                "annotation."
            )
        categories.append(int(category))

    return categories


@dataclass(frozen=True)
class AnnotationStateChange:
    """Which parts of the table an edit of an annotation column changed.

    Every function that edits an annotation column returns one. For an
    annotation column `cd8`, the flags stand for::

        annotation_changed              obs["cd8"]
        palette_changed                 uns["cd8_colors"]
        prediction_changed              obs["cd8_pred"]
        prediction_confidence_changed   obs["cd8_pred_confidence"]
        prediction_palette_changed      uns["cd8_pred_colors"]

    What each edit changes, when the stored colors fit the classes (colors
    that do not are replaced too)::

        edit                             cd8   colors   cd8_pred   confidence   pred colors
        create the column                yes   yes      -          -            -
        give rows a class                yes   -        -          -            -
        add a class                      yes   yes      -          -            -
        remove a class                   yes   yes      -          -            -
        rename CD8+ to "CD8 T cell"      yes   -        yes        -            -
        rename CD8+ to a leftover name   yes   -        yes        yes          yes

    `cd8` counts as changed when its rows or its list of classes change.
    Adding a class changes only the list, because no row has the class yet::

                               before               after adding "unsure"
        cd8, rows              CD8+, other, CD8+    CD8+, other, CD8+       same
        cd8, list of classes   CD8+, other          CD8+, other, unsure     changed
        cd8_colors             red, blue            red, blue, green        changed

    Only renaming a class can change the predictions: the class stays the
    same, so its predictions get the new name too. Adding or removing a class
    reaches the predictions at the next training.

    A leftover name is that of a class removed from the annotations, which
    the predictions still have from an earlier training. Its predictions are
    cleared first, with their confidences and the color of the class.
    Otherwise they would seem to belong to the renamed class.
    """

    annotation_changed: bool
    palette_changed: bool
    prediction_changed: bool = False
    prediction_confidence_changed: bool = False
    prediction_palette_changed: bool = False

    @property
    def changed(self) -> bool:
        return (
            self.annotation_changed
            or self.palette_changed
            or self.prediction_changed
            or self.prediction_confidence_changed
            or self.prediction_palette_changed
        )


@dataclass(frozen=True)
class _PredictionRename:
    """The prediction columns and colors after a class is renamed in them; `None` for what stays."""

    pred_class: pd.Series
    pred_confidence: pd.Series | None
    palette: list[str] | None


_NO_ANNOTATION_CHANGE = AnnotationStateChange(annotation_changed=False, palette_changed=False)


def get_annotation_column_names(sdata: SpatialData, table_name: str) -> list[str]:
    """Return the columns of a table that can be annotation columns, in table order.

    An annotation column is a categorical column whose categories are class
    names, or that has no categories yet. The region and instance columns are
    not, nor is a prediction column: a column with an entry in
    `uns["classifier_config"]`. A column with integer classes is not one
    either.
    """
    table = get_table(sdata, table_name)
    metadata = get_table_metadata(sdata, table_name)
    column_names: list[str] = []
    for column_name in table.obs.columns:
        if not isinstance(column_name, str):
            continue
        if _annotation_column_problem(table, metadata, column_name) is None:
            column_names.append(column_name)
    return column_names


def get_number_class_column_names(sdata: SpatialData, table_name: str) -> list[str]:
    """Return the categorical columns whose classes are all numbers, in table order.

    They are not annotation columns (`get_annotation_column_names(...)`), but
    look like one, such as the integer `user_class` of earlier versions. A
    widget names them, so that the user knows why it does not offer them.
    """
    table = get_table(sdata, table_name)
    metadata = get_table_metadata(sdata, table_name)
    column_names: list[str] = []
    for column_name in table.obs.columns:
        if not isinstance(column_name, str) or column_name in (metadata.region_key, metadata.instance_key):
            continue
        if is_prediction_column(table, column_name):
            continue
        dtype = table.obs[column_name].dtype
        if not isinstance(dtype, pd.CategoricalDtype) or len(dtype.categories) == 0:
            continue
        # pandas counts true and false as numbers too.
        classes_dtype = dtype.categories.dtype
        if pd.api.types.is_numeric_dtype(classes_dtype) and not pd.api.types.is_bool_dtype(classes_dtype):
            column_names.append(column_name)
    return column_names


def read_annotation_classes(sdata: SpatialData, table_name: str, column_name: str) -> list[str]:
    """Return the classes of an annotation column, in category order.

    Raises
    ------
    ValueError
        If the column cannot be an annotation column
        (`get_annotation_column_names(...)`).
    """
    _, _, classes = _read_annotation_column(sdata, table_name, column_name)
    return classes


def count_annotation_classes(
    sdata: SpatialData, table_name: str, column_name: str, *, region: str | None = None
) -> dict[str, int]:
    """Return how many rows have each class of an annotation column.

    Counts the rows of the whole table, or with `region` only the rows of that
    element. The classes are in category order, and a class that no row has
    counts 0.
    """
    table, values, classes = _read_annotation_column(sdata, table_name, column_name)
    if region is not None:
        values = values[table.obs[get_table_metadata(sdata, table_name).region_key] == region]
    counts = values.value_counts(sort=False, dropna=True)
    return {class_name: int(counts[class_name]) for class_name in classes}


def count_predicted_classes(
    sdata: SpatialData, table_name: str, column_name: str, *, region: str | None = None
) -> dict[str, int]:
    """Return for how many rows the annotation column's predictions have each class.

    Counts the rows of the whole table, or with `region` only the rows of that
    element. Annotated rows are predicted too, so they are included.

    The classes are those of the prediction column, which can differ from
    those of the annotation column. For example, after "other" is removed
    from the annotations and "unsure" is added::

        count_annotation_classes(...)    {"CD8+": 120, "unsure": 0}
        count_predicted_classes(...)     {"CD8+": 58217, "other": 331402}

    Empty when the annotation column has no predictions. A column with the
    name of its prediction column that is the user's own is not counted.
    """
    table = get_table(sdata, table_name)
    values = _own_prediction_values(table, column_name)
    if values is None:
        return {}
    if region is not None:
        values = values[table.obs[get_table_metadata(sdata, table_name).region_key] == region]
    counts = values.value_counts(sort=False, dropna=True)
    return {class_name: int(counts[class_name]) for class_name in values.cat.categories}


def create_annotation_column(
    sdata: SpatialData,
    table_name: str,
    column_name: str,
    first_class: str,
) -> AnnotationStateChange:
    """Add an annotation column with one class, `first_class`, and no annotated row.

    The caller names the first class together with the column, so that the user
    has a class to annotate with right away. For example, a new column `cd8`
    with the first class `CD8+`::

        classes   CD8+
        colors    yellow
        rows      all without a class

    `first_class` gets its color by the rule of `add_annotation_class(...)`:
    the table can already have predictions for this column, from an exported
    classifier. Without them, it gets the first default color.

    Raises
    ------
    ValueError
        If the table already has the column, or one whose name differs only in
        upper and lower case, which SpatialData cannot save; if the name
        belongs to a prediction column; or if a name is empty or starts or
        ends with whitespace.
    """
    _validate_new_name(column_name, kind="column")
    _validate_new_name(first_class, kind="class")
    table = get_table(sdata, table_name)
    if column_name in table.obs.columns:
        raise ValueError(f"Table `{table_name}` already has a column `{column_name}`.")
    for existing_name in table.obs.columns:
        if str(existing_name).lower() == column_name.lower():
            raise ValueError(
                f"Table `{table_name}` already has a column `{existing_name}`. SpatialData cannot save two columns "
                "whose names differ only in upper and lower case."
            )
    if is_prediction_column(table, column_name):
        raise ValueError(
            f"Column name `{column_name}` belongs to a prediction column of table `{table_name}`, "
            "in `uns['classifier_config']`."
        )

    values = pd.Series(
        pd.Categorical([pd.NA] * table.n_obs, categories=[first_class]),
        index=table.obs.index,
        name=column_name,
    )
    color = new_class_color(table, column_name, first_class, [])
    _store_annotation_column(table, column_name, values, [color])
    return AnnotationStateChange(annotation_changed=True, palette_changed=True)


@dataclass(frozen=True)
class AddClass:
    """Add a class to an annotation column (`add_annotation_class(...)`)."""

    class_name: str


@dataclass(frozen=True)
class RenameClass:
    """Rename a class of an annotation column (`rename_annotation_class(...)`)."""

    class_name: str
    new_class_name: str


@dataclass(frozen=True)
class RemoveClass:
    """Remove a class from an annotation column (`remove_annotation_class(...)`)."""

    class_name: str


ClassEdit = AddClass | RenameClass | RemoveClass


def edit_annotation_classes(
    sdata: SpatialData,
    table_name: str,
    column_name: str,
    edit: ClassEdit,
) -> AnnotationStateChange:
    """Change the list of classes of an annotation column with one edit.

    The edits, for a column with the classes CD8+ and other::

        edit                               classes after
        AddClass("NK")                     CD8+, other, NK
        RenameClass("other", "negative")   CD8+, negative
        RemoveClass("other")               CD8+

    Every edit keeps to the same contract:

    - It changes the table in memory, and returns which parts changed. The
      caller publishes those.
    - An edit that is not possible, such as adding a class the column already
      has, raises `ValueError` with the reason for the user. The table then
      stays as it was.
    - Whether the user has to confirm is up to the caller. Removing a class
      also clears it on the rows that have it (`count_annotation_classes(...)`).

    Not among the edits are creating the column with its first class
    (`create_annotation_column(...)`), and giving rows a class
    (`set_annotation_class_for_rows(...)`), which leaves the list as it is.
    """
    match edit:
        case AddClass(class_name):
            return add_annotation_class(sdata, table_name, column_name, class_name)
        case RenameClass(class_name, new_class_name):
            return rename_annotation_class(sdata, table_name, column_name, class_name, new_class_name)
        case RemoveClass(class_name):
            return remove_annotation_class(sdata, table_name, column_name, class_name)
        case _:
            raise TypeError(f"Unsupported edit of the classes: {edit!r}.")


def add_annotation_class(
    sdata: SpatialData,
    table_name: str,
    column_name: str,
    class_name: str,
) -> AnnotationStateChange:
    """Add a class to the end of an annotation column's classes.

    The class gets the first default color that no class has, neither in the
    annotation column nor in its prediction column. The prediction column can
    still have a class that was removed from the annotations, until the next
    training. When it still has a class named `class_name`, the class gets the
    color it has there, unless another annotation class has that color.

    Raises
    ------
    ValueError
        If the column already has the class, or if the name is empty or starts
        or ends with whitespace.
    """
    table, values, classes = _read_annotation_column(sdata, table_name, column_name)
    _validate_new_name(class_name, kind="class")
    if class_name in classes:
        raise ValueError(f'Column `{column_name}` already has a class "{class_name}".')

    _, palette = resolve_table_categorical_palette(table=table, column_name=column_name, categories=classes)
    color = new_class_color(table, column_name, class_name, palette)
    replacement = values.cat.set_categories([*classes, class_name])
    _store_annotation_column(table, column_name, replacement, [*palette, color])
    return AnnotationStateChange(annotation_changed=True, palette_changed=True)


def remove_annotation_class(
    sdata: SpatialData,
    table_name: str,
    column_name: str,
    class_name: str,
) -> AnnotationStateChange:
    """Remove a class from an annotation column, with its color.

    The rows that have the class lose their annotation. The caller asks the
    user first when rows have it (`count_annotation_classes(...)`). The
    colors of the other classes stay as they are.

    Raises
    ------
    ValueError
        If the column has no such class.
    """
    table, values, classes = _read_annotation_column(sdata, table_name, column_name)
    position = _require_annotation_class(classes, class_name, column_name=column_name)

    _, palette = resolve_table_categorical_palette(table=table, column_name=column_name, categories=classes)
    replacement = _remove_class_in_order(values, class_name)
    _store_annotation_column(table, column_name, replacement, [*palette[:position], *palette[position + 1 :]])
    return AnnotationStateChange(annotation_changed=True, palette_changed=True)


def rename_annotation_class(
    sdata: SpatialData,
    table_name: str,
    column_name: str,
    class_name: str,
    new_class_name: str,
) -> AnnotationStateChange:
    """Rename a class of an annotation column, and in its prediction column.

    The class keeps its place and its color, and the rows that have it keep
    it. Renaming a class to its own name changes nothing.

    The prediction column is the annotation column's own: `prediction_column(...)`
    with a `uns["classifier_config"]` entry that records the annotation
    column. When it has the class, the class is renamed there too, keeping its
    color. When it still has a class named `new_class_name`, one removed from
    the annotations since the last training, the predictions of that class are
    cleared and the class is removed first, whether or not it has
    `class_name`: its predictions are stale, and the name is now another
    class's.

    Raises
    ------
    ValueError
        If the column has no class `class_name`, if another class already has
        `new_class_name`, or if the new name is empty or starts or ends with
        whitespace. Merging two classes is not renaming.
    """
    table, values, classes = _read_annotation_column(sdata, table_name, column_name)
    _require_annotation_class(classes, class_name, column_name=column_name)
    _validate_new_name(new_class_name, kind="class")
    if new_class_name == class_name:
        return _NO_ANNOTATION_CHANGE
    if new_class_name in classes:
        raise ValueError(f'Column `{column_name}` already has a class "{new_class_name}".')

    palette_source, palette = resolve_table_categorical_palette(
        table=table,
        column_name=column_name,
        categories=classes,
    )
    replacement = values.cat.rename_categories({class_name: new_class_name})
    palette_changed = palette_source != "stored"
    # Build both columns' replacements before storing either.
    prediction_rename = _rename_prediction_class(table, column_name, class_name, new_class_name)
    _store_annotation_column(table, column_name, replacement, palette if palette_changed else None)
    if prediction_rename is None:
        return AnnotationStateChange(annotation_changed=True, palette_changed=palette_changed)

    pred_class_column = prediction_column(column_name)
    _store_annotation_column(table, pred_class_column, prediction_rename.pred_class, prediction_rename.palette)
    if prediction_rename.pred_confidence is not None:
        table.obs[prediction_confidence_column(pred_class_column)] = prediction_rename.pred_confidence
    return AnnotationStateChange(
        annotation_changed=True,
        palette_changed=palette_changed,
        prediction_changed=True,
        prediction_confidence_changed=prediction_rename.pred_confidence is not None,
        prediction_palette_changed=prediction_rename.palette is not None,
    )


def set_annotation_class_for_rows(
    sdata: SpatialData,
    table_name: str,
    column_name: str,
    rows: pd.Series,
    class_name: str | None,
) -> AnnotationStateChange:
    """Give selected rows a class of an annotation column, or clear their class.

    Parameters
    ----------
    sdata
        SpatialData object that holds the table.
    table_name
        Name of the table.
    column_name
        The annotation column.
    rows
        Boolean Series selecting rows by ``table.obs`` index. The mask is
        aligned to the current observation index before assignment.
    class_name
        A class the column already has, or ``None`` to clear the annotation by
        assigning ``pd.NA``. A class is added with
        `add_annotation_class(...)` first.

    Returns
    -------
    AnnotationStateChange
        Whether the column and its colors changed. An empty selection, or
        rows that already have the value, change nothing. Colors that do not
        line up with the classes are replaced by the default colors.

    Raises
    ------
    TypeError
        If ``rows`` is not a Boolean pandas Series.
    ValueError
        If the column cannot be an annotation column, if it has no class
        ``class_name``, or if the row mask contains missing values.
    """
    table, values, classes = _read_annotation_column(sdata, table_name, column_name)
    if class_name is not None:
        _require_annotation_class(classes, class_name, column_name=column_name)

    row_mask = _coerce_row_mask(rows, table.obs.index)
    if not bool(row_mask.any()):
        return _NO_ANNOTATION_CHANGE
    selected_values = values.loc[row_mask]
    if class_name is None and bool(selected_values.isna().all()):
        return _NO_ANNOTATION_CHANGE
    if class_name is not None and bool(selected_values.eq(class_name).all()):
        return _NO_ANNOTATION_CHANGE

    replacement = values.copy()
    replacement.loc[row_mask] = pd.NA if class_name is None else class_name
    palette_source, palette = resolve_table_categorical_palette(
        table=table,
        column_name=column_name,
        categories=classes,
    )
    palette_changed = palette_source != "stored"
    _store_annotation_column(table, column_name, replacement, palette if palette_changed else None)
    return AnnotationStateChange(annotation_changed=True, palette_changed=palette_changed)


def _read_annotation_column(
    sdata: SpatialData,
    table_name: str,
    column_name: str,
) -> tuple[AnnData, pd.Series, list[str]]:
    """Return the table, the column's values and its classes; raise if it cannot be an annotation column."""
    if not isinstance(column_name, str):
        raise TypeError("The annotation column name must be a string.")
    table = get_table(sdata, table_name)
    metadata = get_table_metadata(sdata, table_name)
    problem = _annotation_column_problem(table, metadata, column_name)
    if problem is not None:
        raise ValueError(f"Column `{column_name}` of table `{table_name}` cannot be an annotation column: {problem}.")

    values = table.obs[column_name]
    return table, values, [str(category) for category in values.cat.categories]


def _annotation_column_problem(
    table: AnnData,
    metadata: SpatialDataTableMetadata,
    column_name: str,
) -> str | None:
    """Return why a column cannot be an annotation column, or `None` when it can."""
    if column_name not in table.obs.columns:
        return "the table has no such column"
    if column_name == metadata.region_key:
        return "it is the region column"
    if column_name == metadata.instance_key:
        return "it is the instance column"
    if is_prediction_column(table, column_name):
        return "it is a prediction column, in `uns['classifier_config']`"

    values = table.obs[column_name]
    if not isinstance(values.dtype, pd.CategoricalDtype):
        return "it is not categorical"
    for category in values.cat.categories:
        if not isinstance(category, str):
            return f"its class {category} is not a name"
        if not category:
            return "it has an empty class name"
    return None


def is_prediction_column(table: AnnData, column_name: str) -> bool:
    """Return whether a classifier writes this column: a column of predicted classes, or of their confidences.

    The classes' column has an entry in `uns["classifier_config"]`. A column
    that only has such a name, without the entry, is the user's own.
    """
    config = table.uns.get(CLASSIFIER_CONFIG_KEY)
    if not isinstance(config, Mapping):
        return False
    return column_name in config or any(
        column_name == prediction_confidence_column(pred_class_column) for pred_class_column in config
    )


def _remove_class_in_order(values: pd.Series, class_name: str) -> pd.Series:
    """Return a categorical column without `class_name`; its rows become missing.

    The other classes keep their order, so their colors still line up with
    them. pandas' own `remove_categories(...)` sorts them.
    """
    return values.cat.set_categories(values.cat.categories.drop(class_name))


def _own_prediction_values(table: AnnData, column_name: str) -> pd.Series | None:
    """Return the annotation column's own prediction column, or `None` when it has none.

    It is the annotation column's own when its `uns["classifier_config"]`
    entry records that annotation column. Any other column of that name is the
    user's own.
    """
    pred_class_column = prediction_column(column_name)
    if pred_class_column not in table.obs:
        return None
    config = table.uns.get(CLASSIFIER_CONFIG_KEY)
    entry = config.get(pred_class_column) if isinstance(config, Mapping) else None
    if not isinstance(entry, Mapping) or entry.get("annotation_column") != column_name:
        return None

    pred_class = table.obs[pred_class_column]
    if not isinstance(pred_class.dtype, pd.CategoricalDtype):
        raise ValueError(f"Prediction column `{pred_class_column}` must use a categorical dtype.")
    return pred_class


def new_class_color(table: AnnData, column_name: str, class_name: str | int, palette: list[str]) -> str:
    """Return the color of a class to add to an annotation column (`add_annotation_class(...)`).

    `palette` holds the colors of the classes the column has; it is empty for
    the first class of a new column (`create_annotation_column(...)`). Spatial
    Query uses this rule too, also for a column with integer classes.
    """
    pred_class = _own_prediction_values(table, column_name)
    if pred_class is None:
        return next_unused_default_color(palette)

    pred_classes = pred_class.cat.categories.tolist()
    _, pred_palette = resolve_table_categorical_palette(
        table=table,
        column_name=prediction_column(column_name),
        categories=pred_classes,
    )
    if class_name in pred_classes:
        color = pred_palette[pred_classes.index(class_name)]
        if to_rgba(color) not in {to_rgba(used_color) for used_color in palette}:
            return color
    return next_unused_default_color([*palette, *pred_palette])


def _rename_prediction_class(
    table: AnnData,
    column_name: str,
    class_name: str,
    new_class_name: str,
) -> _PredictionRename | None:
    """Return the annotation column's prediction columns with `class_name` renamed, or `None` when nothing changes.

    Nothing is stored. Only the annotation column's own prediction column
    counts (`rename_annotation_class(...)`), and only when it has the class,
    or still has a removed class named `new_class_name`.
    """
    pred_class = _own_prediction_values(table, column_name)
    if pred_class is None:
        return None
    pred_class_column = prediction_column(column_name)
    pred_confidence_column = prediction_confidence_column(pred_class_column)
    pred_classes = pred_class.cat.categories.tolist()
    if class_name not in pred_classes and new_class_name not in pred_classes:
        return None
    if pred_confidence_column not in table.obs:
        raise ValueError(
            f"Prediction column `{pred_class_column}` has no confidence column `{pred_confidence_column}`."
        )

    palette_source, palette = resolve_table_categorical_palette(
        table=table,
        column_name=pred_class_column,
        categories=pred_classes,
    )
    palette_changed = palette_source != "stored"
    pred_confidence: pd.Series | None = None
    # Clear the stale predictions of the removed class first, also when
    # `class_name` itself was never predicted.
    if new_class_name in pred_classes:
        stale_position = pred_classes.index(new_class_name)
        stale_rows = pred_class.eq(new_class_name).to_numpy(dtype=bool)
        pred_class = _remove_class_in_order(pred_class, new_class_name)
        palette = [*palette[:stale_position], *palette[stale_position + 1 :]]
        palette_changed = True
        if bool(stale_rows.any()):
            pred_confidence = table.obs[pred_confidence_column].copy()
            pred_confidence.iloc[np.flatnonzero(stale_rows)] = np.nan

    return _PredictionRename(
        pred_class=pred_class.cat.rename_categories({class_name: new_class_name}),
        pred_confidence=pred_confidence,
        palette=palette if palette_changed else None,
    )


def _validate_new_name(name: object, *, kind: str) -> None:
    if not isinstance(name, str):
        raise TypeError(f"A {kind} name must be a string.")
    if not name.strip():
        raise ValueError(f"A {kind} name cannot be empty.")
    if name != name.strip():
        raise ValueError(f"A {kind} name cannot start or end with whitespace: {name!r}.")


def _require_annotation_class(classes: list[str], class_name: object, *, column_name: str) -> int:
    """Return the position of `class_name` in `classes`; raise if the column has no such class."""
    if not isinstance(class_name, str):
        raise TypeError("A class name must be a string.")
    if class_name not in classes:
        raise ValueError(f'Column `{column_name}` has no class "{class_name}".')
    return classes.index(class_name)


def _store_annotation_column(
    table: AnnData,
    column_name: str,
    values: pd.Series,
    palette: list[str] | None,
) -> None:
    """Store the column and, when given, its colors."""
    table.obs[column_name] = values
    if palette is not None:
        table.uns[f"{column_name}_colors"] = list(palette)
