"""Object Classification annotation columns: their classes and the annotated rows.

An annotation column is a categorical `obs` column whose categories are the
class names, with its colors in `uns[f"{column}_colors"]`, aligned to the
categories. The class list is the categories, so a class can exist before a row
has it; a row without a class is missing (`pd.NA`).

The functions change the table in memory only. Their caller publishes the
changed table paths and writes the table.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from spatiato.core.class_palette import (
    default_categorical_colors,
    extend_categorical_palette,
    next_unused_default_color,
    normalize_class_values,
    normalize_color_sequence,
    resolve_table_categorical_palette,
)
from spatiato.core.object_classification.columns import CLASSIFIER_CONFIG_KEY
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
    """Describe the effective mutations of an annotation column and its colors."""

    annotation_changed: bool
    palette_changed: bool

    @property
    def changed(self) -> bool:
        return self.annotation_changed or self.palette_changed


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


def count_annotation_classes(sdata: SpatialData, table_name: str, column_name: str) -> dict[str, int]:
    """Return how many rows have each class of an annotation column.

    The classes are in category order, and a class that no row has counts 0.
    """
    _, values, classes = _read_annotation_column(sdata, table_name, column_name)
    counts = values.value_counts(sort=False, dropna=True)
    return {class_name: int(counts[class_name]) for class_name in classes}


def create_annotation_column(
    sdata: SpatialData,
    table_name: str,
    column_name: str,
    first_class: str,
) -> AnnotationStateChange:
    """Add an annotation column with one class, `first_class`, and no annotated row.

    The column gets the first default color. A new column always has a class,
    so no empty annotation column is written.

    Raises
    ------
    ValueError
        If the table already has the column, if the name belongs to a
        prediction column, or if a name is empty or starts or ends with
        whitespace.
    """
    _validate_new_name(column_name, kind="column")
    _validate_new_name(first_class, kind="class")
    table = get_table(sdata, table_name)
    if column_name in table.obs.columns:
        raise ValueError(f"Table `{table_name}` already has a column `{column_name}`.")
    if _is_prediction_column(table, column_name):
        raise ValueError(
            f"Column name `{column_name}` belongs to a prediction column of table `{table_name}`, "
            "in `uns['classifier_config']`."
        )

    values = pd.Series(
        pd.Categorical([pd.NA] * table.n_obs, categories=[first_class]),
        index=table.obs.index,
        name=column_name,
    )
    _store_annotation_column(table, column_name, values, default_categorical_colors(1))
    return AnnotationStateChange(annotation_changed=True, palette_changed=True)


def add_annotation_class(
    sdata: SpatialData,
    table_name: str,
    column_name: str,
    class_name: str,
) -> AnnotationStateChange:
    """Add a class to the end of an annotation column's classes.

    The class gets the first default color that no other class of the column
    has.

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
    replacement = values.cat.set_categories([*classes, class_name])
    _store_annotation_column(table, column_name, replacement, [*palette, next_unused_default_color(palette)])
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
    replacement = values.cat.remove_categories([class_name])
    _store_annotation_column(table, column_name, replacement, [*palette[:position], *palette[position + 1 :]])
    return AnnotationStateChange(annotation_changed=True, palette_changed=True)


def rename_annotation_class(
    sdata: SpatialData,
    table_name: str,
    column_name: str,
    class_name: str,
    new_class_name: str,
) -> AnnotationStateChange:
    """Rename a class of an annotation column.

    The class keeps its place and its color, and the rows that have it keep
    it. Renaming a class to its own name changes nothing.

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
    _store_annotation_column(table, column_name, replacement, palette if palette_changed else None)
    return AnnotationStateChange(annotation_changed=True, palette_changed=palette_changed)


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
    if _is_prediction_column(table, column_name):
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


def _is_prediction_column(table: AnnData, column_name: str) -> bool:
    config = table.uns.get(CLASSIFIER_CONFIG_KEY)
    return isinstance(config, Mapping) and column_name in config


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
