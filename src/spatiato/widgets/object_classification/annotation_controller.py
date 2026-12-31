from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd
from loguru import logger

from spatiato.core.object_classification.annotation import (
    AnnotationStateChange,
    set_annotation_class_for_rows,
)
from spatiato.core.spatialdata import (
    SpatialDataTableMetadata,
    get_table,
    get_table_metadata,
)
from spatiato.viewer.adapter import ViewerAdapter

if TYPE_CHECKING:
    from anndata import AnnData
    from spatialdata import SpatialData


@dataclass(frozen=True)
class ObjectAnnotationChange:
    """One object that got a class of the annotation column, or lost its class.

    Parameters
    ----------
    instance_id
        The object.
    class_name
        Its class now; `None` when its class was cleared.
    state_change
        Which parts of the table changed, as `set_annotation_class_for_rows(...)`
        returned it. The widget publishes only those.
    """

    instance_id: int
    class_name: str | None
    state_change: AnnotationStateChange

    def __post_init__(self) -> None:
        if self.class_name is not None and not isinstance(self.class_name, str):
            raise TypeError("A class name must be a string.")
        if not self.state_change.changed:
            raise ValueError("ObjectAnnotationChange must describe an edit that changed the table.")


@dataclass(frozen=True)
class _SelectionTableState:
    """Current selection state relative to the bound annotation table."""

    table: AnnData | None
    metadata: SpatialDataTableMetadata | None
    labels_name: str | None
    table_name: str | None
    instance_id: int | None
    matching_rows: pd.Series | None

    @property
    def has_annotation_binding(self) -> bool:
        return (
            self.table is not None
            and self.metadata is not None
            and self.labels_name is not None
            and self.table_name is not None
            and self.instance_id is not None
        )

    @property
    def has_table_row(self) -> bool:
        return self.matching_rows is not None and bool(self.matching_rows.any())

    @property
    def instance_key_name(self) -> str | None:
        return None if self.metadata is None else self.metadata.instance_key

    @property
    def missing_table_row_message(self) -> str | None:
        instance_key_name = self.instance_key_name
        if (
            self.labels_name is None
            or self.table_name is None
            or self.instance_id is None
            or instance_key_name is None
            or self.has_table_row
        ):
            return None

        return (
            f"Selected {instance_key_name} {self.instance_id} is not present in annotation table "
            f'"{self.table_name}" for labels element "{self.labels_name}" and cannot get a class. '
            "It is not shown in the viewer."
        )


class AnnotationController:
    """Follow the object the user picks in the labels layer, and give it a class of the annotation column."""

    def __init__(
        self,
        viewer_adapter: ViewerAdapter,
        on_selected_instance_changed: Callable[[int | None], None] | None = None,
        on_annotation_changed: Callable[[ObjectAnnotationChange], None] | None = None,
    ) -> None:
        self._viewer_adapter = viewer_adapter
        self._on_selected_instance_changed = on_selected_instance_changed
        self._on_annotation_changed = on_annotation_changed
        self._labels_layer: Any | None = None
        self._selected_spatialdata: SpatialData | None = None
        self._selected_labels_name: str | None = None
        self._selected_coordinate_system: str | None = None
        self._selected_table_name: str | None = None
        self._selected_table_metadata: SpatialDataTableMetadata | None = None
        self._selected_annotation_column: str | None = None
        self._selected_instance_id: int | None = None
        self._mouse_pick_callback: Callable[[Any, Any], None] = self._on_layer_mouse_pick

    @property
    def labels_layer(self) -> Any | None:
        """Return the currently bound labels layer, if any."""
        return self._labels_layer

    @property
    def selected_instance_id(self) -> int | None:
        """Return the currently picked segmentation instance id."""
        return self._selected_instance_id

    @property
    def current_class(self) -> str | None:
        """Return the class of the picked object, or `None` without one, or without an annotation column."""
        state = self._get_selection_table_state()
        matching_rows = state.matching_rows
        annotation_column = self._selected_annotation_column
        if state.table is None or annotation_column is None or matching_rows is None or not state.has_table_row:
            return None

        value = state.table.obs.loc[matching_rows, annotation_column].iloc[0]
        return None if pd.isna(value) else str(value)

    @property
    def selected_instance_has_table_row(self) -> bool:
        """Return whether the current selection is represented in the bound annotation table."""
        return self._get_selection_table_state().has_table_row

    @property
    def missing_table_row_message(self) -> str | None:
        """Return a user-facing warning when the selected object is missing from the table."""
        return self._get_selection_table_state().missing_table_row_message

    @property
    def selected_instance_key_name(self) -> str | None:
        """Return the active table's instance key name for the current selection, if any."""
        return self._get_selection_table_state().instance_key_name

    @property
    def can_annotate(self) -> bool:
        """Return whether the picked object can get a class: there is an annotation column, and a row for the object."""
        if self._labels_layer is None or self._selected_annotation_column is None:
            return False
        state = self._get_selection_table_state()
        return state.has_annotation_binding and state.has_table_row

    def bind(
        self,
        sdata: SpatialData | None,
        labels_name: str | None,
        table_name: str | None = None,
        coordinate_system: str | None = None,
        *,
        annotation_column: str | None,
    ) -> None:
        """Bind the controller to the selected labels layer, table and annotation column.

        Binding does not change the table. The widget has validated the
        annotation column. Without one, objects can be picked, but cannot get
        a class.
        """
        next_layer = None
        if sdata is not None and labels_name is not None:
            next_layer = self._viewer_adapter.get_loaded_primary_labels_layer(sdata, labels_name, coordinate_system)

        next_table_metadata = None
        if sdata is not None and table_name is not None:
            next_table_metadata = get_table_metadata(sdata, table_name)

        layer_changed = next_layer is not self._labels_layer
        self._selected_spatialdata = sdata
        self._selected_labels_name = labels_name
        self._selected_coordinate_system = coordinate_system
        self._selected_table_name = table_name
        self._selected_table_metadata = next_table_metadata
        self._selected_annotation_column = annotation_column

        if layer_changed:
            self._disconnect_selected_label_events()
            self._disconnect_mouse_pick_events()
            self._labels_layer = next_layer

            selected_label_emitter = getattr(getattr(self._labels_layer, "events", None), "selected_label", None)
            if selected_label_emitter is not None:
                self._clear_default_selected_label()
                selected_label_emitter.connect(self._on_layer_selected_label_changed)
            # Attach our own picker for every bound labels layer because
            # napari marks multiscale labels as non-editable, which disables
            # napari's native pick-mode selection for those layers.
            self._connect_mouse_pick_events()

            # Start without an active picked instance. We clear napari's default
            # `selected_label == 1` above so a real first click on instance `1`
            # is no longer ambiguous.
            self._set_selected_instance_id(None)

    def activate_layer(self) -> bool:
        """Activate the bound labels layer for annotation interactions."""
        if not self._viewer_adapter.activate_layer(self._labels_layer):
            return False

        # We always attach our own mouse picker in `bind()` because napari
        # does not support pick mode for multiscale labels layers. For
        # single-scale editable labels we still request napari's native pick
        # mode so the cursor/interaction state stays aligned with normal
        # labels UX.
        if hasattr(self._labels_layer, "mode") and bool(getattr(self._labels_layer, "editable", False)):
            self._labels_layer.mode = "pick"

        return True

    def apply_class(self, class_name: str) -> str | None:
        """Give the picked object a class of the annotation column; return a warning when that is not possible."""
        return self._set_current_class(class_name)

    def clear_current_class(self) -> str | None:
        """Clear the class of the picked object; return a warning when that is not possible."""
        return self._set_current_class(None)

    def _disconnect_selected_label_events(self) -> None:
        selected_label_emitter = getattr(getattr(self._labels_layer, "events", None), "selected_label", None)
        disconnect = getattr(selected_label_emitter, "disconnect", None)
        if disconnect is None:
            return

        try:
            disconnect(self._on_layer_selected_label_changed)
        except (RuntimeError, TypeError, ValueError):
            return

    def _connect_mouse_pick_events(self) -> None:
        callbacks = getattr(self._labels_layer, "mouse_drag_callbacks", None)
        if callbacks is None or self._mouse_pick_callback in callbacks:
            return

        callbacks.append(self._mouse_pick_callback)

    def _disconnect_mouse_pick_events(self) -> None:
        callbacks = getattr(self._labels_layer, "mouse_drag_callbacks", None)
        if callbacks is None:
            return

        try:
            callbacks.remove(self._mouse_pick_callback)
        except ValueError:
            return

    def _on_layer_mouse_pick(self, layer: Any, event: object | None = None) -> None:
        if layer is not self._labels_layer:
            return

        instance_id = _get_positive_label_from_mouse_event(layer, event)
        if instance_id is None:
            return

        try:
            layer.selected_label = instance_id
        except (AttributeError, TypeError, ValueError):
            self._set_selected_instance_id(instance_id)

    def _on_layer_selected_label_changed(self, event: object | None = None) -> None:
        del event
        if self._labels_layer is None:
            self._set_selected_instance_id(None)
            return

        self._set_selected_instance_id(_get_positive_selected_label(self._labels_layer))

    def _set_selected_instance_id(self, instance_id: int | None) -> None:
        if instance_id == self._selected_instance_id:
            return

        self._selected_instance_id = instance_id

        if self._on_selected_instance_changed is not None:
            self._on_selected_instance_changed(instance_id)

    def _set_current_class(self, class_name: str | None) -> str | None:
        """Give the picked object a class, or clear its class with `None`.

        When the table changed, the annotation-changed callback is called.

        A label that the segmentation mask has but the table does not cannot
        get a class. The table then stays as it is, a warning is logged, and
        the warning is returned for the widget to show.

        Raises
        ------
        ValueError
            When no table, annotation column, labels element or object is
            chosen, or when the annotation column does not have the class
            (`set_annotation_class_for_rows(...)`).
        """
        state = self._get_selection_table_state()
        annotation_column = self._selected_annotation_column
        if self._selected_spatialdata is None or state.table_name is None or state.metadata is None:
            raise ValueError("Choose an annotation table before annotating.")
        if annotation_column is None:
            raise ValueError("Choose an annotation column before annotating.")
        if state.labels_name is None:
            raise ValueError("Choose a labels element before annotating.")
        if state.instance_id is None:
            raise ValueError("Pick an object in the viewer before annotating.")

        matching_rows = state.matching_rows
        if matching_rows is None or not state.has_table_row:
            message = state.missing_table_row_message
            if message is None:
                raise RuntimeError(
                    "Missing-table-row warning was requested for a selection that still has a table row."
                )
            logger.warning(message)
            return message

        state_change = set_annotation_class_for_rows(
            self._selected_spatialdata,
            state.table_name,
            annotation_column,
            matching_rows,
            class_name,
        )
        if not state_change.changed:
            return None

        if self._on_annotation_changed is not None:
            self._on_annotation_changed(
                ObjectAnnotationChange(
                    instance_id=int(state.instance_id),
                    class_name=class_name,
                    state_change=state_change,
                )
            )
        return None

    def _get_bound_table(self) -> AnnData | None:
        if self._selected_spatialdata is None or self._selected_table_name is None:
            return None

        return get_table(self._selected_spatialdata, self._selected_table_name)

    def _require_bound_table(self) -> AnnData:
        table = self._get_bound_table()
        if table is None:
            raise ValueError("Choose an annotation table before annotating.")

        return table

    def _matching_rows_mask(self, obs: pd.DataFrame, metadata: SpatialDataTableMetadata) -> pd.Series:
        if self._selected_labels_name is None or self._selected_instance_id is None:
            return pd.Series(False, index=obs.index)

        return (obs[metadata.region_key] == self._selected_labels_name) & (
            obs[metadata.instance_key] == self._selected_instance_id
        )

    def _get_selection_table_state(self) -> _SelectionTableState:
        table = self._get_bound_table()
        metadata = self._selected_table_metadata
        matching_rows = None
        if (
            table is not None
            and metadata is not None
            and self._selected_labels_name is not None
            and self._selected_instance_id is not None
        ):
            matching_rows = self._matching_rows_mask(table.obs, metadata)

        return _SelectionTableState(
            table=table,
            metadata=metadata,
            labels_name=self._selected_labels_name,
            table_name=self._selected_table_name,
            instance_id=self._selected_instance_id,
            matching_rows=matching_rows,
        )

    def _clear_default_selected_label(self) -> None:
        if self._labels_layer is None:
            return

        selected_label = _get_positive_selected_label(self._labels_layer)
        if selected_label is None:
            return

        try:
            self._labels_layer.selected_label = 0
        except (AttributeError, TypeError, ValueError):
            return


def _get_positive_selected_label(layer: Any) -> int | None:
    selected_label = getattr(layer, "selected_label", 0)
    instance_id = int(selected_label)
    return instance_id if instance_id > 0 else None


def _get_positive_label_from_mouse_event(layer: Any, event: object | None = None) -> int | None:
    get_value = getattr(layer, "get_value", None)
    if not callable(get_value) or event is None:
        return None

    dims_displayed = getattr(event, "dims_displayed", None)
    if dims_displayed is None:
        dims_displayed = list(getattr(getattr(layer, "_slice_input", None), "displayed", []))

    try:
        # Query napari for the picked label value at the cursor instead of
        # scanning `layer.data`, so large lazy labels layers stay out-of-core.
        value = get_value(
            getattr(event, "position", None),
            view_direction=getattr(event, "view_direction", None),
            dims_displayed=dims_displayed,
            world=True,
        )
    except (AttributeError, TypeError, ValueError):
        return None

    if isinstance(value, tuple):
        if not value:
            return None
        value = value[-1]

    if value is None:
        return None

    try:
        instance_id = int(value)
    except (TypeError, ValueError):
        return None

    return instance_id if instance_id > 0 else None
