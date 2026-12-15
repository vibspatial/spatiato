# Auto-Load Table Coloring For Labels And Shapes

## Motivation

The Viewer widget can color labels and shapes elements from a linked AnnData table (`obs` columns and vars of `X` or a layer), and shapes elements also from their own GeoDataFrame columns. Today this works like a form: the user picks a linked table, a color source kind and a value, then clicks **Add / Update in viewer**. The card has no overview of which colored layers are already loaded for the element.

Image overlay channels already work the way we want here. Picking a channel in the search field loads it immediately, and the card shows a list of the channels currently loaded in the viewer, each with visibility, color and remove controls.

This feature gives labels and shapes cards the same behavior:

- picking a color source loads (or reuses) its styled layer immediately, without an **Add / Update** click;
- the card lists every styled layer of that element that is live in the viewer, with visibility and remove controls;
- the list is rebuilt from live viewer state, so it stays correct when layers are removed or reordered in napari.

## Goals

- Load a styled labels layer as soon as the user picks an `obs` column or var from the completer.
- Load a styled shapes layer as soon as the user picks an `obs` column, var or shapes column from the completer.
- Show a list of loaded styled layers per element card, in napari layer order, with eye toggle, label and remove button, plus a "Remove all" action.
- Keep the primary labels and primary shapes layers loadable through an explicit action, separate from the styled layers.
- Keep loaded styled layers in sync with the table when the table changes, replacing the current "click Add / Update again to restyle" behavior.
- Keep loaded styled shapes layers in sync with their shapes element when the Annotation widget saves or reloads it.
- Classify a column's values with one rule, for discovery and for coloring, whether labels or shapes are colored from a table or shapes from their own columns.
- Reconcile the card from live viewer membership, never from card-local bookkeeping, as the image card already does.

## Non-Goals

- Asynchronous or background loading of styled layers. Loading stays synchronous, as it is today for both images and styled layers.
- Changes to how values are mapped to colors (palettes, continuous ranges, colorbars). See `Roadmap/colormap/colormap.md`.
- Points elements.
- Remembering the loaded styled layers across sessions.
- Editing the color of a styled layer from its row. The image row's color button does not apply to label/shape colormaps.

## Current Code Shape

This section describes the code as it was before phase 1. Later phases changed it; see "Implementation Phases" and the "As implemented" notes.

Relevant files:

- `src/spatiato/widgets/viewer/image_widget.py`: the image card, the reference behavior.
- `src/spatiato/widgets/viewer/labels_widget.py`: the labels card.
- `src/spatiato/widgets/viewer/shapes_widget.py`: the shapes card.
- `src/spatiato/widgets/viewer/_table_color_sources.py`: the color sources a linked table offers.
- `src/spatiato/widgets/viewer/widget.py`: `ViewerWidget`, which validates intent and calls the adapter.
- `src/spatiato/widgets/image_layer_row.py`: the row widget for one loaded image layer.
- `src/spatiato/viewer/adapter.py`: `ViewerAdapter` and the layer-binding registry.
- `src/spatiato/core/_color_source.py`: `TableColorSourceSpec` and `ShapeColumnColorSourceSpec`.
- `src/spatiato/core/color_source_options.py`: discovery of the color sources, and its value classifier.
- `src/spatiato/viewer/labels_styling.py` and `src/spatiato/viewer/shapes_styling.py`: coloring of labels and shapes layers.
- `src/spatiato/_app_state.py`: `TableStateChangedEvent`.

### Image overlay flow (reference)

1. Accepting a channel in the completer emits `overlay_channel_add_requested` from `_ImageCardWidget._request_channel_from_text(...)`.
2. `ViewerWidget._add_image_overlay_channel(...)` validates the context and calls `ViewerAdapter.ensure_image_overlay_channel_loaded(...)`.
3. Registering the binding emits `ViewerAdapter.image_layers_changed`, a payload-free invalidation signal. It is also emitted on removal from napari and on reorder.
4. `ViewerWidget._on_image_layers_changed()` re-queries live bindings through `_get_live_image_bindings(...)` and calls `_ImageCardWidget.set_loaded_image_bindings(...)`, which reconciles the rows.
5. Row intents (visibility, color, remove) carry the row's construction-time binding. The card checks that the row still owns that binding before forwarding the intent to `ViewerWidget`.

### Labels and shapes flow (today)

- The cards emit one `add_update_requested(LabelsLoadRequest | ShapesLoadRequest)` from the **Add / Update in viewer** button.
- "No color source" plus the button loads the primary layer (`ensure_labels_loaded` / `ensure_shapes_loaded`).
- A selected source plus the button calls `ensure_styled_labels_loaded(...)` / `ensure_styled_shapes_loaded(...)`. These create a styled layer or restyle the existing one from the current table state. The **Update** half of the button exists to make that restyle happen after the table changed.
- The shapes card's **Fill** checkbox is passed with the request.

### What already supports the new behavior

- Styled layers are already keyed per source: `LabelsLayerBinding` and `ShapesLayerBinding` carry `role="styled"` and a `style_spec`. Several styled layers per element can coexist, one per source, just as one overlay layer exists per channel.
- `get_loaded_styled_labels_layers(...)` and `get_loaded_styled_shapes_layers(...)` already list them in viewer order.
- `_ImageLayerRow` uses only `binding.layer` and `layer.events.visible` when `show_colormap=False`, so it is already a generic "eye / label / ×" row apart from its type annotation. It is also used by the Histogram widget.

### What is missing

- **Membership signals.** The adapter emits `image_layers_changed` for images and `primary_labels_layers_changed` for primary labels. Nothing fires when a styled labels or shapes layer is added, removed or reordered, and nothing fires when a primary shapes layer is removed (`primary_shapes_layer_registered` covers registration only).
- **Removing one styled layer.** `remove_labels_layer(...)` and `remove_shapes_layer(...)` only remove the primary layer.
- **A loaded-layer list in the labels and shapes cards**, and the matching `ViewerWidget` handlers.
- **Following shapes geometry writes.** A styled shapes layer holds the geometry and the rendered-row mapping from when it was built. When the Annotation widget saves or reloads the shapes element (`shapes_element_written`, `shapes_element_reloaded`), the Viewer only rebuilds its shapes cards (`_refresh_shapes_section_for_shared_event(...)`), and styled shapes layers keep the old geometry. Clicking **Add / Update** again does not help: it restyles the existing layer with its old row mapping.
- **One rule for classifying values.** Discovery and the three coloring paths each decide on their own whether a column is categorical or continuous, and they already disagree for some columns (see "Shared value classification").

## Proposed Design

### Card layout

```
▾ blobs_labels
  Primary layer   [ Load in viewer ]          ← or, once loaded:  👁  blobs_labels   ×
  Linked table    [ table              ▾ ]
  Color source    [ Observations       ▾ ]
  Observation     [ Search and add …     ]
  3 colored layers                     Remove all
    👁  leiden · obs                     ×
    👁  CD3 · vars (X)                   ×
    👁  CD3 · vars (counts)              ×
```

- The **Linked table** and **Color source** combos only filter the completer. They no longer describe a pending request.
- The "No color source" entry is removed from the **Color source** combo. The primary layer has its own row (see below). The combo defaults to its first entry.
- Accepting a value in the completer (completer activation or Enter on an exact match) sends one add intent. On success the input is cleared, as `finish_overlay_channel_add(...)` does for images.
- Sources that are already loaded are left out of the completer, as loaded channels are for images.
- The loaded list shows every styled layer of the element, across all linked tables and source kinds, in napari layer order. The row label starts with the picked value and then says where it comes from, separated by middle dots: `leiden · obs`, `CD3 · vars (X)`, `area · column`. Labels are elided from the right, so the value stays visible. When the element has more than one linked table, table-backed rows end with the table name: `leiden · obs · table_multi`. As in the image card's rows, an elided label shows its full text, table included, on hover. `style_spec.source_label` (`obs: leiden`, `vars (X): CD3`) keeps its form for status cards, errors and napari layer names.
- The list reuses the image card's presentation: count label, "Remove all", scroll area capped at 10 visible rows, and an empty state ("No colored layers in viewer").
- The **Add / Update in viewer** button and the action hint label are removed.

### Primary layer row

The primary labels layer is the shared surface that Object Classification and Spatial Query style; the primary shapes layer is the editable annotation surface. Neither should load as a side effect of browsing color sources.

Mirror the image card's Stack pattern:

- no primary layer loaded: show a **Load in viewer** button;
- primary layer loaded: show a row with eye toggle, the element name (`labels_name` or `shapes_name`) and a remove button. The label is the element name, not the layer name: a row's label is set when the row is built, so a layer renamed in napari would leave a stale label.

The row is the first form row of the card, labelled "Primary layer", above "Linked table". It is kept out of the loaded list of styled layers (see "Decisions"), and the card reconciles it from a separate `primary_binding`.

Loading keeps today's semantics: `ensure_labels_loaded(...)` / `ensure_shapes_loaded(...)` return an existing primary layer unchanged.

**Removing the primary shapes layer asks Shapes Annotation first** (decided, phase 7d). The primary shapes layer is the layer Shapes Annotation edits. When that layer is removed from outside, Shapes Annotation drops its edit session without asking (`_on_viewer_layer_removed(...)` in `src/spatiato/widgets/shapes_annotation/widget.py`). The primary row's remove button would then discard unsaved edits with one click. Removing the layer from napari's layer list does this today too, but the remove button is Spatiato's own control. A coordinate-system change has the same risk and already asks first, through `CoordinateSystemChangeParticipant`. The primary shapes row asks too, but Shapes Annotation only asks the user; it does not close its session itself:

- before it removes the layer, the Viewer calls `SpatiatoAppState.request_primary_shapes_layer_removal(request) -> bool`. The request is a frozen `PrimaryShapesLayerRemovalRequest(sdata, shapes_name, coordinate_system, layer)`, like `CoordinateSystemChangeRequest`. `layer` is typed `Shapes | Points`: the primary layer of a point-radius element is a `Points` layer, and the request is sent for it too. The method returns `True` when no participant is registered, and the participant's answer otherwise. The Viewer removes the layer only when the answer is `True`. This differs on purpose from `set_coordinate_system(...)`, which goes on unless the answer `is False`: for a guard against data loss, only an explicit yes removes;
- the participant is a protocol of its own, `PrimaryShapesLayerRemovalParticipant` with `prepare_primary_shapes_layer_removal(request) -> bool`, next to `CoordinateSystemChangeParticipant` in `src/spatiato/_app_state.py`. `SpatiatoAppState` gets `register_primary_shapes_layer_removal_participant(...)` and `unregister_primary_shapes_layer_removal_participant(...)`. Like `register_coordinate_system_change_participant(...)` and `unregister_coordinate_system_change_participant(...)`, they allow one participant, raise `RuntimeError` for a second one, and unregister only the registered participant. A second method on `CoordinateSystemChangeParticipant` would need less code, but that protocol's name and docstring are about coordinate-system changes only;
- the participant is `AnnotationWidget`, the parent, as for coordinate-system changes; `ShapesAnnotation` registers nothing. `AnnotationWidget.__init__(...)` registers it next to the coordinate-system participant, and the same `destroyed` callback unregisters both. `AnnotationWidget.prepare_primary_shapes_layer_removal(request)` passes the question to its child through a new public method, `ShapesAnnotation.confirm_primary_shapes_layer_removal(layer) -> bool`, because the parent calls its child only through public methods;
- `confirm_primary_shapes_layer_removal(...)` returns `True` unless `layer` is the layer it edits (`self._annotation_layer`) and that layer has unsaved edits (`has_unsaved_changes`). Then it shows `_confirm_discard_annotation_layer(reason="remove_layer")` and returns the user's answer. It changes no state. The new reason is added to `_ShapesAnnotationDiscardReason` only, with the text "Removing "<shapes name>" from the viewer will discard the current unsaved shape annotations." and the discard button "Discard annotations and remove". `try_close_edit_session(...)` is not called, and does not change;
- when the user cancels, nothing is removed and the edit session stays. The Viewer shows no status card and leaves the row as it is: a quiet rejection, as when the Annotation widget sets its coordinate-system combo back after a cancel;
- the dialog runs its own event loop, in which timers and worker callbacks still run. After a `True` answer, the Viewer therefore reads the SpatialData object and the coordinate system again, and resolves the live primary binding again. It removes the layer only when that binding's layer is still `request.layer`; otherwise it refreshes the card's membership and returns. Nothing that can run while the dialog is open replaces a primary shapes layer today, so this is a cheap guard, not a known case;
- when it is still that layer, the Viewer removes it, and `_on_viewer_layer_removed(...)` cleans up as it does for a removal from napari's layer list: it unregisters the layer, clears the session, publishes that there are no unsaved edits, and switches the target to create-new.

**Why the session is not closed first.** A first version of this design closed the session with `try_close_edit_session(...)` and then removed the layer. That leaves Shapes Annotation unable to edit the element again:

- `_on_viewer_layer_removed(...)` returns early, because the session no longer has a layer, so the target stays "edit existing" for the removed element;
- loading the same element again then opens no edit session: the target does not change, so `apply_annotation_context(...)` opens nothing, and `_maybe_adopt_active_shapes_layer(...)` returns because the session layer is still `None`. Edits on the loaded layer are not tracked, and Save stays disabled;
- discarding unsaved edits would also reload the whole saved layer in `_discard_annotation_layer(...)`, only for the Viewer to remove it.

The participant uses no `QSignalBlocker`, unlike `prepare_coordinate_system_change(...)`, and needs none: it changes no state, so the child emits nothing while it runs. The clean state is published later by `_on_viewer_layer_removed(...)`, during the removal and outside any blocker.

**Loading can ask too.** **Load in viewer** activates the loaded layer, and Shapes Annotation adopts an active primary shapes layer as its target. When another element has unsaved edits, this shows Shapes Annotation's "Switching shapes target" discard dialog. **Add / Update** did the same, and this is kept.

The primary labels row is unchanged.

As implemented in phase 7d:

- **The request's layer type**: `PrimaryShapesLayerRemovalRequest.layer` is typed napari's `Layer`, not `Shapes | Points`. The primary binding types its layer as `Layer`, so passing `binding.layer` would need a narrowing check that cannot fail. The docstring says it is a `Shapes` layer, or the `Points` layer of a point-radius element.
- **The check after a yes**: for a shapes card, `_remove_primary_layer(...)` calls `_confirm_primary_shapes_layer_removal(card, layer, sdata, coordinate_system)` once it has resolved the live primary binding. That helper sends the request and checks again after a `True` answer. When the SpatialData object or the coordinate system has changed, it returns without refreshing the card, because the full refresh has rebuilt the cards already. When `_resolve_live_primary_binding(...)` raises `ValueError`, for two live primary layers, it refreshes the card's membership, which shows the membership error ("Shapes Membership Error") instead of "Shapes Layer Error".
- **Registration**: `AnnotationWidget.__init__(...)` registers both participants, and one `destroyed` callback, `unregister_participants`, unregisters both.
- **Docs beyond the step**: in `docs/development/styled_layers.md`, a new bullet, "Removing a primary shapes layer asks first", follows "The primary layer has its own row" and points to a new subsection, "How removing a primary shapes layer asks first". That subsection gives the rules and a Mermaid sequence diagram of the calls between the Viewer widget, the app state, the Annotation widget and Shapes Annotation. The docstrings of `PrimaryShapesLayerRemovalParticipant` and `CoordinateSystemChangeParticipant` have a "How the pieces fit" block: the app-state attribute, who registers it, and the calls from parent to child. The docstring of `register_table_reload_participant(...)` says why it allows several participants while the other two allow one.
- **Tests that differ from "Tests"**: the teardown test is renamed `test_annotation_widget_destruction_unregisters_its_participants`, since it checks both participants. `test_shapes_annotation_widget_asks_before_the_viewer_removes_its_layer_with_unsaved_edits` asks through `request_primary_shapes_layer_removal(...)` on the app state, so it also covers the parent's pass-through, and checks that neither a cancel nor a yes changes the state or emits `edit_session_dirty_changed`. In `tests/test_viewer_widget.py`, `_register_removal_participant(widget, answer)` registers a `_RecordingRemovalParticipant`; in `tests/test_multi_widget_backed_zarr.py`, `_record_discard_questions(...)` stubs the dialog and records its reasons.
- **Checked against broken code**: each check fails when its rule is removed. With the Viewer never asking, the Viewer test that the participant is asked first, the test of a layer replaced during the question, and the end-to-end cancel and accept tests fail. Without the check after a yes, the replaced-layer test fails. Without the registration in `AnnotationWidget`, the teardown test, the child test and the end-to-end cancel and accept tests fail. Without the unregister on teardown and with the child asking for any layer, broken together in one run, the teardown test, the child test and the end-to-end test for another element fail. With the rejected design, in which the child discards the session itself after a yes, the child test and the end-to-end accept test fail.

### Shared value classification (`src/spatiato/core/color_value_classification.py`)

Phase 1 implemented this section. Before it, four places decided how a column's values were colored, each with its own rules:

| Path | Function | Rule |
|---|---|---|
| Discovery, for `obs` columns and shapes columns | `_classify_scalar_column_color_source(...)` in `src/spatiato/core/color_source_options.py` | the dtype, then the values of an `object` column |
| Labels colored from a table | `_build_obs_column_colormap(...)` in `src/spatiato/viewer/labels_styling.py` | the dtype only, for booleans and 0/1 integers |
| Shapes colored from a table | `_build_table_obs_shape_style(...)` in `src/spatiato/viewer/shapes_styling.py` | the dtype or the values, through `_is_bool_series(...)` and `_is_exact_binary_integer_series(...)` |
| Shapes colored from a shapes column | `apply_shape_column_color_source_to_shapes_layer(...)`, then `_build_categorical_shape_style(...)` | `value_kind` from the spec, then its own dtype checks, with a fallback that treats any other values as categories |

They disagreed. A boolean column with missing values, or a 0/1 column with missing values, has `object` dtype in pandas. Discovery and both shapes paths classified it as categorical, but labels coloring fell through to continuous. The same `obs` column was therefore colored categorical on a shapes element and continuous on a labels element. The shapes-column path also colored with the kind stored on the spec, which was out of date when the column changed after discovery.

One classifier replaced the four. Coloring needs more than categorical or continuous: it needs to know which kind of categorical column it has, because that decides where the categories come from and whether a stored palette may be used. So the classifier returns an encoding:

```python
ColorValueEncoding = Literal["pandas_categorical", "boolean", "binary_integer", "string", "continuous"]

@dataclass(frozen=True)
class ColorValueClassification:
    encoding: ColorValueEncoding

    @property
    def value_kind(self) -> Literal["categorical", "continuous"]: ...

def classify_color_values(values: pd.Series) -> ColorValueClassification | None: ...
```

- **Rules.** Its rules are the discovery rules from before phase 1, which already looked at the values of `object` columns. It returns `None` where discovery does: for a column that is not pandas categorical and has no non-missing values, and for a column with mixed value types. A pandas categorical column is `"pandas_categorical"` even when all its values are missing, because discovery checks for it before it checks for missing values.
- **Input: always the full column.** Callers pass the whole column, never only the rows being drawn: `table.obs[column]` for discovery and for both table coloring paths, and `shapes_element[column]` for discovery and for the shapes-column path. The paths already did this before phase 1; labels coloring, for example, classified `full_series`, not `region_series`. A subset can classify differently: the rows of one region may hold only the 0s of a 0/1 column, and only 0s classify as continuous.
- **Discovery** uses the result to decide whether a column is offered: `None` means it is not. After phase 2a it no longer stores the kind on the spec (see "Matching a loaded source").
- **The three coloring paths** branch on `.encoding` instead of their own checks:
  - `"string"` keeps the default palette and `coercion_applied=True`;
  - `"pandas_categorical"`, `"boolean"` and `"binary_integer"` may use a stored palette.

  When the result is `None`, the coloring path raises `ValueError`, which the Viewer turns into the "source no longer available" row warning.
- **The shapes-column path no longer reads `value_kind` from the spec.** No coloring path reads a spec's `value_kind` to decide how to color, and coloring always reads the data again. Phase 2a removes the field from the specs (see "Matching a loaded source").
- **The classifier lives in `core`.** `core` must not import from `viewer`, so the classifier has its own value checks, and `is_string_like_series(...)` in `src/spatiato/viewer/_styling.py` was deleted. The viewer modules import the classifier from `core`. `_is_bool_series(...)`, `_is_exact_binary_integer_series(...)`, the separate labels dtype checks and the discovery helpers in `src/spatiato/core/color_source_options.py` were deleted.

What stays outside the classifier, because it is not about the values:

- instance coloring: the role of the table's instance-key column, decided by its name before classification;
- vars: always colored as continuous;
- palette lookup: the table's stored palette for `obs` columns, a companion `_colors` column for shapes columns;
- building colors: labels build a colormap and shapes build per-row RGBA colors; each keeps its own builder.

**Behavior changes.** Tests pinned down the earlier results per column type before the change, so that these two are the only differences:

- Labels coloring of `object`-dtype boolean and 0/1 columns moved from continuous to categorical, matching discovery and shapes.
- A column that discovery would not offer now raises `ValueError` when it is colored, instead of being colored anyway. Before, labels coloring fell through to continuous, which typically drew every object as missing, and the shapes-column path colored by the column's unique values through a fallback in `_build_categorical_shape_style(...)`. That fallback was removed. This happens when a layer loaded earlier is colored again after its column changed. The Viewer already catches the `ValueError` and shows an error card, and in the new flow the row warning.

Spatial Query also colors the primary labels layer through `apply_table_color_source_to_labels_layer(...)`, but it only accepts pandas categorical columns, which classify the same before and after.

### Discovery cost

Discovery classifies every `obs` column of each linked table, and every column of a shapes element, to decide which columns to offer. It keeps doing so (see "Decisions"):

- in the new card, accepting a completer value loads it immediately, so a column that cannot color would only produce an error card: a datetime column, a column of dicts or lists, an all-missing column, an ID column of mixed types;
- skipping the classification saves nothing for a column that is picked, because coloring classifies the column again;
- a filter on the dtype alone was considered and rejected: `object` columns of dicts or mixed types would still be offered and fail when picked.

Discovery runs when the cards are built and after table changes, except for Object Classification's `user_class` updates, which `_on_table_state_changed(...)` skips. It does not run while the user types or selects. Two things make it slower than it needs to be:

- **The classifier loops in Python.** Measured on columns of 1M rows: categorical, boolean and float columns take 0–2 ms; integer columns 23–37 ms, for a Python `set` of every value; `object` columns 110–230 ms, for `.tolist()` and an `all(isinstance(...))` pass per type. Eight such columns together took about 600 ms.
- **Each linked table is classified once per card.** `_rebuild_labels_cards(...)`, `_rebuild_shapes_cards(...)`, `_refresh_labels_card_linked_tables(...)` and `_refresh_shapes_card_linked_tables(...)` call `_get_linked_tables(...)` for every card, and it builds `LinkedTableColorSources.from_table(...)` again each time. A table that annotates ten labels elements has its `obs` columns classified ten times per refresh, and once more for each linked shapes card.

The changes:

- **A vectorized classifier with the same rules.** `classify_color_values(...)` keeps its rules, its order and its results:
  - an integer column reads its unique values with `pd.unique(...)` instead of a Python `set` (2–4 ms on 1M rows);
  - a column of any other dtype, such as `object`, is first classified with `pd.api.types.infer_dtype(values, skipna=True)` (5–10 ms on 1M rows). Answers that match one rule exactly decide directly: `"boolean"` is boolean; `"integer"` goes to the integer rule; `"floating"` and `"mixed-integer-float"` are continuous; `"string"` and `"bytes"` are string. Answers for values that no rule accepts are `None`: date and time types (`"datetime64"`, `"datetime"`, `"date"`, `"timedelta64"`, `"timedelta"`, `"time"`, `"period"`, `"interval"`), `"complex"` and `"decimal"`. Every other answer, such as `"mixed"`, `"mixed-integer"` or `"unknown-array"`, falls back to the current per-value check, so rare columns keep their current result: strings mixed with bytes (`"mixed"`, string), `Fraction` values (`"mixed"`, continuous), integers mixed with `Fraction` values (`"mixed-integer"`, continuous). Each of these answers was checked against the current classifier on sample columns.
- **Each linked table is classified once per pass.** A pass is one rebuild or refresh of the cards. It builds `LinkedTableColorSources` once per table, in a dictionary keyed by table name, and hands every card linked to that table the same object. `LinkedTableColorSources` is a frozen dataclass of tuples, so cards can share it.
  - One dictionary covers the labels cards and the shapes cards of the same pass, so a table that annotates both labels and shapes elements is classified once per event. The full rebuild calls `_rebuild_labels_cards(...)` and `_rebuild_shapes_cards(...)` in one pass, and a table change calls `_refresh_cards_linked_tables(...)` (one method since phase 7b) in one pass. The shapes-only rebuild after a shapes save or reload is a pass of its own.
  - The dictionary lives only for its pass; the next pass classifies again from the current data. It is not a cache kept between passes: that would need invalidation whenever a table changes, and the events do not cover every change. `_on_table_state_changed(...)` skips Object Classification's `user_class` updates on purpose, and edits made outside Spatiato, for example from the console, send no event. Within one pass the tables cannot change, so sharing needs no invalidation. Phase 6 changes this for the refresh after a table change: cards keep the sources of the tables the event does not name, and only the event's table is discovered again (see "Refresh after table changes").
  - Shapes columns are not affected: each shapes card classifies the columns of its own shapes element, once per card build.

Together this brings discovery of a large table with several `object` columns from hundreds of milliseconds per card to tens of milliseconds per pass. Timing is checked by hand on a large table, not in the test suite.

As implemented in phase 3:

- **Timing.** On columns of 1M rows the classifier now takes 2–8 ms for integer columns, against 22–31 ms before, and 16–40 ms for `object` columns, against 83–350 ms. In an `object` column, most of that time is `dropna()` (12–28 ms), which runs before `infer_dtype(...)`, as it ran before the per-value check. `infer_dtype(...)` sees only the non-missing values, so it types the same values the per-value check reads.
- **Integers.** Both integer paths, the integer dtypes and `object` columns that `infer_dtype(...)` calls `"integer"`, read the distinct values with `Series.unique()`. A column with more than two distinct values is `"continuous"` without reading them; otherwise the existing 0/1 rule reads the at most two values.
- **One result changed.** An `object` column of `np.timedelta64` values raised `TypeError` before: numpy makes `np.timedelta64` a subclass of its integer types, so the per-value check took the values as integers and failed to read them as `int`. `infer_dtype(...)` calls the column `"timedelta"`, so it is now `None`. A column that mixes `np.timedelta64` values with other values still goes through the per-value check, and still raises.
- **The pass test uses patched tables.** In `sdata_blobs_multi_region`, `table_multi` annotates `blobs_labels` and `blobs_labels_2`, which are in different coordinate systems, and no table annotates a shapes element, so no single pass has two cards linked to one table. The test patches the element and table names instead, with one table linked to two labels cards and a shapes card.
- **Loading a SpatialData object rebuilt the cards twice.** When the active coordinate system changes with the load, as it does on a first load, `set_sdata(...)` emits `coordinate_system_changed` and then `sdata_changed`, and the Viewer widget rebuilt every card on both, so each linked table was discovered twice. This predated phase 3 and was fixed after it: `_on_app_state_coordinate_system_changed(...)` now only clears the action feedback for a change with `source="set_sdata"`, and `refresh_from_sdata(...)` rebuilds the cards once.

### Adapter changes (`src/spatiato/viewer/adapter.py`)

1. **Membership signals.** Add two payload-free invalidation signals:

   ```python
   # Emitted when the set/order of live labels layers (primary or styled) changes.
   labels_layers_changed = Signal()
   # Emitted when the set/order of live shapes layers (primary or styled) changes.
   shapes_layers_changed = Signal()
   ```

   Emit them at the same five points as `image_layers_changed`:

   - `_handle_registered_binding(...)`, after a binding is registered for a layer already in the viewer;
   - `_on_viewer_layer_inserted(...)`, for a layer registered before it is added to the viewer;
   - `_on_viewer_layer_removed(...)`, decided before the binding is unregistered, as `had_usable_image_semantics` is today;
   - `_on_viewer_layers_reordered(...)`, when any labels or shapes binding is live;
   - `_remove_layer_from_viewer_and_registry(...)`, in its fallback for viewers that do not emit napari's removal event.

   Every `LabelsLayerBinding` counts for `labels_layers_changed`, and every `ShapesLayerBinding` counts for `shapes_layers_changed`, whatever their role. Unlike `_is_usable_image_binding(...)`, no SpatialData object or coordinate system is required: consumers filter on both when they re-query, so an extra emission costs nothing. The existing `_is_labels_binding(...)` and `_is_shapes_binding(...)` helpers express this.

   `sync_primary_shapes_layer_binding(...)` also emits `shapes_layers_changed`. It replaces the binding object of a live primary shapes layer, and the Annotation widget calls it after writes. Card rows hold binding objects and are kept only while the binding object is unchanged, so they must be told to re-read. It still does not emit `primary_shapes_layer_registered`: that is the registration event the Annotation widget reacts to, and avoiding it is why the method exists. `shapes_layers_changed` only asks consumers to re-query.

   Like `image_layers_changed`, the new signals carry no payload; consumers re-query the registry. The existing `primary_labels_layers_changed` and `primary_shapes_layer_registered` stay as they are for their current consumers.

2. **Remove one styled layer.**

   ```python
   def remove_styled_labels_layer(
       self, sdata, labels_name, coordinate_system, *, style_spec
   ) -> Labels | None: ...

   def remove_styled_shapes_layer(
       self, sdata, shapes_name, coordinate_system, *, style_spec
   ) -> Shapes | Points | None: ...
   ```

   They follow `remove_image_overlay_channel(...)`: return `None` when nothing matches, raise `ValueError` when more than one live layer matches.

   Detecting more than one match needs every live layer for a spec. Today `get_loaded_styled_labels_layer(...)` / `get_loaded_styled_shapes_layer(...)` return only the first match, and `get_loaded_styled_labels_layers(...)` / `get_loaded_styled_shapes_layers(...)` return every styled layer of the element, whatever its spec. The `get_loaded_styled_*_layers(...)` functions get an optional `style_spec` filter, passed on to `_matches_labels_binding(...)` / `_matches_shapes_binding(...)`, and the remove functions use it.

3. **Specs without `value_kind`.** See "Matching a loaded source" below. Remove `value_kind` from `TableColorSourceSpec` and `ShapeColumnColorSourceSpec`, from the specs that discovery, the var sources and Spatial Query build, and from the `"instance"` checks in the coloring code.

   Each of the three `"instance"` checks becomes one name test: a spec colors instances exactly when it is an `"obs_column"` source for the table's instance-key column. Each check today also has an inner guard that raises "Instance ID coloring must use the table instance key …" for a spec that claims `"instance"` for another column. Once the outer test is only the name test, that guard can never be reached, so it is deleted. The checks are in `apply_table_color_source_to_labels_layer(...)`, `apply_table_color_source_to_shapes_layer(...)` and `_get_table_color_values_by_instance(...)`.

   The lookups by spec need no change: `_matches_labels_binding(...)`, `_matches_shapes_binding(...)` and `LayerBindingRegistry.find_bindings(style_spec=...)` keep comparing whole specs, which now compares exactly the fields that name the data.

4. **Fill on the shapes binding.** Add `fill: bool = False` to `ShapesLayerBinding`, so the Fill state of a styled shapes layer is read from live state rather than kept by the card (see "Shapes Fill"):

   - `ShapesLayerBinding.__post_init__(...)` rejects `fill=True` unless the binding is styled and rendered as `Shapes` (`shapes_rendering_mode == "shapes"`);
   - `LayerBindingRegistry.register_shapes_layer(...)` and `ViewerAdapter.register_shapes_layer(...)` accept `fill`;
   - `ensure_styled_shapes_loaded(..., fill=...)` records `fill` on the binding of a layer rendered as `Shapes`. For a point-radius layer rendered as `Points` it records `False`, since fill has no effect there. Callers need not know the rendering mode: the Fill checkbox exists only for rows rendered as `Shapes`, and a restyle passes the binding's own `fill`, so normalizing instead of raising only guards a caller that passes `fill=True` for a `Points` layer;
   - when an existing styled layer is restyled with a different `fill`, its binding is replaced. Build the new binding with `dataclasses.replace(binding, fill=fill)`, which keeps every other field, including `source_row_id_by_rendered_row`, `source_shapes_index_feature_name` and `skipped_geometry_count`, which registering again through `register_shapes_layer(...)` would otherwise need passed again. Store it with a new `LayerBindingRegistry.replace_binding(binding)`, which replaces the binding of `binding.layer` and raises `ValueError` when that layer has no binding yet. Today the registry can only store a binding it builds itself from keyword arguments, and `_register_binding(...)`, which stores a ready-made one, is private. The adapter then calls `_handle_registered_binding(...)`, so the replacement emits `shapes_layers_changed`. The binding is replaced only after the restyle succeeds, so it always records the fill the layer shows. When `fill` is unchanged, the binding is left as it is, so a plain restyle emits no membership signal and the card keeps its rows.

5. **A failed first load leaves no layer.** Today `ensure_styled_labels_loaded(...)` and `ensure_styled_shapes_loaded(...)` add a new layer to the viewer and register it before they color it. Coloring can raise `ValueError`: when the table, column or var is gone, and since phase 1 when a column can no longer color a layer. The new layer then stays in the viewer, registered as a styled layer but never colored, and the Viewer only shows an error card. In the new flow, registering would give that layer a row in the loaded list, for a source that never loaded.

   The rule:

   - a layer the call creates is colored before it is added to the viewer and registered: build, color, add, register. A coloring failure then leaves nothing behind. Coloring uses only the layer and the SpatialData object, never the viewer or the binding registry:
     - labels coloring reads the table and sets the layer's colormap and features;
     - shapes coloring also needs `source_row_id_by_rendered_row` and `source_shapes_index_feature_name`. Today it reads them from the binding, which does not exist before registration. They are the same values that `_build_shapes_layer(...)` returns in `_BuiltShapesLayer` and that registration copies into the binding, so a newly built layer takes them from `_BuiltShapesLayer`. A restyle of an existing layer still reads them from its binding.

     This relies on napari keeping a layer's colormap, colors and features when the layer is added to the viewer; an adapter test checks it (see "Tests");
   - when registering fails, the new layer is removed with `_remove_layer_after_failed_registration(...)` and the error is raised again. The shapes path already does this, because the Annotation widget would otherwise adopt the unregistered `Shapes` layer as a new annotation layer. The labels path gets it too: nothing reacts to an unregistered `Labels` layer today, but the two paths stay the same;
   - neither failure emits `labels_layers_changed` or `shapes_layers_changed`: the layer is never registered, and removing an unregistered layer emits nothing. The card never shows a row for it;
   - an existing layer whose restyle fails stays as it is, registered and with its last colors, and its row gets the warning (see "Refresh after table changes" and "Decisions"). Only a layer the call created is removed.

   `rebuild_styled_shapes_layer(...)` in phase 8 follows the same order (see "Shapes geometry writes").

6. **Every layer of one element.** `_get_live_labels_bindings(...)` (see "Viewer widget") splits the live layers of one labels element into the primary layer and the styled layers, in napari layer order, and raises `ValueError` for duplicates. For that it needs every labels layer of the element, of both roles. No existing lookup gives that:

   - `get_loaded_primary_labels_layer(...)` returns only the first primary layer, so a duplicate primary layer cannot be detected;
   - `get_loaded_styled_labels_layers(...)` returns only the styled layers;
   - the adapter does not give widgets its viewer, and `LayerBindingRegistry.find_bindings(...)` follows registration order and can hold the binding of a layer that is not yet in the viewer.

   Add

   ```python
   def get_loaded_labels_layers(
       self, sdata, labels_name, coordinate_system=None
   ) -> list[Labels]: ...
   ```

   It returns every registered labels layer of the element that is in the viewer, primary and styled, in viewer order, as `get_loaded_image_layers(...)` does for images. It is added in phase 5. Phase 7 adds `get_loaded_shapes_layers(...)` for the shapes card in the same way. It filters with `_is_semantic_shapes_layer(...)`, which accepts `Shapes` and `Points`, so point-radius layers rendered as `Points`, primary and styled, are included.

7. **One membership signal per primary shapes swap** (decided, phase 7). `replace_primary_shapes_layer(...)` adds and registers the replacement before it removes the old layer, so that a failure leaves the old layer in place. Registering emits `shapes_layers_changed` while both layers are live. The shapes card would then see two primary layers for one element: `_get_live_shapes_bindings(...)` raises for duplicates, and the Viewer shows a membership error on the card and an error card. Removing the old layer emits again and clears the card's error, but the error card stays. Shapes Annotation calls `replace_primary_shapes_layer(...)` on every reload of a shapes element, so every reload would show it.

   The adapter therefore holds back `shapes_layers_changed` during the swap. A private context manager, for example `_deferred_membership_signals()`, records which membership signals were asked for inside it and emits each of them at most once on exit, also when the swap raises. A signal nothing asked for is not emitted: a failed build, or a failed registration whose unregistered replacement is removed, changes no membership and emits nothing. For the context manager to see every emission, all emissions of `labels_layers_changed` and `shapes_layers_changed` go through one helper, including those from napari's `removed` callback (`_on_viewer_layer_removed(...)`) and from `sync_primary_shapes_layer_binding(...)`. Other signals, such as `primary_shapes_layer_registered`, are not held back. `rebuild_styled_shapes_layer(...)` in phase 8 swaps in the same order and uses it too (see "Shapes geometry writes").

   As implemented in phase 7a:

   - **Helper**: `_emit_membership_signal(signal_name)` takes `"labels_layers_changed"` or `"shapes_layers_changed"`. Every emission of the two signals in the adapter goes through it.
   - **Context manager**: `_deferred_membership_signals()` keeps the signals asked for in insertion order and emits them in that order. A nested block leaves the emission to the outermost one; no code nests it today.
   - **Swap**: the whole of `replace_primary_shapes_layer(...)` after looking up the old layer runs in the block, including restoring the layer name, so the signal comes after the name is restored.
   - **Docs**: "Membership signals" in `docs/development/styled_layers.md` describes the held-back swap and `get_loaded_shapes_layers`.
   - **Tests** in `tests/test_viewer_adapter.py`: the swap emits once, after the registration signal, and a listener then finds only the replacement; a failed build or registration emits nothing; a failed removal of the old layer emits once, and a listener then finds only the old layer; the context manager emits each signal once in order, also when the block raises, and nested blocks emit at the end of the outermost one; `get_loaded_shapes_layers(...)` returns the element's layers in viewer order and includes `Points` layers.

### Shared layer row

Split today's `_ImageLayerRow` into a neutral base class and an image subclass (see "Decisions").

New module `src/spatiato/widgets/layer_row.py` with `_LayerRow`:

- accepts any `BaseLayerBinding`;
- has the eye toggle, label and remove button, syncs visibility from `layer.events.visible`, and has an idempotent `dispose()`;
- emits identity-free intents (`remove_requested`, `visibility_change_requested`) and never mutates the layer. Its docstring states this contract generally; it is the contract `_ImageLayerRow` documents today;
- has a warning state, used for "source no longer available";
- lets an owner or subclass add extra controls between the label and the remove button, used for **Fill** on shapes rows.

`src/spatiato/widgets/image_layer_row.py` keeps `_ImageLayerRow(_LayerRow)`. It adds the color button, the `layer.events.colormap` subscription and the colormap sync. The image-specific helpers stay in that module: `_binding_channel_index`, `_binding_channel_name`, `_colormap_presentation_from_layer`, `_solid_color_from_layer` and `_normalized_color_or_none`. The imports in `widgets/viewer/widget.py`, `widgets/viewer/image_widget.py` and `widgets/histogram/widget.py` do not change.

Users of each row class:

- image Stack and Overlay rows, and Histogram rows: `_ImageLayerRow`, unchanged;
- primary labels and primary shapes rows, and styled labels rows: `_LayerRow`;
- styled shapes rows: `_LayerRow`, with a **Fill** checkbox that the loaded list adds with `add_control(...)` when the layer is rendered as `Shapes` (see "Shapes Fill" below); no row subclass.

The color button must not move into `_LayerRow`. In the installed napari, `Shapes` and `Points` layers have no `colormap` event, so subscribing to it fails for shapes rows, and point-radius shapes are rendered as `Points`. `Labels` layers do have the event, but the colormap helpers detect solid colors in image colormaps and give no meaningful preview for a labels colormap.

As implemented in phase 4:

- **Warning state**: `set_warning(message)` shows a warning icon between the controls and the remove button, with the message as its tooltip and accessible name; `set_warning(None)` hides it. `warning_message` returns the current message. The label is not changed. The icon is painted by `create_warning_icon(...)` in `src/spatiato/widgets/shared_styles.py`, like the eye icon, so it does not depend on a font having a warning glyph.
- **Extra controls**: `add_control(widget)` inserts a widget after the label and before the warning icon, in the order the controls are added. The owner connects the control's signals; the row only lays it out. `_ImageLayerRow` adds its color button this way, so the image row keeps its layout: eye, label, color button, remove button.
- **Tab order**: Qt orders Tab focus by when a widget became a child of the row, and a control is added after the remove button. `add_control(...)` therefore also sets the Tab order with `QWidget.setTabOrder(...)`: eye button, controls in the order they were added, remove button. Without it, the image row's Tab order became eye, remove button, color button.
- **Object names**: the row and its widgets are named from a per-class prefix, `_object_name_prefix`: `layer_row`, `layer_visibility_button`, `layer_label`, `layer_warning_label` and `layer_remove_button` for `_LayerRow`. `_ImageLayerRow` sets `"image_layer"` and keeps its earlier names.
- **Construction**: `_LayerRow.__init__(...)` connects and renders only the visibility state, and never calls a method a subclass overrides, because the subclass has not built its own widgets yet. `_ImageLayerRow` builds its color button, connects `layer.events.colormap` and renders the colormap after `super().__init__(...)`. `dispose()` stays in `_LayerRow`, idempotent; a subclass extends `_disconnect_layer_events()` to disconnect its own events.

### Labels card (`src/spatiato/widgets/viewer/labels_widget.py`)

Replace `add_update_requested` with focused intents, following `_ImageCardWidget`:

```python
primary_load_requested = Signal(str)                # labels_name
primary_remove_requested = Signal(str)              # labels_name
primary_visibility_requested = Signal(str, bool)    # labels_name, visible
styled_source_add_requested = Signal(str, object)   # labels_name, TableColorSourceSpec
styled_source_remove_requested = Signal(str, object)
styled_sources_remove_all_requested = Signal(str)
styled_source_visibility_requested = Signal(str, object, bool)
```

and a reconcile method:

```python
def set_loaded_labels_bindings(
    self,
    *,
    primary_binding: LabelsLayerBinding | None,
    styled_bindings: Sequence[LabelsLayerBinding],
) -> None: ...
```

It follows `set_loaded_image_bindings(...)`: validate the whole snapshot first, keep rows whose binding is unchanged, build rows for new bindings, dispose rows for absent ones, never mutate napari layers. Row intents use `partial(..., expected_binding)` and are checked against the current row before they are forwarded.

The loaded list (count label, "Remove all", scroll area capped at 10 rows, empty state, and the reconcile of styled rows) is built as a widget of its own, so the shapes card reuses it. The two cards duplicated their color-source control logic until phase 7b moved it into a shared base class (see "Shapes card"); the loaded list was never duplicated.

The loaded list is `_StyledLayerList`, in a new module `src/spatiato/widgets/viewer/styled_layer_list.py`. It takes the image card's presentation without changing the image card's behavior:

- the two stylesheets it shares with the image card, `_SUBSECTION_LABEL_STYLESHEET` and `_CHANNEL_PANEL_STYLESHEET` in `image_widget.py`, move to `src/spatiato/widgets/viewer/styles.py` as public constants, and `image_widget.py` imports them from there;
- the list has its own row cap and scroll-height code, following `_set_channel_scroll_height(...)`. The image card keeps its own.

The card and the loaded list have a `dispose()`, as `_ImageCardWidget` does, which disposes their rows so the rows disconnect from napari's layer events. Before phase 5, `_rebuild_labels_cards(...)` and `_clear_cards(...)` in the Viewer widget only cleared the layout. That was fine while labels cards held no rows, but a deleted row would stay connected to its layer's `visible` event. The Viewer widget therefore disposes the labels cards before it clears them, in a `_dispose_labels_cards()` called from both places, as `_dispose_image_cards()` is for image cards.

The loaded list also holds the "source no longer available" warnings, as a mapping from spec to message, and applies them every time it reconciles its styled rows. They are not stored on the rows: a row is rebuilt whenever its binding object changes, for example on a Fill replacement or a geometry rebuild, and a flag on the row would be lost. `ViewerWidget` sets and clears a warning through the card:

```python
def set_styled_source_warning(
    self, style_spec: TableColorSourceSpec | ShapeColumnColorSourceSpec, message: str | None
) -> None: ...
```

A warning is cleared after a successful restyle of its source, and dropped when its layer is no longer live at reconcile time or when the card is rebuilt, for example on a coordinate-system change. Shapes cards keep their warnings when a shapes save or reload rebuilds them (see "Shapes card").

The card no longer emits `LabelsLoadRequest`, and the type is deleted. The status-card builders in `src/spatiato/widgets/viewer/status_card.py` read only the labels name and `selected_color_source` from it today, so they take those directly:

```python
def build_primary_labels_loaded_card_spec(labels_name: str, result: LabelsLoadResult) -> _ViewerStatusCardSpec: ...
def build_styled_labels_card_spec(
    labels_name: str, style_spec: TableColorSourceSpec, result: LabelsLoadResult
) -> _ViewerStatusCardSpec: ...
```

As implemented in phase 5:

- **"Color source" without sources**: when the selected linked table offers no source, or there is no linked table, the combo holds one disabled "No color sources" entry instead of being empty, and the search field is disabled.
- **Search field**: it accepts the exact name of an offered source, otherwise the only case-insensitive match, as the image card's channel search does. Its placeholders are "Search and add obs columns" and "Search and add vars". It stays enabled when every source of the selected entry is loaded; it then offers no completions, like the image card. Text that names no offered source does nothing. A failed load keeps the text; a successful load clears it with `clear_after_accepted_completion(...)`.
- **Membership errors**: `set_labels_membership_error(...)` shows the error above the form and disables the primary row, the loaded list and the search field, like the image card. The next valid snapshot clears it.
- **Viewer handlers**: `_load_primary_labels_layer(labels_name)` replaces `_add_or_update_primary_labels_layer(...)`; it calls `ensure_labels_loaded(...)` as before. The other handlers are `_remove_primary_labels_layer(...)`, `_change_primary_labels_visibility(...)`, `_add_styled_labels_source(...)`, `_remove_styled_labels_source(...)`, `_remove_all_styled_labels_sources(...)` and `_change_styled_labels_visibility(...)`. Removals show "Labels Layer Removed", "Colored Overlay Removed" or "Colored Overlays Removed".
- **Row labels**: a row is kept while its binding object is unchanged, as in the image card. When table names are switched on or off, because the number of linked tables crossed one while colored layers are loaded, the list relabels its kept rows with `_LayerRow.set_display_label(display_label, accessibility_label=...)` instead of rebuilding them, so keyboard focus on a row survives. The setter updates the label text, the label's accessible name, and the accessible names and tooltips of the eye and remove buttons. Controls added with `add_control(...)` are not updated (see "Shapes Fill").
- **Element check in the image card**: `set_loaded_image_bindings(...)` now also rejects a Stack or Overlay binding of another image before any row changes, as `set_loaded_labels_bindings(...)` does for labels.
- **Tests**: `tests/test_styled_layer_list.py` covers the loaded list and the card on their own: the reconcile, intent from replaced rows, warnings across row rebuilds, table names on kept rows, and validation before any row changes.
- **Value-first row labels**: rows were first labelled `table_multi · obs: leiden`, so a long table name hid the picked value. A row now reads `leiden · obs`, with ` · table_multi` appended when the element has more than one linked table. On hover, a label shows its full text only when it is elided, as the image card's rows do. An always-shown tooltip naming the table ("Colored by leiden in obs of table table_multi") was tried and dropped: with one linked table the table name is already in the card's **Linked table** field, and with several it is part of the label, so the shared hover rule is enough. The napari layer names (`blobs_labels[obs: leiden]`) are not changed yet.
- **Found, not fixed** ([#143](https://github.com/vibspatial/spatiato/issues/143)): a race between the points widget and napari. The points widget loads the values of the selected points element in a background thread. While napari slices a layer on the main thread, its dask cache (`napari.utils._dask_utils._DASK_CACHE`) is a global dask callback, so it is active for the background compute too. `dask.cache.Cache._finish` clears the shared task timings when either compute finishes, and the other then raises `KeyError` in `_posttask`. Building a labels layer while the points values are still loading can fail this way; it predates this feature, since **Add / Update** built the same layer.
- **Points values load only while the Points section is open**: until now, `set_sdata(...)` and every coordinate-system change started the points value loading when the SpatialData object had points, whether or not the Points section was open. On a Xenium store, that load ran Dask over all transcripts for about 10 s, and labels layers picked meanwhile loaded several times slower, var sources most (they run Dask too; obs sources do not). It also made the race above likely in the tests: one labels test failed under `pytest -n auto`. In the non-tiled flow, `_bind_points_source(...)` now binds the source but starts `load_value_source()` only when the Points section is open, and opening the section (`_on_points_section_toggled(...)`) starts the load when the values are not loaded yet. Changing the points element or index column happens in the open section, so it still loads at once. The tiled flow did not preload and is unchanged. The race remains possible when a labels layer is loaded while the Points section is open and its values are still loading. The `no_points_value_loading` test fixture that stopped the load in the labels tests is removed.

### Shapes card (`src/spatiato/widgets/viewer/shapes_widget.py`)

Same structure as the labels card, and it reuses the labels card's loaded-list widget. The differences are:

- sources can also be `ShapeColumnColorSourceSpec`;
- a styled row has a **Fill** checkbox only when its layer is rendered as `Shapes` (see "Shapes Fill").

**Shapes-column sources are classified from the current column when they are colored**, through the shared classifier (see "Shared value classification"). This matters for the shapes card: a shapes-column layer is restyled with its stored spec when its Fill is toggled or its geometry is rebuilt (see "Shapes geometry writes"), and the column's values may have changed since the source was listed, for example after the shapes element was saved or reloaded.

The card no longer emits `ShapesLoadRequest`, and the type is deleted. As for labels, the builders take the shapes name and the spec directly: `build_primary_shapes_loaded_card_spec(shapes_name, result)` and `build_styled_shapes_card_spec(shapes_name, style_spec, result)`, where `style_spec` is a `ShapeColumnColorSourceSpec | TableColorSourceSpec`.

**A shared base class for the two cards** (decided, phase 7b). The shapes card has the same primary row, search field, loaded list, reconcile, membership error and add feedback as the labels card. Copied, that is most of `labels_widget.py`, and the two copies would drift apart. 7b therefore first moves the shared part of `_LabelsCardWidget` into a base class, for example `_ElementCardWidget` in a new module `src/spatiato/widgets/viewer/element_card.py`, and makes the labels card a subclass of it. The labels tests are the safety net: they keep passing, apart from renames. Then the shapes card becomes a second subclass. The signals are already named without `labels`. Public names that say `labels`, such as `set_loaded_labels_bindings(...)` and `set_labels_membership_error(...)`, get neutral names in the base class, and the Viewer and the tests follow the rename.

A subclass sets the class attributes `_element_kind`, `_binding_type` and `_object_names`, stores its own state, and calls `_initialize_controls()` last in its `__init__`: the base `__init__` builds the widgets but calls no method a subclass overrides. By default the **Color source** combo offers the entries and sources of the selected linked table, which is all the labels card offers. The shapes card keeps its `shape_column_color_sources` argument, which the Viewer builds with `get_shape_column_color_source_options(...)` as today, and overrides:

- `_kind_entries()`: the "Shapes column" entry (`ColorSourceKindEntry(label="Shapes column", source_kind="shape_column")`) first, when the element has columns that can color it, then the base entries;
- `_sources_for()`: the element's own columns for that entry, whichever table is selected, otherwise the base sources;
- `_value_field_text()`: the search field texts for `"shape_column"` (see "Names and defaults"), otherwise the base texts. Without this override, the "Shapes column" entry would show the form label "Value source" and the placeholder "No color sources".

The Fill intent comes with the Fill checkbox (see "Shapes Fill").

**A shapes element without a linked table** still offers its own columns: the **Linked table** combo shows a disabled "No linked tables" entry, as in the labels card, and the **Color source** combo offers "Shapes column".

**Names and defaults** (decided, phase 7b):

- **Neutral names**: `set_loaded_labels_bindings(...)` becomes `set_loaded_bindings(...)`, and `set_labels_membership_error(...)` becomes `set_membership_error(...)`. The base class stores the element name as `element_name`. The labels card keeps `labels_name` and the shapes card `shapes_name` as read-only properties for it, so the Viewer code and the tests keep reading naturally.
- **Object names**: each subclass supplies the object names of its widgets in `_object_names`, as the `_LayerRow` subclasses do with `_object_name_prefix`. The labels card keeps its names, for example `viewer_widget_linked_table_combo_<name>`. The shapes card keeps its five current names (`viewer_widget_shapes_card_<name>`, `viewer_widget_shapes_card_title_<name>`, `viewer_widget_shapes_linked_table_combo_<name>`, `viewer_widget_shapes_color_source_kind_combo_<name>` and `viewer_widget_shapes_color_source_value_input_<name>`) and adds `viewer_widget_shapes_membership_warning_<name>`, `viewer_widget_shapes_primary_container_<name>` and `viewer_widget_load_shapes_button_<name>`, like `viewer_widget_load_labels_button_<name>`. The loaded list keeps its names without an element-kind prefix: SpatialData requires element names to be unique across element types.
- **Order of the "Color source" entries**: "Shapes column" comes first, before the entries of the selected linked table, as it does today. The combo defaults to its first entry, so a shapes card with colorable columns opens on "Shapes column": those columns are offered whichever table is selected.
- **Search field texts**: for the "Shapes column" entry, the form label "Shapes column", as today, and the placeholder "Search and add shapes columns", next to the labels card's "Observation" / "Search and add obs columns" and "Var" / "Search and add vars".

**Row warnings survive a shapes save or reload** (decided, phase 7b). A save or reload of any shapes element rebuilds every shapes card (`_refresh_shapes_section(...)`), and a rebuilt card starts without warnings. The layers stay, with their stale colors, but their warnings would be gone. `_refresh_shapes_section(...)`, the shapes-only refresh after a save or reload, therefore collects the warnings of the old cards, by shapes name and spec, before it rebuilds the cards, and sets them on the new cards after the rebuild. `_rebuild_shapes_cards(...)` refreshes each new card's membership while it builds it, so the rows exist by then. `set_styled_source_warning(...)` ignores a source without a row, so a warning whose layer is gone is dropped. The carry-over is not in `_rebuild_shapes_cards(...)`, because the full refresh after a coordinate-system change or a new SpatialData object calls it too, and that refresh drops every warning, for labels and shapes alike, together with the layers. The loaded list only has `warning_for(spec)` today, so it gets a read accessor for all its warnings, `warnings`, which returns a copy of the mapping from spec to message. The card passes it on as `styled_source_warnings`, next to `set_styled_source_warning(...)`, so the Viewer widget keeps talking to the card and not to its list. Phase 8 rebuilds the styled layers of the written element after the cards are rebuilt, and sets or clears their warnings (see "Shapes geometry writes").

As implemented in phase 7b:

- **Base class**: `_ElementCardWidget` in `src/spatiato/widgets/viewer/element_card.py`. Its widget names come from `_ElementCardObjectNames`, one prefix per widget. `_LabelsCardWidget` sets the three class attributes, calls `_initialize_controls()`, and keeps `labels_name` as a read-only property.
- **Binding checks**: the card checks the type, role and element of each binding, not its spec. `LabelsLayerBinding` rejects a spec that is not a `TableColorSourceSpec` when it is created.
- **One role field**: see "Decisions".
- **Shapes card**: `_ShapesCardWidget` in `src/spatiato/widgets/viewer/shapes_widget.py` stores its shapes columns before it calls `_initialize_controls()`, and overrides `_kind_entries()`, `_sources_for()` and `_value_field_text()`. The shapes test data has no table, so the test that loads a table source uses a stubbed `ensure_styled_shapes_loaded(...)` that registers a real layer.
- **Fill checkbox**: as decided in "Shapes Fill". The checkbox's `toggled` signal is connected to the list directly; the row only lays it out. To move focus to a rebuilt row's checkbox, the list shows that row first, because a row added to a shown list is shown by the layout only later, and a hidden widget cannot take focus. A focus test checks this on the offscreen platform the tests use.
- **Tests with Shapes Annotation**: `tests/test_multi_widget_backed_zarr.py` has a napari-like dummy viewer, `_NapariLikeViewer`, whose selection reports active-layer changes and whose `add_layer(...)` makes the new layer active; like napari's, the selection reports nothing when the active layer is set again. Run with the adapter's held-back membership signals switched off, the reload test fails on its check that no "Shapes Membership Error" card was shown, so it guards phase 7a.

### Viewer widget (`src/spatiato/widgets/viewer/widget.py`)

Mirror the image handlers:

- `_get_live_labels_bindings(...)` / `_get_live_shapes_bindings(...)`: partition the live bindings of one element in the active `sdata` and coordinate system into the primary binding and the styled bindings, in viewer order. Raise `ValueError` for duplicates. They read the layers through `get_loaded_labels_layers(...)` / `get_loaded_shapes_layers(...)` (see "Adapter changes", item 6).
- `_dispose_cards(cards)`: `_rebuild_labels_cards(...)` / `_rebuild_shapes_cards(...)` and `_clear_cards(...)` call it before they clear the layout (see "Labels card"). Phase 5 had `_dispose_labels_cards()`; phase 7b replaced it, and the image cards' `_dispose_image_cards()`, with this one function. `_rebuild_shapes_cards(...)` does not call `_cancel_pending_annotation_restyles()`: it runs on every save and reload in Shapes Annotation, which must not drop a pending restyle. From phase 7c, `_rebuild_labels_cards(...)` does not call it either; the full refresh does (see "Shapes in phase 7").
- `_refresh_card_membership(card)`, one method for both card types: call the reconcile method, or report a card-scoped membership error. Phase 5 had `_refresh_labels_card_membership(card)`; phase 7b replaced it, and the duplicate rule in the two `_get_live_*_bindings(...)` moved to one function, `_split_live_bindings(...)`.
- Connect `labels_layers_changed` / `shapes_layers_changed` to refresh every labels / shapes card. Refresh each card once when it is built in `_rebuild_labels_cards(...)` / `_rebuild_shapes_cards(...)`.
- Add handlers: when the source is already live, reconcile and activate its layer. Otherwise call `ensure_styled_labels_loaded(...)` / `ensure_styled_shapes_loaded(...)`, activate the new layer and show the existing status card (`build_styled_labels_card_spec(...)` / `build_styled_shapes_card_spec(...)`). When the load raises `ValueError`, show the error card as today. The adapter leaves no layer behind (see "Adapter changes", item 5), so no row appears and the source stays in the completer.
- Add remove, remove-all and visibility handlers. They resolve the live binding before mutating, as `_remove_image_stack_layer(...)` and `_change_image_overlay_channel_visibility(...)` do.
- Add primary load, remove and visibility handlers. `_load_primary_labels_layer(labels_name)` replaced `_add_or_update_primary_labels_layer(...)` in phase 5, and phase 7b replaced it with `_load_primary_layer(element_name)` for both card types (see "Shared handlers"). It calls `ensure_labels_loaded(...)` / `ensure_shapes_loaded(...)` as before.
- `_remove_primary_layer(...)` first resolves the live primary binding with `_resolve_live_primary_binding(...)`. It returns when no primary layer is live, and shows the error card on `ValueError`, also for two live primary layers. Only then does it remove the layer. From phase 7d, for a shapes card it asks the removal participant in between, with `binding.layer` in the removal request. After a yes, it resolves the live primary binding again and removes the layer only when it is still that layer; after a no, it shows nothing (see "Primary layer row").

**Shared handlers** (decided, phase 7b). Compared line by line, the labels and shapes handlers differed only in the element kind, the adapter method and status-card builder named after it, and the wording of the status cards. One set of handlers therefore serves both card types, connected by `_connect_card(card)`:

- `_load_primary_layer(...)`, `_remove_primary_layer(...)`, `_change_primary_visibility(...)`, `_add_styled_source(...)`, `_remove_styled_source(...)`, `_remove_all_styled_sources(...)` and `_change_styled_visibility(...)`. Each finds the card with `_find_card(element_name)`, which looks in both card lists: SpatialData requires element names to be unique across element types;
- four methods pick the adapter call and status-card builder for the card's kind: `_ensure_card_primary_loaded(...)`, `_ensure_card_styled_loaded(...)`, `_remove_card_primary_layer(...)` and `_remove_card_styled_layer(...)`. `_get_live_card_bindings(...)`, `_resolve_live_primary_binding(...)` and `_resolve_live_styled_binding(...)` do the same for the live bindings;
- `_refresh_cards_linked_tables(...)` refreshes the linked-table sources of both card types, replacing `_refresh_labels_card_linked_tables(...)` and `_refresh_shapes_card_linked_tables(...)`;
- shapes-only behavior gets its own handler or one branch: the Fill handler, and the 7d question in `_remove_primary_layer(...)`;
- deleted with the old shapes card: `_add_or_update_shapes_layer(...)`, `_add_or_update_primary_shapes_layer(...)` and `_add_or_update_styled_shapes_layer(...)`.

**One word for styled layers** (decided, phase 7b). The rows already said "colored layer". The status cards now say it too, for labels and shapes alike, instead of "colored overlay" for labels and "styled shapes layer" for shapes. The texts are built from the element kind (`labels` or `shapes`, from the card's `element_kind`):

- loading: "Labels Layer Created/Updated" and "Shapes Layer Created/Updated" for a primary layer, and "Colored Layer Created/Updated" with `Created colored layer "<source_label>" on <kind> element "<name>".` for a styled layer;
- errors: "Labels Load Error" / "Shapes Load Error" for a failed primary load, "Labels Layer Error" / "Shapes Layer Error" for a failed primary removal or visibility change, "Colored Layer Error" for a failed add, removal or visibility change of a styled layer, or a Fill change whose live layer cannot be resolved (a failed Fill restyle shows only the row warning, see "Shapes Fill"), and "Labels Membership Error" / "Shapes Membership Error";
- removals: "Labels Layer Removed" / "Shapes Layer Removed" with `Removed <kind> layer for "<name>" from the viewer.`, "Colored Layer Removed" with `Removed colored layer "<source_label>" from <kind> element "<name>".`, and for **Remove all**, "Colored Layers Removed" with `Removed all colored layers of <kind> element "<name>".`

### Refresh after table changes

Today a user restyles a loaded layer after a table change by clicking **Add / Update** again. Once a loaded source is no longer offered in the completer, that route is gone, so the Viewer restyles loaded layers itself. This is decided (see "Decisions"): the restyle is automatic and scoped, and rows get no refresh button.

The rule, in `ViewerWidget._on_table_state_changed(...)`, is the same for every source and every kind of change: a loaded styled layer is restyled when the event is about data the layer reads. All of these must hold:

- **Same table**: the spec's `table_name` is `event.table_name`.
- **A path the layer reads changed**: `event.paths` contains one of the paths that `_paths_read_by(spec)` returns.
  - An `obs` source reads `TableComponentPath("obs", (column,))`, and its stored palette, `TableComponentPath("uns", (f"{column}_colors",))`, which `resolve_table_categorical_palette(...)` reads.
  - A var source reads `X[:, var]` or `layers[<layer>][:, var]`. `TableComponentPath` cannot name those: it accepts only `obs`, `obsm` and `uns`, and raises `ValueError` for other components. `_paths_read_by(...)` therefore returns no path for a var source, with a comment saying why, so var sources are never restyled today. They go through the same check, without a branch of their own in the restyle code. A future producer that changes `X` or `layers` needs `TableComponentPath` to accept those components and `_paths_read_by(...)` to return them; the restyle code does not change.
- **For a changed column, the layer's element is affected**: when the match is an `obs` path, the layer's element, labels or shapes, must be in `event.regions`, which a producer sets to the elements whose rows changed. A palette path ignores `event.regions`: the stored colors are shared by every element the table annotates.

Any other change restyles nothing: another table, another column, an `obsm` or other `uns` entry, or an `obs` change for another element. Checking an event against the loaded styled layers compares their specs with the event's table and paths, and reads no data. A layer's data is read only when it matches. Without a loaded styled layer that reads the changed data, a table change costs nothing.

The rule does not depend on `change_kind`. A rule by change kind was planned first: restyle every layer of the table for `"rebuilt"` and `"reloaded"`, and warn for `"removed"`. But `"rebuilt"` comes only from Spatial Query's canonical centers and `"removed"` only from Feature Extraction's feature matrices, both with `obsm` and `uns` paths that no styled layer reads, so that rule would restyle or warn for nothing. A column that disappears, for example on a reload, is still covered: its `obs` path is in the event, and the restyle fails.

A restyle that raises `ValueError`, because the table or column is gone or because the column can no longer color a layer, keeps the layer as it is and shows a warning on its row through `set_styled_source_warning(...)`. The warning's message is the error message, which names what is missing, for example "Observation column `leiden` is not available in the selected table."; the row shows it as the tooltip of its warning icon. The Viewer never removes the layer automatically; the user removes it with the row's remove button or "Remove all".

**Feedback** (decided): a successful restyle shows nothing, no status card, because annotation can restyle a layer many times in a row and the colors themselves show the result. It clears the row's warning, if there is one. A failed restyle shows only the row warning, not a status card: the row already says which layer is affected, and the next successful restyle clears it.

Restyling calls `ensure_styled_labels_loaded(...)` with the spec stored on the binding. Phase 6 restyles labels layers only (see "Labels only in phase 6" below); phase 7 adds shapes, and passes the binding's `fill` to `ensure_styled_shapes_loaded(...)`. No freshly built source has to be looked up:

- **Colors follow the current data.** The coloring code reads the data every time it runs: `obs` columns and shapes columns are classified from their current values by `classify_color_values(...)` (see "Shared value classification"), vars are always colored as continuous, and instance coloring is decided by the table's instance-key column name. A column whose kind changed is therefore colored correctly.
- **A source that is gone or no longer colorable raises.** A removed table, column or var raises `ValueError` in the coloring code, and since phase 1 so does a column that can no longer color a layer, for example one that holds only missing values. The restyle fails, and the row gets the warning.
- **The stored spec cannot be out of date.** After phase 2a a spec holds only the fields that name the data (see "Matching a loaded source"), and those do not change when the data changes.

`_on_table_state_changed(...)` still refreshes the linked-table sources of the cards (`set_linked_tables(...)`), so the completer offers the current sources. Today it refreshes every labels and shapes card and discovers each of their linked tables again, whichever table the event names. Phase 6 limits it to the event's table:

- **Which cards**: a card is refreshed when the event's table annotates its element now, as read from the table metadata with `get_annotating_table_names(...)`, or did before, as the card's current linked tables show. This covers a table newly created for the element and a table that no longer annotates it. Reading the linked table names reads no data. Other cards are not touched.
- **Which tables**: only the event's table is discovered again, once per event, with `LinkedTableColorSources.from_table(...)`. A refreshed card keeps the sources it already holds for its other linked tables. The labels and shapes cards each get a read accessor for their current linked tables, for example `linked_tables`.
- **Measured** on a Xenium store with 8 tables and 12 cards in one coordinate system: the refresh after an `obs` change of `table_global_ROI1` took 0.084 s, of which 0.080 s was the one card linked to that table. Discovering all 8 tables takes 0.22 s, and that table alone 0.07 s. The gain is small there, and grows with the number of large tables linked to elements of the active coordinate system: today each unrelated table costs its full discovery on every event.
- **Trade-off**: an event for one table no longer picks up changes made to other tables without an event, for example from the console. Such a change shows up in the search at the next card rebuild, on a SpatialData load or a coordinate-system change, or at the next event for its table. Before, it was picked up only when an event for some table happened to follow. This keeps discovered sources between passes, which "Discovery cost" did not do; there, the event naming the table is what invalidates them.

Shapes-column sources are not table sources, so table events never restyle them; saves and reloads of the shapes element do (see "Shapes geometry writes").

The early return for `object_classification_annotation` / `"updated"` events in `_on_table_state_changed(...)` exists so that rebuilding the linked-table controls does not slow down annotation. It should keep skipping that rebuild, but the scoped restyle above still has to run, so that a loaded layer colored by `user_class` follows the annotations. Because the restyle is scoped to matching paths, it costs nothing unless such a layer is loaded.

**Annotation clicks are restyled together** (decided). Object Classification sends one event per annotation click, with `source="object_classification_annotation"`. The user annotates in Object Classification, whose own labels layer recolors the clicked label at once (`_refresh_after_user_class_annotation(...)`), so that annotating stays responsive. A styled layer in the Viewer only has to follow the annotations, not keep up with each click. A restyle recolors every label of the layer: on a Xenium store with 406k cells that takes about 0.2 s, plus napari's redraw, and restyling on every click would add that pause to each click while a layer colored by `user_class` is loaded. So:

- for events with that source, the Viewer collects the matching layers, by element name and spec, and restyles them once, about 300 ms after the last such event. A single-shot `QTimer` is restarted by each event, so a burst of clicks causes one restyle;
- in practice this delays only layers colored by `user_class`. An annotation event names the table selected in Object Classification, lists `obs/user_class`, plus `uns/user_class_colors` when the click changed the palette, for example for a new class, and has the annotated labels element in `regions`. By the rule above, it matches only styled layers colored by `user_class` of that table: the annotated element's layer, and, when the palette changed, the layers of every element the table annotates. Layers colored by other columns, by vars or by other tables are not touched. Neither is Object Classification's own primary labels layer: it is not a styled layer of the cards, and Object Classification updates it itself. Predictions are not part of these events: after a retrain, Object Classification sends separate `object_classification_inference` events, which list `obs/pred_class` and `obs/pred_confidence`. They come once per prediction run, not per click, so a loaded layer colored by `pred_class` or `pred_confidence` is restyled at once;
- events from every other source restyle at once. They come one per user action, such as a Spatial Query run, a prediction or a reload, and colors that update at once are the better feedback;
- when the timer fires, each collected layer is looked up again among the live bindings, so a layer removed in the meantime is skipped, and nothing is restyled when the SpatialData object changed. A restyle reads the current data, so one restyle covers every click it replaced;
- the delay is a class attribute, so tests can set it to 0 or wait for the restyle with `qtbot.waitUntil(...)`.

**A restyle keeps the layer's name** (decided, phase 6). `ensure_styled_labels_loaded(...)` and `ensure_styled_shapes_loaded(...)` end with `layer.name = layer_name`, which also runs when they restyle an existing layer. With restyles that happen on their own, a name the user gave the layer in napari would be reset at the next table change, for example at every annotation click while the layer is colored by `user_class`. Both set the name only when they create the layer; `_build_labels_layer(...)` and `_build_shapes_layer(...)` already receive it. The shapes function changes in phase 6 too, because the two follow the same pattern in the adapter; its only restyle until phase 7 is **Add / Update**, which then keeps the name as well. The row label does not depend on the layer name (see "Primary layer row" and "Value-first row labels"), so a renamed layer keeps its row label.

**Labels only in phase 6** (decided). The rule above applies to styled shapes layers too, but phase 6 restyles only labels layers. The shapes card gets the loaded list, and with it the row warnings, only in phase 7. Until the shapes card switch of 7b it still had **Add / Update in viewer**, so a user could restyle a shapes layer after a table change by hand. Between 7b and 7c a styled shapes layer is not restyled after a table change. Phase 7c adds the shapes restyle, with the binding's `fill`, and its row warnings.

**Shapes in phase 7** (decided). Styled shapes layers are restyled by the same rule, through the same code as labels:

- `_paths_read_by(...)` also accepts a `ShapeColumnColorSourceSpec`, and returns no path for it: a shapes column is not table data. This is how table events leave shapes-column sources alone. Its body needs no change: it returns paths only for `"obs_column"` sources. Only its type becomes `StyleSpec`;
- `_table_event_changes_styled_layer(...)` returns `False` when `_paths_read_by(spec)` is empty, before it compares table names. A `ShapeColumnColorSourceSpec` has no `table_name`: reading it would raise `AttributeError` in the `table_state_changed` slot whenever a shapes-column layer is loaded, and skip the linked-table refresh that follows the restyle. It reads `table_name` after an `isinstance(style_spec, TableColorSourceSpec)` check as well, so type checkers see the narrowing. Its `labels_name` parameter becomes `element_name`;
- a table that annotates shapes names shapes elements in `event.regions`, so the region check is the same;
- one scan covers both card types: `_restyle_styled_labels_layers_for_table_event(...)` becomes `_restyle_styled_layers_for_table_event(...)`, and reads the live styled layers of each labels and shapes card with `_get_live_card_bindings(...)`, as the shared handlers of 7b do. A card with a membership error is skipped;
- a restyle after a table change passes the live binding's `fill` to `ensure_styled_shapes_loaded(...)`, read when the restyle runs, not when the event arrives. The adapter's default is `False`, so a table change then never changes Fill and never replaces the binding;
- annotation events are collected in the same way for shapes layers. The pending layers stay keyed by element name and spec, `dict[tuple[str, StyleSpec], None]`: element names are unique across element types in SpatialData, so the key still identifies one layer. The immediate restyle and the timer both call one dispatcher, `_restyle_styled_layer(element_name, style_spec)`. It finds the card with `_find_card(...)` and calls `_restyle_styled_labels_layer(...)` for a labels card, or `_restyle_styled_shapes_layer(shapes_name, style_spec)` for a shapes card. The `fill` of `_restyle_styled_shapes_layer(..., fill: bool | None = None)` is the `fill` of the binding it resolves when `fill` is `None`; the Fill handler still passes the requested `fill`. So a Fill change made during the delay is kept when the pending restyle runs;
- the pending restyles are dropped by the full refresh of the cards, not by `_rebuild_labels_cards(...)` (decided). A save or reload of a shapes element rebuilds only the shapes cards (`_refresh_shapes_section(...)`). If `_rebuild_shapes_cards(...)` dropped the pending restyles as `_rebuild_labels_cards(...)` does in phase 6, a save within the delay of an annotation click would drop that click's labels restyle. So the cancel moves from `_rebuild_labels_cards(...)` to the first statement of `_refresh_coordinate_system_content(...)`, the full refresh after a SpatialData load or a coordinate-system change. It then covers both of its branches: the one that clears the cards and the one that rebuilds both card types. `_rebuild_shapes_cards(...)` drops nothing. For labels nothing changes: the full refresh is the only caller of `_rebuild_labels_cards(...)`. A restyle still pending after a shapes save looks up its live layer again first, so it is safe. `_clear_cards(...)` keeps its cancel, because `refresh_from_sdata(None)` calls it without the full refresh; `closeEvent(...)` keeps its cancel too;
- why the full refresh drops them: a new SpatialData object or coordinate system usually removes these layers. The full refresh also runs when `set_sdata(...)` is given the same object again, which removes no layer. A pending restyle of a layer that stays is then dropped, as since phase 6, and the next matching event restyles it. The timer looks each layer up again anyway, so the cancel saves needless work; a pending restyle does not depend on it to be safe.

As implemented in phase 6:

- **Where the rule lives**: `_paths_read_by(spec)` and `_table_event_changes_styled_layer(event, labels_name=..., style_spec=...)` are private functions of the Viewer widget module. `_restyle_styled_labels_layers_for_table_event(...)` collects the matching layers from the live bindings of each labels card, and `_restyle_styled_labels_layer(...)` restyles one. `_on_table_state_changed(...)` runs the restyle before the early return for annotation updates.
- **Errors**: only `ValueError` becomes a row warning, as in the phase 5 handlers; the coloring code raises it for every known failure. The warning is the error's message. A card whose live layers have a membership error, for example two layers for one source, is skipped: it shows that error already.
- **Annotation restyles**: `ViewerWidget._ANNOTATION_RESTYLE_DELAY_MS = 300`, read each time the single-shot timer starts, so tests can set it to 0. The pending layers are kept by element name and spec, in insertion order. `_restyle_styled_labels_layer(...)` looks each one up again among the live bindings, so a layer removed before the timer fires is skipped rather than loaded again. `_rebuild_labels_cards(...)`, `_clear_cards(...)` and `closeEvent(...)` stop the timer and drop the pending layers. Phase 7c moves the cancel in `_rebuild_labels_cards(...)` to `_refresh_coordinate_system_content(...)`.
- **Names**: the final `layer.name = layer_name` is gone from both adapter functions. A new layer is named by its builder; when a layer with that name exists, the number napari appends on insertion is kept. The flowchart in `docs/development/styled_layers.md` no longer ends with "Set the layer name".
- **Linked tables**: the labels and shapes cards have a `linked_tables` property, which returns a copy. `_refresh_labels_card_linked_tables(...)` and `_refresh_shapes_card_linked_tables(...)`, one method `_refresh_cards_linked_tables(...)` since phase 7b, take the changed table's name, and `_get_linked_tables_after_table_change(...)` discovers that table again, and any linked table the card does not hold yet, and keeps the card's other sources.
- **Tests**: the `_table_event(...)` helper takes `regions`. `test_viewer_widget_discovers_each_linked_table_once_per_pass` now checks that a table change discovers only that table again, and that a card keeps the object of its other table. New tests in `tests/test_viewer_widget.py` cover the restyle of the changed column, the layers left alone (another column, element or table, `obsm` and other `uns` paths of any kind of change, a var source), the palette path, a change of kind, the kept name, the row warning and its clearing, a column that is gone, the annotation restyle after the last click, a pending restyle of a removed layer, shapes layers left alone, and the cards refreshed after a table change. `tests/test_viewer_adapter.py` checks that a restyle keeps a renamed labels or shapes layer's name.

As implemented in phase 7c:

- **Where the rule lives**: as decided in "Shapes in phase 7". `_restyle_styled_layer(...)` calls `_restyle_styled_labels_layer(...)` only for a `TableColorSourceSpec`, which every styled labels layer has, since `LabelsLayerBinding` checks it; the check narrows the type. `_restyle_styled_shapes_layer(...)` returns when no live shapes binding is found for the source, as for a layer removed during the delay.
- **The palette rule, explained**: the docstring of `_table_event_changes_styled_layer(...)` gives an example. A table annotates a labels and a shapes element, both styled by `user_class`. An annotation click with an existing class restyles only the annotated element's layer; a click that adds a class also changes the palette, so the other element's layer is restyled too, although its colors stay the same. The rule reads no data, so it accepts that extra restyle. "Refresh after table changes" in `docs/development/styled_layers.md` states the same in one sentence.
- **Test data**: `_make_table_backed_shapes_sdata(...)` in `tests/test_viewer_widget.py` returns a `_SpatialDataWithTables`, a `SimpleNamespace` that reads a table with `sdata[table_name]`, like `ShapesSpatialDataWithTables` in `tests/test_viewer_adapter.py`. Its table annotates two polygons, with a categorical `cell_type` and a stored palette; the polygons have a `score` column of their own. A module helper, not a `conftest` fixture: the test modules keep their own data helpers.
- **Tests that differ from "Tests"**: the converted test, `test_viewer_widget_restyles_a_styled_shapes_layer_when_its_obs_column_changes_and_keeps_its_fill`, colors the layer from the table instead of recording keyword arguments. It turns Fill on with the row's checkbox, changes the column, and checks the new colors, the Fill alpha, and that the binding and the row are the same objects; an event for another element first leaves the layer alone. `_record_styled_shapes_restyles(...)` records the `fill` of each restyle for the delay tests. The failed restyle uses real data, a column of only missing values, instead of a stub. The delayed restyle of a shapes layer after annotation clicks has no test of its own: the save, Fill and removal tests each run one. After 7c, `test_viewer_widget_restyles_a_styled_labels_layer_when_the_palette_changes_with_rows_of_another_element` pins the palette rule: an event whose regions name only another element restyles nothing with the column alone, and restyles the layer when it also lists the palette.
- **Checked against broken code**: each new check fails when its rule is removed. Without the cancel in the full refresh, both full-refresh tests fail. With the binding's `fill` ignored, the Fill tests fail. Without the early return for a spec that reads no path, the shapes-column test fails. With the timer restyling labels only, the save and Fill delay tests time out. With the palette path also requiring the element in `regions`, the palette test fails.

### Matching a loaded source

The card (to filter the completer and find rows) and the adapter (to find an existing layer) must agree on when two specs mean the same styled layer. Neither comparison that exists today fits:

- `TableColorSourceSpec.identity` leaves out `var_layer`, but `vars (X): CD3` and `vars (counts): CD3` are separate layers that can both be loaded.
- Full dataclass equality includes `value_kind`. If a table update changes how a column is classified, for example from continuous to categorical, the new spec no longer equals the loaded one, and loading it creates a second layer for the same column.

**`value_kind` is removed from both spec classes** in `src/spatiato/core/_color_source.py`. After phase 1 no coloring path reads it to decide how to color. It is still read in two places, and neither needs it:

- the `"instance"` checks in `apply_table_color_source_to_labels_layer(...)`, `apply_table_color_source_to_shapes_layer(...)` and `_get_table_color_values_by_instance(...)`. Each check also matches when the column is the table's instance-key column; the `value_kind` part only raises for a spec that claims `"instance"` for another column, which discovery never produces. The checks keep only the column-name test, and their inner guard, which can then never be reached, is deleted (see "Adapter changes", item 3);
- the adapter's whole-spec comparison, which this section is about.

A spec then holds only the fields that name the data, and plain equality of the frozen dataclasses identifies the layer:

- `TableColorSourceSpec`: `table_name`, `source_kind`, `value_key`, `var_layer`;
- `ShapeColumnColorSourceSpec`: `source_kind`, `value_key`.

No separate key is needed: the card and the adapter compare specs with `==`, and a spec can be a dictionary key. `identity` stays as it is: it leaves out `var_layer` on purpose, so that a selected var stays selected when the user switches matrix. Specs of the two classes are never equal to each other.

**Why these fields.** A layer's identity is made only of the fields that name the data the user picked: the table, `obs` column or var, the key, and the matrix. They do not change when the data changes. `value_kind` describes the data instead: discovery classified it from the column's values at one moment, and it can be out of date by the time the layer is looked up again. That is why it is removed from the spec rather than only left out of a comparison. A field added to a spec later must also name the data, not describe it; how the data was colored belongs in the style result.

The style result (`LabelsStyleResult`, `ShapesStyleResult`) does not identify the layer either, for three reasons:

- **The lookup happens before coloring.** `ensure_styled_*_loaded(...)` first looks for an existing layer for the requested spec, and only then colors it. In the new card, leaving loaded sources out of the completer and matching rows to layers happen without any coloring at all.
- **The binding stores the spec, not the style result.** The style result goes to the status card and is then dropped.
- **It describes how the layer was colored last, and changes between restyles of the same layer.** `palette_source` changes from `"default_missing"` to `"stored"` once a palette for the column is added to the table's `uns`, and `value_kind` changes with the column. Keyed on the style result, such a restyle would look like a different layer.

What else follows from the removal:

- **Discovery** still classifies each column, to decide whether to offer it, but no longer stores the result on the spec.
- **The style results keep their `value_kind`.** They record what coloring did, and the status cards read it. `TableColorValueKind`, `ShapeColorValueKind` and their validation functions stay for them.
- **A binding is never replaced because of a changed kind.** The binding replacement in "Adapter changes" is only needed when a shapes binding's `fill` changes.
- **The planned colorbar** in `Roadmap/colormap/colormap.md` decides from the loaded layer's style result whether a source is continuous, not from the spec.

### Shapes Fill

**Fill** moves from the request to the loaded row:

- the checkbox on a styled row toggles fill on that layer only;
- the first implementation calls `ensure_styled_shapes_loaded(..., fill=...)`, which already restyles an existing layer in place;
- new rows start unfilled, as today.

**Only layers rendered as `Shapes` have Fill.** Point-radius shapes are rendered as a `Points` layer, and the `Points` color functions in `src/spatiato/viewer/shapes_styling.py` (`_apply_rendered_row_colors_to_points_layer(...)`, `_apply_table_rendered_row_colors_to_points_layer(...)`) take no `fill` and always fill. A row shows the checkbox only when its binding has `shapes_rendering_mode == "shapes"`.

**The Fill state lives on the binding** (`ShapesLayerBinding.fill`, see "Adapter changes"). The row renders its checkbox from `binding.fill`. Reading it back from the layer is not reliable: fill only changes the face alpha (`_styled_shapes_face_alpha(...)`), and hidden rows (shapes with no table row, and not-detected values) also get face alpha 0, so a layer whose rows are all hidden looks unfilled either way. Keeping the state on the binding also follows the goal of reconciling the card from live state rather than card-local bookkeeping. Toggling Fill replaces the binding, which emits `shapes_layers_changed` and rebuilds that row from the new binding.

**The checkbox's accessible name and the row label.** A kept row can change its label: when table names are switched on or off, the loaded list calls `_LayerRow.set_display_label(...)` (see "As implemented in phase 5" under "Labels card"). That setter updates only the row's own widgets: the label and the eye and remove buttons. A Fill checkbox added with `add_control(...)` keeps whatever accessible name and tooltip it was given. If they include the row's label, for example "Fill colored layer leiden · obs · table", they go stale when table names are switched. Three ways were considered:

- name the checkbox without the row's label, for example "Fill". Nothing goes stale, but every row's checkbox then has the same name for assistive technology;
- have the code that adds the checkbox also update it after `set_display_label(...)`. For the loaded list this is the reconcile, which relabels the row;
- in a shapes row subclass, override a hook that `set_display_label(...)` calls, and that `_LayerRow.__init__(...)` does not call. Overriding `_apply_accessibility_label()` does not work: `__init__` calls it before the subclass has built its checkbox (see "Construction" under "Shared layer row").

The second is decided (phase 7). The loaded list adds the checkbox and already relabels kept rows, so it renames the checkbox in the same step as `set_display_label(...)`. Each checkbox keeps a name of its own, and no row subclass is needed.

**The checkbox in the loaded list** (decided, phase 7). `_StyledLayerList` builds its rows itself, so it also adds the checkbox:

- when it builds a row for a `ShapesLayerBinding` with `shapes_rendering_mode == "shapes"`, it adds `QCheckBox("Fill")` with `add_control(...)`, styled with `CHECKBOX_STYLESHEET`, named `styled_layer_fill_checkbox`, and checked from `binding.fill` under `QSignalBlocker`. Its accessible name and tooltip are `Fill shapes of <accessibility label>`, for example `Fill shapes of colored layer leiden · obs · table`. The reconcile sets both again where it calls `set_display_label(...)`. A labels row, or a row rendered as `Points`, gets no checkbox. The list keeps the checkboxes by spec and returns one with `fill_checkbox_for(style_spec)`, or `None` for a row without one;
- toggling it emits a new list signal, `fill_requested(spec, fill)`, with the same stale-row check as the remove and visibility intents: the checkbox's `toggled(bool)` is connected with `functools.partial(...)` and the row's binding, and the intent is dropped when the list holds another binding for that spec. The shapes card declares `styled_source_fill_requested = Signal(str, object, bool)` (shapes name, spec, fill) and connects the list's `fill_requested` to it in its own `__init__`. The labels card has neither;
- the Viewer handler is `_change_styled_shapes_fill(shapes_name, style_spec, fill)`, connected in `_connect_card(card)` for a shapes card only. Like `_change_styled_visibility(...)`, it finds the card with `_find_card(...)` and returns unless it is a shapes card. It resolves the live binding with `_resolve_live_styled_binding(...)`; it shows "Colored Layer Error" when that raises `ValueError`, and refreshes the card's membership when no layer is live. It returns when the binding is not a `ShapesLayerBinding` rendered as `Shapes`, or already has the requested `fill`. Otherwise it calls `_restyle_styled_shapes_layer(shapes_name, style_spec, fill=fill)`, which calls `ensure_styled_shapes_loaded(..., fill=fill)` and sets or clears the row's warning. It does not use `_ensure_card_styled_loaded(...)`, which builds a status card, and it does not activate the layer. Phase 7c's restyle after a table change calls the same `_restyle_styled_shapes_layer(...)` with the binding's `fill`, so the restyle steps exist once;
- a Fill change that succeeds replaces the binding, so the row is rebuilt with the new state. Every other outcome keeps the row's binding object, with the checkbox already flipped by the click: a failed restyle, a requested state the binding already has, a membership error, no active SpatialData object. The list therefore sets the checkbox from `binding.fill`, under `QSignalBlocker`, whenever it keeps a row: for a kept row in the reconcile, in `refresh_row_presentation(...)`, and right after it emits `fill_requested` when the row still holds the binding the intent was built for. The Viewer handler needs no refresh call for the checkbox;
- a failed Fill change, for example because the colored column is gone, is a failed restyle of a loaded layer: the layer stays as it is and its row shows the warning (see "Missing source" under "Decisions"). It shows no status card, as a failed restyle after a table change shows none;
- a successful Fill change shows no status card, as a visibility change shows none, and clears the row's warning, since the layer was just colored from the current data. When `binding.fill` already has the requested state, the handler restyles nothing and replaces no binding, and the checkbox is set back from `binding.fill` (see above), as the visibility handlers redraw the eye when the layer already has the requested visibility;
- the row is rebuilt after a successful Fill change, because its binding is replaced. This happens during the click: the restyle replaces the binding, the adapter emits `shapes_layers_changed`, and the card reconciles before the click returns. When the old row's checkbox had keyboard focus, the list gives focus to the new row's checkbox, so toggling Fill from the keyboard keeps focus, as relabelling a row does (see "Row labels" under "Labels card"). Before it disposes a replaced row, the reconcile notes whether that row's checkbox is its window's `focusWidget()`, which also holds while the window is inactive. After laying out the rows, it focuses the new row's checkbox, if the new row has one. A row rebuilt without a checkbox (phase 8, a layer now rendered as `Points`) leaves focus to Qt. The new row is shown by the layout only after the reconcile; a list test checks that the focus holds, and if it does not, the list shows the row before focusing it.

### Shapes geometry writes

A styled shapes layer is built from the shapes element as it was at load time. `_build_shapes_layer(...)` copies the geometry into the napari layer and records which source row each rendered row comes from (`source_row_id_by_rendered_row`). When the Annotation widget saves the element (`shapes_element_written`) or reloads it from disk (`shapes_element_reloaded`), that copy is out of date:

- deleted shapes leave row ids that no longer exist, and a restyle raises in `_validate_source_row_id_by_rendered_row(...)`;
- added shapes are missing from the styled layer;
- edited shapes keep their old geometry.

A restyle cannot fix this, so the layer is rebuilt. The rendering mode can change too, for example when only point-radius shapes are left, which turns a `Shapes` layer into a `Points` layer. Shapes Annotation never does that (see "Paths only a test reaches" below), but another writer of the element could. The rebuilt layer is therefore a new layer object, not the old one with new data.

**Adapter.** Add

```python
def rebuild_styled_shapes_layer(
    self, sdata, shapes_name, coordinate_system, *, style_spec
) -> ShapesLoadResult: ...
```

following `replace_primary_shapes_layer(...)`. It takes no `fill`: it reads `fill` from the old layer's binding, so a caller cannot drop Fill by leaving out an argument. It finds the old layer with `get_loaded_styled_shapes_layers(..., style_spec=style_spec)`, and raises `ValueError` when no layer or more than one is loaded for the spec, as `remove_styled_shapes_layer(...)` does for more than one. Then, in this order:

1. build a replacement with `_build_shapes_layer(..., name=<the old layer's current name>, sync_current_colors=False)`, and color it with the shapes-column or table coloring function, with the rendered-row mapping the build returned. `fill` is the old binding's, normalized to `False` when the replacement is rendered as `Points`. The old layer's `visible` and `opacity` are set on the replacement before it is inserted;
2. insert it into the viewer at the old layer's index, with `viewer.layers.insert(index, layer)`, through a new module helper next to `_add_layer_to_viewer(...)`, for example `_insert_layer_into_viewer(viewer, index, layer)`. The old layer moves up one place;
3. register it as a styled binding with `style_spec` and `fill`;
4. remove the old layer, through `_remove_layer_from_viewer_and_registry(...)`;
5. set the name again: napari added a suffix to it while both layers were present;
6. make the layer active that was active before the swap: the replacement when the old layer was active, otherwise the recorded layer, with `activate_layer(...)`.

Steps 2 to 5 run inside `_deferred_membership_signals()` (see "Adapter changes", item 7). It returns a `ShapesLoadResult` with `created=True`, as `replace_primary_shapes_layer(...)` does.

Why these steps:

- **The name is the old layer's current name**, not the generated one: the user may have renamed the layer in napari, and a restyle keeps such a name too (see "A restyle keeps the layer's name"). `replace_primary_shapes_layer(...)` sets the element name instead, which is the primary layer's generated name.
- **Insert, not move** (decided, phase 8). Appending with `_add_layer_to_viewer(...)` and then calling `LayerList.move(...)` would emit napari's `reordered`, and the adapter answers that with `primary_labels_layers_changed` and `image_layers_changed` at once (`_on_viewer_layers_reordered(...)`): only the two membership signals are held back. Inserting at the index emits only `inserted`, which emits nothing for a layer without a binding. Napari's `add_layer(...)` only appends, so nothing else is lost.
- **The active layer is put back** (decided, phase 8). Napari makes every inserted layer active (`SelectableEventedList.insert(...)`). Without step 6, every save or reload would make a styled layer active, and the user's next click in the canvas would go to it instead of the annotation layer. Shapes Annotation ignores the replacement while it has no binding, and never adopts a styled layer (`_active_primary_shapes_candidate(...)`), so this costs no edit session; it only moves the user's focus. Shapes Annotation also ignores its own layer becoming active again, and that layer is usually the active one during a save and after a reload. Napari's insertion selects only the inserted layer, so a selection of several layers is not restored, only the active layer. When no layer was active, `activate_layer(None)` does nothing and the replacement stays active.

Failures:

- a failed build or coloring raises before step 2: nothing was added to the viewer, and nothing is emitted;
- a failed insertion or registration removes the replacement with `_remove_layer_after_failed_registration(...)` and raises again. An unregistered `Shapes` layer must not stay: Shapes Annotation would adopt it as a native layer on the next event-loop turn (`_on_viewer_layer_inserted(...)`);
- a failed removal of the old layer removes the replacement again and raises, as in `replace_primary_shapes_layer(...)`.

In each case the old layer and its binding stay as they are, and the caller decides what happens to the old layer (see "A layer whose rebuild fails is removed").

The swap emits `shapes_layers_changed` once, after the old layer is removed, so the card swaps the row and never sees both layers. The row's Fill state comes from the new binding. Its warning is cleared by the Viewer after the rebuild (see below).

**A layer whose rebuild fails is removed** (decided, phase 8). After a failed rebuild, the old layer still shows the geometry before the write, and its binding still maps rendered rows to the source rows of that geometry. A later restyle of that layer, after a table change or a Fill change, would apply that mapping to the new element, and color the old geometry by position with the values of other rows. When the write only deleted shapes, the mapping points past the end of the new element, and the restyle raises in `_validate_source_row_id_by_rendered_row(...)`. But when the write also added at least as many shapes as it deleted, and the table no longer has rows for the deleted shapes, for example after the user fixed the table and reloaded it, the restyle succeeds with the wrong colors and clears the row's warning. The same holds for a shapes-column layer whose build failed while its coloring works.

So the Viewer removes a layer whose rebuild fails, with `remove_styled_shapes_layer(...)`. After a save or reload, every styled shapes layer of the element is then either rebuilt from the current element or gone, so no layer is left whose mapping points at an older element, and nothing needs to detect one. The user loses the layer's place, name, opacity and Fill, but only on a failure, and that layer showed deleted shapes in colors from before the write. Once the data matches the shapes again, the source can be picked again in the card.

Two other ways were considered:

- keep the old layer and refuse to restyle it: the binding records the element object its layer was built from, and a restyle raises once `sdata.shapes` holds another object. It keeps the layer, but it adds that state to every styled shapes binding and a check to every restyle, and the layer can only recover through a Reload in Shapes Annotation;
- when only the coloring fails, still swap in a layer built from the new geometry, uncolored, with the row warning. A table refresh would then color it once the table matches. It recovers without a click, but the rebuild would replace the layer and still report a failure, and an uncolored styled layer needs a look of its own.

**Viewer.** `_on_shapes_element_written(...)` and `_on_shapes_element_reloaded(...)` call `_refresh_shapes_section_for_shared_event(...)`, which already rebuilds the shapes cards with `_refresh_shapes_section()` for an event in the active SpatialData object and coordinate system. After that call, it rebuilds every live styled shapes layer of `event.shapes_name`, in a new method, for example `_rebuild_styled_shapes_layers(shapes_name)`:

- the event does not say what changed, so every write or reload rebuilds, whether or not the geometry changed;
- the live layers come from the element's card, with `_get_live_card_bindings(...)`, read once before the first rebuild. A card with a membership error is skipped: it shows that error already. The adapter looks each layer up again by spec, so the rows rebuilt in between do not matter;
- the spec is the one stored on the binding, as for table refresh, and the adapter reads `fill` from the binding;
- each rebuild emits `shapes_layers_changed` once, and each emission reconciles every shapes card, as a Fill change does;
- the primary shapes layer is left alone. The Annotation widget already keeps it in sync: `sync_primary_shapes_layer_binding(...)` after a save, and `replace_primary_shapes_layer(...)` after a reload.

Feedback:

- a rebuild that succeeds clears the row's warning and shows no status card, as a restyle after a table change does (see "Refresh after table changes");
- a rebuild that raises `ValueError`, for example because the colored column was removed or can no longer color a layer, removes the old layer, and with it its row (see "A layer whose rebuild fails is removed"). One status card per element, "Colored Layer Removed" (or "Colored Layers Removed"), names each removed layer with the error of its rebuild. The element's other styled layers are still rebuilt.

The cards are rebuilt before the layers. For the written element's layers, the warnings carried over to the rebuilt cards (see "Row warnings survive a shapes save or reload") are then cleared by a rebuild that succeeds, or dropped with the rows of the removed layers.

**Table-backed layers after deleting annotated shapes** (decided, phase 8). Shapes Annotation writes the shapes element, not the tables that annotate it; its save card says "Linked tables are not updated by Annotation and may go out of sync if rows are added or removed." Added shapes have no table row, so they are hidden, as other shapes without a table row are. A deleted shape that had a table row leaves that row in the table, and table-backed coloring raises `ValueError` for table instances that are missing from the shapes (`Table ... contains instance(s) for shapes element ... that are not present ...`, in `shapes_styling.py`). The rebuild of each table-backed styled layer of the element then fails, and the layer is removed, with that message on the status card (see "A layer whose rebuild fails is removed"). The element's shapes-column layers are still rebuilt. The strict check stays: it is what stops a table from coloring shapes it does not match. Once the table no longer has rows for the deleted shapes, the source can be picked again in the card.

**Paths only a test reaches:**

- **A removed column.** A save in Shapes Annotation keeps every column of the element (`src/spatiato/core/shapes_annotation.py`). A reload can lose one, when the store changed on disk. The test for a removed column therefore replaces `sdata.shapes["cells"]` with a copy without the column and emits the event itself.
- **From `Shapes` to `Points`.** Save and reload both accept only polygons, so neither turns a `Shapes` layer into a `Points` layer. The adapter still handles it, since the rebuild does not know who wrote the element, and an adapter test covers it.

As implemented in phase 8:

- **Adapter**: `rebuild_styled_shapes_layer(...)` follows `ensure_styled_shapes_loaded(...)`. The insert helper is `_insert_layer_into_viewer(viewer, index, layer)`; the adapter methods `_get_layer_index_in_viewer(...)`, `_get_active_layer()` and `_reactivate_layer(...)` find the old layer's index and record and restore the active layer. Its docstring, and "Why a swap, not a removal and a new load" in `docs/development/styled_layers.md`, say why it swaps instead of removing the layer and loading the source again.
- **The active layer is also put back after a failure**: step 6 runs in a `finally`, so a failed insertion, registration or removal of the old layer leaves the same layer active as before.
- **Viewer**: `_rebuild_styled_shapes_layers(shapes_name)`.
- **Tests**: the dummy layer list of `tests/test_viewer_adapter.py` also makes the inserted layer active, as napari's does, so the adapter tests check step 6; one adapter test runs the swap in a real napari `ViewerModel` and checks the layer order and the active layer. Run without the active-layer restore, three tests fail; with an append and a move instead of the insert, two; without the Viewer rebuild, nine; with `fill` dropped, three.
- **A layer whose rebuild fails is removed**: decided after the rest of phase 8, which kept the old layer with a row warning (see "A layer whose rebuild fails is removed"). `_rebuild_styled_shapes_layers(...)` removes the layer with `remove_styled_shapes_layer(...)` and shows one status card, `build_styled_shapes_removed_card_spec(...)` in `src/spatiato/widgets/viewer/status_card.py`. The adapter's `rebuild_styled_shapes_layer(...)` is unchanged: it still keeps the old layer on failure. Run without the removal, the four Viewer tests that cover it fail.

## Load Cost

Each accepted selection runs one synchronous load. That is the same work a single **Add / Update** click does today; it is just triggered sooner.

- Labels: the layer itself is lazy. Styling reads one `obs` column or one matrix column (`read_matrix_column(...)`) and builds a compact colormap. This is cheap for in-memory tables. A lazily backed feature matrix may hit disk.
- Shapes: each new styled layer builds a full napari layer through `_build_shapes_layer(...)`. Point-radius shapes become a `Points` layer and load fast. Large polygon sets can take seconds per selection.
- Discovery: the cards classify the columns of their linked tables and shapes elements when they are built and after table changes, not on each selection. Phase 3 makes this cheaper without changing which columns are offered (see "Discovery cost").
- Shapes geometry writes: each save or reload of a shapes element rebuilds all of its styled layers (see "Shapes geometry writes"). With several polygon layers loaded, a save can take several seconds. The alternative is a styled layer that no longer matches the geometry, so this cost is accepted.
- Fill: a Fill toggle restyles the layer from the current data. It reads the source column again and recolors every shape, which for a var source can mean reading a lazily stored matrix column. On a row with a warning it therefore also retries the source, and clears the warning when the retry succeeds.
- Table refresh, shapes: from phase 7c, a table event that matches a styled shapes layer recolors every shape of it. It runs at once, in the `table_state_changed` slot, for every source except Object Classification's annotation clicks. Like a Fill toggle, it reads the source again. With large polygon layers loaded, a table reload or a Spatial Query run can pause once for each matching layer.

If shapes loading feels too slow with immediate loading, a busy indicator on the card is the first mitigation. Background loading is out of scope here.

## Decisions

- **Refresh after table changes**: the Viewer restyles affected loaded layers automatically, scoped to the table changes that touch them, as described in "Refresh after table changes". Rows get no refresh button. Object Classification's annotation clicks are restyled together, once about 300 ms after the last click; other table changes restyle at once. A successful restyle shows nothing; a failed one shows only the row warning, with the error message. Phase 6 restyles labels layers; phase 7 adds shapes.
- **Missing source**: when the table or column of a loaded layer disappears, the layer stays in the viewer as it is and its row shows a warning. The Viewer never removes it automatically.
- **Failed first load**: a styled layer is colored before it is added to the viewer and registered. When coloring or registering a newly created layer fails, no layer is left, no row appears, and the Viewer shows the error card. A failed restyle of a loaded layer keeps the layer, as under "Missing source". This is part of phase 2b. See "Adapter changes", item 5.
- **Row labels with several linked tables**: when an element has more than one linked table, table-backed rows end with the table name after a middle dot, as in `leiden · obs · table_multi`; the picked value comes first so it stays visible when the label is elided. Rows stay in one flat list in napari layer order; they are not grouped under table headings.
- **Shared row**: the generic part of `_ImageLayerRow` moves to `_LayerRow` in a new neutral module, `src/spatiato/widgets/layer_row.py`. `_ImageLayerRow` stays in `image_layer_row.py` as a subclass that adds the color button and colormap sync, together with the image channel and colormap helpers. It is not generalized in place, because labels and shapes rows would then sit in an image-named class with a color option that has to be off for them. It is not moved and renamed as a whole either, because the neutral module would then hold image colormap and channel code. See "Shared layer row".
- **Primary row placement**: the primary layer has its own row at the top of the card, above "Linked table" and the other color-source controls. It is not part of the loaded list, because:
  - the list follows napari layer order, so the primary layer could not be pinned first without an exception;
  - "Remove all" and the "N colored layers" count cover only styled layers;
  - while the primary layer is absent, its row shows a **Load in viewer** button, and the list shows only live layers;
  - the image card keeps its Stack row in a container separate from the overlay list in the same way;
  - other widgets restyle (Object Classification, Spatial Query) or edit (Annotation) the primary layer, so it is a different kind of layer from the colored ones;
  - the list's scroll area could scroll it out of view.
- **Primary row label**: the primary row shows the element name, not the layer name, because a row's label is set when the row is built and would go stale when the layer is renamed in napari. See "Primary layer row".
- **Primary shapes binding sync**: `sync_primary_shapes_layer_binding(...)` emits `shapes_layers_changed`, so cards re-read the replaced binding object. It still does not emit `primary_shapes_layer_registered`. See "Adapter changes".
- **Specs name the data**: `value_kind` is removed from `TableColorSourceSpec` and `ShapeColumnColorSourceSpec`, so a spec holds only the fields that name the data the user picked, and plain spec equality identifies a loaded layer, for the adapter and the cards alike. No coloring path reads `value_kind` after phase 1, and it can go out of date when the data changes. The style result does not identify a layer either: it describes how the layer was last colored, and it keeps its `value_kind`. `identity` keeps its role of preserving a selection across matrix switches. This is phase 2a. See "Matching a loaded source".
- **Restyle spec**: a restyle after a table change, or a rebuild after a shapes write, uses the spec stored on the binding. Coloring reads the current data, and a source that is gone or can no longer color a layer raises and gets the row warning, so no freshly built source is looked up. See "Refresh after table changes".
- **Fill for point-radius shapes**: only rows of layers rendered as `Shapes` show a Fill checkbox. Layers rendered as `Points` are always filled. See "Shapes Fill".
- **Fill state**: stored as `fill` on `ShapesLayerBinding`, not in the card and not read back from the layer. It is added in phase 2b with the other adapter features. See "Adapter changes" and "Shapes Fill".
- **Fill checkbox**: the loaded list adds it to rows of layers rendered as `Shapes`, names it after the row and renames it when it relabels the row, and sets it from `binding.fill` whenever it keeps a row, so it never shows a state the binding does not have. A successful Fill change shows no status card and clears the row's warning; a failed one shows only the row warning; one for the state the binding already has restyles nothing. Keyboard focus moves to the rebuilt row's checkbox. This is phase 7b. See "Shapes Fill".
- **Removing the primary shapes layer**: the primary row's remove button asks Shapes Annotation first, as a coordinate-system change does, so unsaved edits are not discarded without confirmation. The question goes through a participant protocol of its own in `SpatiatoAppState`, not through `CoordinateSystemChangeParticipant`. The participant is the Annotation widget, which passes the question to Shapes Annotation. Shapes Annotation only asks the user; when the user accepts, the Viewer removes the layer and Shapes Annotation's existing handler for a removed layer cleans up. A cancel shows nothing. This is phase 7d. See "Primary layer row".
- **Shared card base class**: the labels and shapes cards share a base class with the primary row, search field, loaded list, reconcile and membership error, instead of the shapes card copying the labels card. The base class uses neutral names (`set_loaded_bindings(...)`, `set_membership_error(...)`, `element_name`), each card keeps the object names of its widgets, and the shapes card lists "Shapes column" first. This is phase 7b. See "Shapes card".
- **Row warnings across shapes saves**: the shapes cards keep the warnings of live layers when a save or reload of a shapes element rebuilds them. This is phase 7b. See "Shapes card".
- **One role field**: `LabelsLayerBinding` and `ShapesLayerBinding` both name their role `role`, typed `LayerRole` (`"primary"` or `"styled"`), instead of `labels_role` and `shapes_role`, so code that handles both types reads it without checking the type first. The field stays off `BaseLayerBinding`, because image and points bindings have no role. The role is never written to layer metadata, so nothing on disk changes. This is phase 7b.
- **Pending restyles and card rebuilds**: the pending annotation restyles are dropped by the full refresh of the cards, not by a rebuild of one card type, so a shapes save drops no pending restyle, of a labels or a shapes layer. That a save keeps a pending labels restyle holds since phase 7b. Phase 7c moves the cancel to the full refresh and adds shapes layers to the pending restyles. See "Shapes in phase 7".
- **Primary shapes swap**: `replace_primary_shapes_layer(...)` emits `shapes_layers_changed` once, after the old layer is removed, so the shapes card never sees two primary layers and shows no membership error on a reload. Phase 8's rebuild of styled shapes layers does the same. This is phase 7a. See "Adapter changes", item 7.
- **Source warnings**: the card's loaded list keeps the "source no longer available" warnings per spec and reapplies them when it reconciles its rows; `ViewerWidget` sets them through `set_styled_source_warning(...)`. See "Labels card".
- **Status-card builders**: they take the element name and the spec directly, and `LabelsLoadRequest` / `ShapesLoadRequest` are deleted. See "Labels card" and "Shapes card".
- **Shared value classification**: one classifier, `classify_color_values(...)` in `src/spatiato/core/color_value_classification.py`, decides how a column's values are colored, for discovery and for every coloring path: labels and shapes colored from a table, and shapes colored from their own columns. It returns an encoding, not only a kind, so the coloring paths know where categories and palettes come from. Coloring no longer reads `value_kind` from the spec, and a column that is no longer colorable raises and gets the row warning. Labels coloring of `object`-dtype boolean and 0/1 columns changed from continuous to categorical. This was phase 1, which is done. See "Shared value classification".
- **Geometry writes**: styled shapes layers follow saves and reloads of their shapes element. They are rebuilt as new layers in the same place, with the same visibility, opacity, name, spec and Fill, and the layer that was active stays active. The replacement is inserted at the old layer's index rather than moved there, so no reorder signal fires during the swap. A layer whose rebuild fails is removed, with a status card that names it and the error. A table-backed layer whose table still has rows for deleted shapes is such a failure: the strict table check stays. This is phase 8, in the same PR as the rest of this feature. See "Shapes geometry writes".
- **Discovery keeps classifying**: discovery offers only the columns the classifier can classify, because in the new card a picked value loads immediately and an unusable column would only produce an error card. Its cost is reduced instead, without changing any result: a vectorized classifier with the same rules, and one discovery per linked table per pass of the labels and shapes cards rather than per card, without a cache kept between passes. This is phase 3. See "Discovery cost".

## Implementation Phases

Labels go before shapes:

- labels have one source type (`TableColorSourceSpec`), no Fill and no shapes-column sources;
- the primary labels layer has a simpler lifecycle. The Annotation widget also removes and re-adds the primary shapes layer (`normalize_native_shapes_layer_for_annotation(...)`), swaps it (`replace_primary_shapes_layer(...)`) and replaces its binding object (`sync_primary_shapes_layer_binding(...)`, which since phase 2b emits only `shapes_layers_changed`). Those reconcile edge cases are easier to handle once the pattern works for labels;
- styled labels layers load cheaply, so the flow is quick to try by hand; polygon shapes can take seconds per layer;
- the main table-refresh case, Object Classification annotating `user_class`, is a labels case;
- labels have fewer existing Add / Update tests to rewrite (about 10, against 23 for shapes).

Phases 1 to 4 change no card. Phases 2 and 4 still cover the parts shapes need, so the shared design is tested before the labels card depends on it.

1. **Shared value classification** (done): `classify_color_values(...)` in `src/spatiato/core/color_value_classification.py`, used by discovery and by the three coloring paths, including the shapes-column path, which no longer reads `value_kind` from the spec. Tests pinned down the earlier results per column type first. It touched only `core` and the two styling modules and has no UI, and phases 6 to 8 rely on discovery and coloring agreeing.
2. **Adapter, for labels and shapes together**, in two steps. Both element types are handled in the same adapter functions (`_handle_registered_binding(...)`, `_on_viewer_layer_inserted(...)`, `_on_viewer_layer_removed(...)`, `_on_viewer_layers_reordered(...)`, `_remove_layer_from_viewer_and_registry(...)`), so the work is split by kind of change, not by element type, which would edit those functions twice:
   - **2a. Specs without `value_kind`** (done; "Adapter changes", item 3): remove the field from both spec classes in `src/spatiato/core/_color_source.py` and from their docstrings, from the specs that discovery, the var sources and Spatial Query build, and from the tests. Reduce the three `"instance"` checks to the name test. The lookups by spec need no change. Apart from spec equality, behavior stays the same; most of the diff is removing `value_kind=` arguments from the tests (see "Tests"). Run the affected test modules before starting 2b.
   - **2b. Adapter features** (done; "Adapter changes", items 1, 2, 4 and 5): the `labels_layers_changed` / `shapes_layers_changed` signals, including the emission from `sync_primary_shapes_layer_binding(...)`; `remove_styled_labels_layer(...)` / `remove_styled_shapes_layer(...)`, with the `style_spec` filter on `get_loaded_styled_*_layers(...)`; the `fill` field on `ShapesLayerBinding`, and the binding replacement through `LayerBindingRegistry.replace_binding(...)` when `fill` changes; and the build, color, add, register order in `ensure_styled_labels_loaded(...)` / `ensure_styled_shapes_loaded(...)`, so a failed first load leaves no layer. Write the tests for each part first.

   2a comes first because it is mechanical and touches many test files, while 2b adds behavior. Kept apart, the 2b diff holds only new behavior, and its tests are written against specs without `value_kind`.
3. **Discovery cost** (done): the vectorized `classify_color_values(...)`, with the same rules, and one `LinkedTableColorSources` per linked table per pass, shared by the labels and shapes cards of that pass, instead of one per card (see "Discovery cost"). It changes no card and no result: the existing classification and discovery tests pass unchanged. It is independent of the other phases, and comes before the cards so that the refreshes they add stay cheap.
4. **Shared row** (done): add `_LayerRow` in `src/spatiato/widgets/layer_row.py` and make `_ImageLayerRow` a subclass of it. Build and test the extra-control slot here, with a placeholder widget, although only shapes rows use it, so the row API does not change in phase 7.
5. **Labels card** (done): primary row, completer-driven add, loaded list, reconcile method, and the `ViewerWidget` handlers and membership refresh. Build the loaded list as a reusable widget, `_StyledLayerList`, so the shapes card can use it in phase 7, including its warning mapping and `set_styled_source_warning(...)`. Add `get_loaded_labels_layers(...)` to the adapter ("Adapter changes", item 6), and dispose the labels cards before the Viewer widget clears them. Change the labels status-card builders to take the labels name and spec, and delete `LabelsLoadRequest`.
6. **Table refresh** (done): scoped restyle of styled labels layers on `table_state_changed` with the spec stored on the binding, and stale-source warnings on their rows. Annotation clicks are restyled together after the last one; a successful restyle shows nothing. `ensure_styled_labels_loaded(...)` and `ensure_styled_shapes_loaded(...)` set the layer name only when they create the layer, so a restyle keeps a name the user gave it. The refresh of the cards' linked-table sources after a table change is limited to the cards linked to the event's table, and to discovering that table again (see "Refresh after table changes").
7. **Shapes card**, in four steps, each with its own focused tests:
   - **7a. Adapter** (done): `get_loaded_shapes_layers(...)` ("Adapter changes", item 6), and holding back `shapes_layers_changed` during `replace_primary_shapes_layer(...)` ("Adapter changes", item 7). Nothing listens to `shapes_layers_changed` yet, so this changes no behavior on its own.
   - **7b. Card and Viewer** (done), the largest step, in this order, with focused tests after each part:
     - first (done), the shared card base class, with the labels card as its first subclass and the labels tests passing apart from renames (see "Shapes card"). This is a pure refactor, and it is reviewed before the shapes card is built on it;
     - then (done) one name for the role of a binding: `labels_role` on `LabelsLayerBinding` and `shapes_role` on `ShapesLayerBinding` become `role`, and so do the role parameters of the adapter, with one `role` filter in `find_bindings(...)` (see "Decisions"). The base class then reads `binding.role` and needs no hook for it. This is a rename only, also in Shapes Annotation and the tests;
     - then (done) **the shapes card switch**, in one change, because its parts depend on each other: the card's intents need the Viewer handlers, the handlers need the new builders, and the old shapes tests only make sense once both are in. Every state of the branch stays green. Its parts, with focused tests after each:
       - the shapes card as the second subclass: the primary row, completer-driven add and the loaded list from phase 5, with shapes-column sources, also without a linked table (see "Shapes card");
       - the `ViewerWidget` handlers, including loading the primary layer, the membership refresh on `shapes_layers_changed`, and disposing the shapes cards, called from `_rebuild_shapes_cards(...)` and `_clear_cards(...)` before they clear the layout. `_rebuild_shapes_cards(...)` does not cancel the pending annotation restyles (see "Viewer widget"). The switch adds the test that a shapes save within the annotation delay keeps the pending labels restyle, because this already holds today and nothing else would catch a rebuild copied from labels;
       - the shapes status-card builders taking the shapes name and spec, and deleting `ShapesLoadRequest`;
       - rewriting the old shapes tests. 23 tests in `tests/test_viewer_widget.py` use the shapes card's **Add / Update** button, Fill toggle, action hint or `ShapesLoadRequest`, three of them outside the shapes block. Two of them are deleted: they test request checks that the new card cannot trigger, a table source without a table and a missing source. The test of the `ShapesLoadRequest` fields checks the `styled_source_add_requested` intent instead. Tests that tick the Fill toggle only as setup drop that step, a test that expects `fill=True` expects the unfilled default, and the Fill half of the update test moves to the Fill part. The 8 shapes tests in `tests/test_viewer_status_card.py` pass the shapes name and spec instead of a request, and `test_build_styled_shapes_card_spec_rejects_missing_color_source` is deleted, as its labels twin was. The switch also adds the shapes tests listed under "Tests";
       - the docs: "Where to find it" in `docs/development/styled_layers.md`, its section "The labels card", renamed "The labels and shapes cards", and the comment in Shapes Annotation's `_on_primary_shapes_layer_registered(...)` that refers to the Viewer widget's **Add / Update** flow;
     - then (done), after the switch was reviewed, two refactors of the Viewer widget: one membership refresh and one rule for valid live bindings, and one set of intent handlers, each for both card types, with "colored layer" in every status card of a styled layer (see "Shared handlers" and "One word for styled layers"). Apart from the wording, the only change in behavior is that removing a primary labels layer now looks up the live layer first, as for shapes; a test for each card type covers it;
     - then (done) the Fill checkbox in the list, shown only for layers rendered as `Shapes`, with its name kept in step with the row label, its focus kept after a successful toggle, and its state always set from `binding.fill` when the row is kept (see "Shapes Fill"). It adds `_change_styled_shapes_fill(...)` and `_restyle_styled_shapes_layer(...)` to the Viewer widget, the list tests and Viewer tests under "Tests", and the Fill checkbox in "The labels and shapes cards" of `docs/development/styled_layers.md`. It also removes, from the note below, the sentence on the state between the shapes card switch and the Fill checkbox;
     - then (done) keeping the row warnings across a shapes save or reload, in `_refresh_shapes_section(...)`, with the loaded list's read accessor `warnings` and the card's `styled_source_warnings` (see "Shapes card");
     - then (done) the first tests with Shapes Annotation in `tests/test_multi_widget_backed_zarr.py`: a reload shows no membership error, which is the first end-to-end check of 7a, and **Load in viewer** shows the "Switching shapes target" dialog while another element has unsaved edits (see "Tests").
   - **7c. Table refresh** (done; see "Shapes in phase 7"):
     - extend the phase 6 restyle on table changes to styled shapes layers, with warnings on their rows. `_restyle_styled_labels_layers_for_table_event(...)` becomes `_restyle_styled_layers_for_table_event(...)` and scans both card types with `_get_live_card_bindings(...)`;
     - the immediate restyle and the timer both call the new dispatcher `_restyle_styled_layer(element_name, style_spec)`. The `fill` of `_restyle_styled_shapes_layer(...)` becomes optional: `None` means the live binding's `fill`, read when the restyle runs;
     - return early in `_table_event_changes_styled_layer(...)` for a spec that reads no path, and widen its type and that of `_paths_read_by(...)` to `StyleSpec`;
     - move the cancel of pending restyles from `_rebuild_labels_cards(...)` to the first statement of `_refresh_coordinate_system_content(...)`. `_clear_cards(...)` and `closeEvent(...)` keep theirs;
     - update the labels-only wording: the comments on `_ANNOTATION_RESTYLE_DELAY_MS` and `_pending_annotation_restyles` and those in `_rebuild_labels_cards(...)` and `_rebuild_shapes_cards(...)`, and the docstrings of `_on_table_state_changed(...)`, `_restyle_pending_annotation_layers(...)`, `_cancel_pending_annotation_restyles(...)`, `_paths_read_by(...)` and `_table_event_changes_styled_layer(...)`. In `docs/development/styled_layers.md`, update "Refresh after table changes" and "Where to find it";
     - turn the phase 6 test `test_viewer_widget_table_changes_do_not_restyle_styled_shapes_layers_yet` into a test that a matching table change restyles a styled shapes layer and keeps its Fill, and add the other 7c tests (see "Tests");
     - remove, from the note under 7b, the sentence on the state until 7c.
   - **7d. Remove check** (done; see "Primary layer row"):
     - in `SpatiatoAppState`: `PrimaryShapesLayerRemovalRequest`, `PrimaryShapesLayerRemovalParticipant`, `request_primary_shapes_layer_removal(...)`, and `register_primary_shapes_layer_removal_participant(...)` / `unregister_primary_shapes_layer_removal_participant(...)`;
     - in the Annotation widget: `AnnotationWidget.prepare_primary_shapes_layer_removal(...)`, registered and unregistered together with the coordinate-system participant, and the child's `ShapesAnnotation.confirm_primary_shapes_layer_removal(...)`, which asks with the new `"remove_layer"` reason only when the layer it edits has unsaved edits;
     - in the Viewer widget: `_remove_primary_layer(...)` asks first for a shapes card, checks the live primary layer again after a yes, and shows nothing after a no;
     - update the docstrings: the new protocol, in the style of `CoordinateSystemChangeParticipant`; the "Parent → child calls" list in the `AnnotationWidget` docstring; the parent contract in the `ShapesAnnotation` class docstring; `_remove_primary_layer(...)`; and the comment at the start of `_on_viewer_layer_removed(...)` in Shapes Annotation, which should say that the Viewer's primary remove relies on it for the cleanup. In `docs/development/styled_layers.md`, update "The primary layer has its own row", "Rows only emit intent" and "Where to find it";
     - add the 7d tests (see "Tests");
     - remove the note under 7b on the state until 7d.
8. **Shapes geometry writes** (done): `rebuild_styled_shapes_layer(...)` in the adapter, and the rebuild of live styled shapes layers after `shapes_element_written` / `shapes_element_reloaded`. It is a separate slice because it fixes a gap that exists today, independent of the new card, but it ships in the same PR. It comes after phase 7, which provides the per-row Fill it relies on; the coloring-time classification comes from phase 1. Its parts (see "Shapes geometry writes"):
   - in the adapter: `rebuild_styled_shapes_layer(...)`, with `fill` from the old binding and the six steps in their order, and the module helper that inserts a layer at an index;
   - in the Viewer widget: the rebuild after `_refresh_shapes_section()` in `_refresh_shapes_section_for_shared_event(...)`, which clears the row warnings of rebuilt layers and removes a layer whose rebuild fails, with a status card;
   - in the tests: an `insert` that emits `inserted`, as napari's does, on the dummy layer lists of `tests/test_viewer_widget.py`, `tests/test_viewer_adapter.py` and `tests/test_multi_widget_backed_zarr.py`. They inherit `list.insert`, which emits nothing. The layer list of `_NapariLikeViewer` also makes the inserted layer active;
   - update the docstrings of `_refresh_shapes_section(...)`, which says the loaded layers stay, `_on_shapes_element_written(...)`, `_on_shapes_element_reloaded(...)` and `_refresh_shapes_section_for_shared_event(...)`, and the docs listed below;
   - add the phase 8 tests, and change the three existing tests listed with them (see "Tests");
   - remove the sentence starting "Until phase 8" from "Row warnings survive a shapes save or reload" under "Shapes card", and ", and, until phase 8, those of its own loaded layers" from the shapes warning test under "Tests".

`docs/development/styled_layers.md` describes the adapter contract as of phase 2b. Each of phases 5 to 8 updates it with what it adds:

- phase 5: the labels card as a listener of `labels_layers_changed`, loading on pick instead of **Add / Update in viewer**, and the new `ViewerWidget` handlers under "Where to find it". Also update the definition of a styled layer in `docs/development/labels_coloring.md`, which says it is created by **Add / Update in viewer**;
- phase 6: the restyle on `table_state_changed` with the spec stored on the binding, the rule for which layers it restyles, the annotation restyle after the last click, and the stale-source warnings;
- phase 7: the shapes card, the restyle of styled shapes layers on table changes, the per-row Fill checkbox as the source of the `fill` passed to a restyle, and the single `shapes_layers_changed` of a primary shapes swap. The shapes card switch of 7b updates "Where to find it" and renames "The labels card" to "The labels and shapes cards"; the Fill part and 7c add their rules, and 7d adds that the primary shapes row's remove button asks Shapes Annotation first;
- phase 8:
  - "Loading and restyling": `rebuild_styled_shapes_layer(...)` and the rebuild after a geometry write, with the kept place, name and active layer, the removal of a layer whose rebuild fails, and the failure of table-backed layers after deleting annotated shapes;
  - "Membership signals": the rebuild as a second swap held back by `_deferred_membership_signals`, and why it inserts the replacement instead of moving it;
  - "State on the binding": a rebuild registers a new binding with the old spec and `fill`, and a failed one leads to the removal of the old binding with its layer;
  - "Warnings survive a partial rebuild": the written element's warnings are then cleared by the rebuild, or dropped with the removed layers;
  - the "Annotation clicks together" bullet of "Refresh after table changes": a pending restyle finds the rebuilt layer, and skips a removed one;
  - "Where to find it": `rebuild_styled_shapes_layer`, the insert helper, the Viewer method that rebuilds, and the status card of removed layers.

Release phases 5 to 8 together. Between them, the labels card loads immediately while the shapes card still uses **Add / Update in viewer**. Between phases 5 and 6, a loaded styled labels layer is also not restyled after a table change, for example one colored by `user_class` while Object Classification annotates: **Add / Update** is gone, and its source is no longer in the completer. That is fine on the feature branch, but confusing in a release.

## Tests

Value classification (new `tests/test_color_value_classification.py`):

- one case per encoding: a pandas categorical column, a boolean column, an `object` column of booleans with missing values, 0/1 integers with and without missing values, other integers, floats, and strings;
- `None` for an all-missing non-categorical column and for a column with mixed value types, and `"pandas_categorical"` for an all-missing categorical column;
- discovery (`tests/test_color_source_options.py`) offers the same sources as before.

Discovery cost (phase 3):

- the existing tests in `tests/test_color_value_classification.py` and `tests/test_color_source_options.py` pass unchanged;
- each `infer_dtype` answer that decides directly gets a case with the same result as before: `object` columns of booleans, integers, 0/1, floats, integers mixed with floats, strings and bytes; `None` for datetime64, timedelta64, period, interval and complex dtypes, and for `object` columns of datetimes, dates, times, timedeltas and `Decimal` values;
- the fallback keeps the current result: strings mixed with bytes are string, `Fraction` values and integers mixed with `Fraction` values are continuous, booleans mixed with integers, integers mixed with strings, and dicts are `None`;
- a nullable integer column (`Int64`) and a pandas `string` column classify as before;
- in the Viewer widget, building the cards and refreshing them after a table change build `LinkedTableColorSources` once per linked table, even when the table annotates several labels and shapes elements (for example `table_multi` in `sdata_blobs_multi_region`), and the cards linked to one table hold the same object.
- after a table event, only the cards linked to the event's table, before or after the event, get new linked-table sources, and only that table is discovered again: other cards keep their objects, and a refreshed card keeps the objects of its other linked tables. A table newly created for an element appears in that element's card, and a table that no longer annotates an element leaves it.

Labels styling (`tests/test_labels_styling.py`):

- an `object`-dtype boolean column with missing values, and an `object`-dtype 0/1 column, are colored as categorical (before phase 1: continuous);
- a 0/1 column is colored as categorical on a labels element whose own rows hold only 0s, because the full column is classified;
- a column that discovery would not offer, for example one holding only missing values, raises `ValueError` (before phase 1: colored as continuous);
- every other column type is colored as before.

Color source specs (`tests/test_color_source.py`):

- `TableColorSourceSpec` and `ShapeColumnColorSourceSpec` no longer take `value_kind`;
- two table specs are equal exactly when their table, source kind, key and matrix are equal, so `vars (X)` and `vars (counts)` of the same var are different specs;
- a table spec never equals a shapes-column spec;
- `identity` is unchanged.

Adapter (`tests/test_viewer_adapter.py`):

- `labels_layers_changed` / `shapes_layers_changed` fire on register, on insertion of an already registered layer, on napari removal, on reorder and on `_remove_layer_from_viewer_and_registry(...)`, for primary and styled layers;
- they fire for bindings registered without a coordinate system;
- `sync_primary_shapes_layer_binding(...)` emits `shapes_layers_changed` but not `primary_shapes_layer_registered`;
- `remove_styled_*_layer(...)` removes only the matching variant and leaves siblings and the primary layer alone;
- `remove_styled_*_layer(...)` returns `None` when no layer matches, and raises `ValueError` when two live layers match the same spec;
- `get_loaded_styled_*_layers(..., style_spec=...)` returns only the layers for that spec, and every styled layer of the element without it;
- `get_loaded_labels_layers(...)` and, in phase 7, `get_loaded_shapes_layers(...)` return the primary and styled layers of one element in viewer order, filtered by coordinate system when one is given, and leave out the layers of other elements and the bindings of layers that are not in the viewer;
- `get_loaded_shapes_layers(...)` includes point-radius layers rendered as `Points`, primary and styled;
- loading the same source again after its column changed kind resolves to the existing styled layer and restyles it, without a second layer;
- `X` and a layer for the same var stay separate layers;
- the instance-key column is still colored as instances, decided by its name alone;
- `ShapesLayerBinding` rejects `fill=True` for a primary binding and for a binding rendered as `Points`;
- `ensure_styled_shapes_loaded(..., fill=True)` records `fill=True` for a layer rendered as `Shapes`, and `False` for a point-radius layer rendered as `Points`;
- restyling with a different `fill` replaces the binding and emits `shapes_layers_changed`; restyling with the same spec and `fill` keeps the binding object and emits nothing;
- `LayerBindingRegistry.replace_binding(...)` replaces the binding of a registered layer, and raises `ValueError` for a layer without a binding;
- `replace_primary_shapes_layer(...)` emits `shapes_layers_changed` once, after the old layer is removed, and a listener that queries the layers then finds one primary layer. A failed build or a failed registration of the replacement emits nothing; a failure to remove the old layer emits once;
- when coloring a newly created styled labels or shapes layer raises, the call raises, no layer or binding is left, and no membership signal fires;
- when registering a newly created styled labels or shapes layer fails, the layer is removed from the viewer;
- when restyling an existing styled layer raises, the layer and its binding stay;
- a layer colored before it is added to the viewer keeps its colors after insertion: the colormap and features of a labels layer, and the colors of a shapes layer rendered as `Shapes` or as `Points`;
- `rebuild_styled_shapes_layer(...)` puts a new layer at the old layer's index, between the layers below and above it, and keeps `visible`, `opacity`, spec and the binding's `fill`. It keeps the layer's current name, also one the user gave it, and returns `created=True`;
- it emits `shapes_layers_changed` once, after the old layer is removed, and neither `primary_labels_layers_changed` nor `image_layers_changed`: inserting at the index reorders nothing;
- when another layer was active, it stays active; when the old layer was active, the replacement is;
- it handles a change of rendering mode from `Shapes` to `Points`, with `fill` normalized to `False`. Only this test reaches that path (see "Paths only a test reaches");
- it raises `ValueError` when no layer, or more than one, is loaded for the spec;
- when building or coloring the replacement fails, nothing is added to the viewer and nothing is emitted; when registering it fails, the replacement is removed; when removing the old layer fails, the replacement is removed again and the error raised. In each case the old layer and binding stay.

Shapes styling (`tests/test_shapes_styling.py`):

- a shapes-column layer whose column changed kind after loading is colored with the column's current kind;
- a shapes column that is no longer colorable raises `ValueError`;
- table-backed and shapes-column coloring color every column type as before.

Layer rows:

- new `tests/test_layer_row.py` for `_LayerRow`: intents are emitted without mutating the layer, visibility follows native events, `dispose()` is idempotent, the warning state renders, an extra control can be added and its signals reach the owner, and rows can be built for `Labels`, `Shapes` and `Points` layers;
- the existing `tests/test_image_layer_row.py` keeps passing unchanged.

Viewer widget (`tests/test_viewer_widget.py`):

- accepting a completer value loads the styled layer without any button click, and the row appears;
- a first load whose coloring fails shows the error card, adds no row and leaves no layer in the viewer;
- a loaded source is left out of the completer and comes back after removal;
- deleting a styled layer in napari removes its row;
- reordering layers in napari reorders the rows;
- "Remove all" removes only styled layers, not the primary layer;
- the primary row switches between **Load in viewer** and a live row when the primary layer is added or removed, including from napari, and the live row is labelled with the element name;
- with more than one linked table, table-backed rows end with the table name (`leiden · obs · table_multi`); with one linked table they do not;
- rebuilding the cards, for example on a coordinate-system change, and clearing them dispose their rows: changing the visibility of a layer afterwards reaches no deleted row;
- a table event that lists `obs/<column>` restyles a loaded layer colored by that column, and leaves alone the layers of other columns, of other tables, and of labels elements not in `event.regions`;
- a table event that lists `uns/<column>_colors` restyles every loaded layer colored by that column, whatever `event.regions` says;
- a table event with only `obsm` or other `uns` paths, for example canonical centers or a feature matrix, restyles nothing, whatever its `change_kind`;
- a loaded var source is not restyled by any table event: `_paths_read_by(...)` returns no path for it;
- a change that alters how a column is classified restyles the loaded layer in place: no second layer is created, and the colors follow the new kind;
- a column that still exists but can no longer color a layer, for example one holding only missing values, gets the row warning: the restyle raises;
- a column that is gone when its `obs` path is reported, for example after a reload, keeps the layer and shows a row warning;
- a warning is cleared by a successful restyle. That a warning survives a row rebuild is tested on the loaded list itself (`tests/test_styled_layer_list.py`): in the Viewer, a styled row is rebuilt only after a successful restyle, which clears the warning anyway;
- the row warning of a failed restyle shows the error message, and no status card appears; a successful restyle shows no status card either;
- several Object Classification annotation events within the delay restyle a matching layer once, after the last one; events from other sources restyle at once; a layer removed before the delay ends is not restyled;
- a save of a shapes element within the delay of an annotation click does not drop the pending labels restyle (added in the shapes card switch of phase 7b);
- in phase 6, a table event restyles no styled shapes layer. In phase 7, a table event restyles a styled shapes layer by the same rule, keeps its Fill, and never restyles a shapes-column source. The phase 6 test is turned into the phase 7c one: it registers the styled shapes layer with `fill=True`, not the adapter's default, records the keyword arguments of the restyle, and checks `fill=True`;
- a table event while a shapes-column layer is loaded raises nothing, and still refreshes the linked tables of the cards; `_table_event_changes_styled_layer(...)` returns `False` for a shapes-column spec;
- Object Classification annotation events restyle a matching styled shapes layer after the delay, as they do labels layers;
- shapes, phase 7c: a failed restyle of a styled shapes layer after a table event shows the row warning and no status card; a later successful restyle clears it. A stub that raises `ValueError` is enough;
- shapes, phase 7c: a save or reload of a shapes element within the delay of an annotation click keeps a pending shapes restyle, which then restyles the layer through the rebuilt card. This is the shapes twin of `test_viewer_widget_shapes_save_keeps_a_pending_labels_restyle`;
- shapes, phase 7c: a Fill change made within the delay of an annotation click is not undone when the pending restyle runs;
- shapes, phase 7c: a pending restyle of a styled shapes layer removed before the delay ends is skipped;
- phase 7c: the full refresh drops the pending annotation restyles, of a labels layer and of a shapes layer. The test calls `_refresh_coordinate_system_content()` with the layers still loaded, as `test_viewer_widget_full_refresh_drops_the_shapes_row_warnings` does. No other test checks the cancel: the delay tests also pass without it;
- test data for phase 7c: `_make_colorable_shapes_sdata(...)` has no tables, so the shapes tests with real table coloring need a table that annotates a shapes element. A helper in `tests/test_viewer_widget.py` builds it, modeled on `make_table_backed_shapes_sdata()` in `tests/test_viewer_adapter.py`. The test modules do not import from each other, and each already keeps its own data helpers, as `_make_colorable_shapes_sdata(...)` and `make_colorable_shapes_sdata(...)` show;
- a restyle keeps a name the user gave the layer in napari, for labels after a table event and for shapes after a Fill change; a newly created layer gets the generated name;
- the status-card builders produce the same cards from the element name and spec as they did from the request;
- shapes, Fill: toggling Fill on a shapes-column row sets that layer's face alpha to `SHAPES_FACE_ALPHA` and leaves the other layers alone. It keeps the same layer object, replaces its binding with `fill=True`, and shows no status card. Toggling it off again sets the face alpha back to 0;
- shapes, Fill: rows of point-radius layers rendered as `Points` have no Fill checkbox (an extension of the point-radius rows test);
- shapes, Fill: after the colored column can no longer color the layer (`sdata.shapes["cells"][<column>] = np.nan`), a Fill change keeps the layer and its binding, shows the row warning, sets the checkbox back to `binding.fill`, and shows no status card. A later successful Fill change clears the warning;
- shapes, Fill: a Fill intent for the state the binding already has restyles nothing, replaces no binding, and leaves the checkbox showing `binding.fill`;
- shapes, added in the shapes card switch of phase 7b: the shapes versions of the phase 5 tests above:
  - the primary row loads, hides and removes the primary layer, and follows a removal in napari;
  - accepting a shapes-column source and a table source each loads a styled layer, and the row appears;
  - a first load whose coloring fails adds no row and leaves no layer;
  - layers loaded before the widget was built get rows;
  - two primary layers of one element show the membership error;
  - the full rebuild, the shapes-only rebuild after `shapes_element_written`, and clearing the cards dispose the shapes rows;
  - a point-radius element (`blobs_circles`), whose primary and styled layers are `Points` layers, gets rows;
  - a shapes element without a linked table offers its own columns, and loads them;
- shapes: a save or reload of one shapes element keeps the row warnings of the other elements' loaded layers;
- shapes: a coordinate-system change still drops the row warnings, as the full refresh does for labels;
- the labels card keeps its behavior after the shared base class is extracted: the labels tests pass, apart from renames;
- shapes, phase 7d, with a fake removal participant registered on the app state:
  - removing the primary shapes layer sends one request with the SpatialData object, the shapes name, the coordinate system and the live primary layer;
  - a `False` answer removes nothing, keeps the row and shows no status card; a `True` answer removes the layer and shows "Shapes Layer Removed";
  - when the fake participant replaces the primary layer before it answers `True`, nothing is removed and the card shows the new layer;
  - removing a primary labels layer never asks;
  - two live primary shapes layers show the error without asking: extend `test_viewer_widget_primary_shapes_removal_removes_neither_of_two_live_primary_layers`;
  - without a live primary layer, nothing is asked.

Cards on their own (`tests/test_styled_layer_list.py`), added in the shapes card switch of phase 7b: the shapes card rejects a labels binding, accepts styled bindings with either spec type, and lists "Shapes column" first.

The Fill checkbox on the loaded list and the card (`tests/test_styled_layer_list.py`, phase 7b):

- a row rendered as `Shapes` has a checkbox checked from `binding.fill`; a row rendered as `Points` and a labels row have none;
- the checkbox is named after its row, and renamed by `set_show_table_names(...)` for a table source;
- `fill_requested` carries the spec and the new state, and an intent from a replaced row is dropped;
- the checkbox of a kept row is set back from `binding.fill`: after a reconcile, after `refresh_row_presentation(...)`, and right after the intent when the binding is unchanged;
- after a reconcile with `replace(binding, fill=True)`, keyboard focus moves to the new row's checkbox. The list is shown and its window activated first, with `qtbot.waitUntil(...)`;
- the shapes card forwards `styled_source_fill_requested(shapes_name, spec, fill)`, and the labels card has no such signal.

Row warnings on the loaded list and the card (`tests/test_styled_layer_list.py`, phase 7b): the list's `warnings` and the card's `styled_source_warnings` return the warnings by spec, as a copy that changing does not change the list.

Shapes Annotation with the Viewer (`tests/test_multi_widget_backed_zarr.py`, with a zarr-backed SpatialData object, which a reload needs. Its dummy viewer sends napari's `removed` event when a layer is removed, which Shapes Annotation's cleanup relies on; the dummy viewer in `tests/test_viewer_widget.py` does not. Shapes Annotation learns that a layer became active only through `layers.selection.events.active`, and napari makes a newly added layer active. The phase 7b tests therefore use a separate dummy viewer whose selection sends that event and whose `add_layer(...)` makes the new layer active, as `AutoActivatingDummyViewer` in `tests/test_shapes_annotation_widget.py` does; the module's other tests keep their viewer):

- phase 7b: reloading a shapes element in Shapes Annotation shows no membership error on its card and no error card. The test records every status card the Viewer widget shows during the reload, and checks that none is a membership error: a membership error from two primary layers would be cleared again by the next valid snapshot, and the reload rebuilds the cards, so the end state alone would not show it. It also checks that the rebuilt card's primary row holds the reloaded layer;
- phase 7d: while Shapes Annotation has unsaved edits in a primary shapes layer, its row's remove button asks to discard them, once, with the `"remove_layer"` reason. The test stubs `_confirm_discard_annotation_layer(...)` on the instance and records its calls. Cancelling keeps the layer, the edits and the row, and shows no status card: "Shapes Layer Removed" is not shown. Accepting removes the layer; afterwards the Annotation context reports no unsaved edits, the target is create-new, and **Load in viewer** for the same element opens a new edit session. Those three checks also hold without 7d, since a removal already cleans up that way; the recorded question is what guards 7d. Without unsaved edits, or for another element, the layer is removed and the stub is not called. The other element is loaded before the edits are made, or is the point-radius `blobs_circles`: loading an element rendered as `Shapes` while edits are unsaved would show the "Switching shapes target" dialog first;
- phase 7b: **Load in viewer** for an element, while another element has unsaved edits, shows Shapes Annotation's "Switching shapes target" dialog, as **Add / Update** did before. The loaded element is an in-memory copy of `blobs_polygons`: Shapes Annotation adopts only primary layers rendered as `Shapes`, so the point-radius `blobs_circles` would not ask. Cancelling keeps the edits and the target, after Shapes Annotation reactivates its own layer on the next event-loop turn; accepting switches the target to the loaded element;
- phase 8, with `_NapariLikeViewer`: a save in Shapes Annotation that adds a shape, and a reload, each rebuild a styled shapes layer of the edited element in its place. Shapes Annotation keeps its edit session, and its layer is still the active layer. The test records every status card the Viewer widget shows, and checks that none is a membership error or an error card.

App state (`tests/test_app_state.py`):

- `request_primary_shapes_layer_removal(...)` returns `True` without a participant, and the participant's answer otherwise;
- a second removal participant is rejected with `RuntimeError`, and unregistering a participant that is not the registered one does nothing.

Annotation widget (`tests/test_annotation_widget.py` and `tests/test_shapes_annotation_widget.py`, phase 7d):

- destroying the Annotation widget unregisters both of its participants: extend `test_annotation_widget_destruction_unregisters_coordinate_change_participant`;
- the Shapes Annotation child registers neither participant: extend the check in `test_shapes_annotation_child_constructs_without_shared_selectors_or_transition_participation`;
- `confirm_primary_shapes_layer_removal(...)` asks only for the layer it edits, and only when that layer has unsaved edits, and returns the user's answer; for another layer, or without unsaved edits, it returns `True` without asking. After a cancel, the layer, the session and the Annotation context are unchanged, and no `edit_session_dirty_changed` is emitted.

Shapes geometry writes in the Viewer (`tests/test_viewer_widget.py`, phase 8):

- after a save that deletes and adds shapes, a shapes-column layer is a new layer in the same place with the new geometry, its row is rebuilt with the same Fill, no status card is shown, and the Viewer does not touch the primary layer;
- a table-backed layer: after adding shapes without a table row, it is rebuilt and the new shapes are hidden. After deleting a shape that has a table row, the layer is removed with its row, and the status card names it with the table's error, while a shapes-column layer of the same element is rebuilt. Once the table no longer has a row for the deleted shape, the source can be picked again (see "Table-backed layers after deleting annotated shapes");
- a removed colored column: the test replaces `sdata.shapes["cells"]` with a copy without the column and emits the event itself, since a save keeps every column. The layer is removed with its row, and the status card names the column;
- a successful rebuild clears a warning carried over from before the write, for example one from a failed Fill change whose column has values again;
- the styled layers of other shapes elements are the same objects after the write;
- a name the user gave the styled layer is kept;
- a reload rebuilds styled shapes layers in the same way as a save.

The status card of removed layers (`tests/test_viewer_status_card.py`, phase 8): `build_styled_shapes_removed_card_spec(...)` names each removed layer with the error of its rebuild, uses the plural title for several layers, and puts the full element name in the tooltip when the shown name is shortened.

Existing tests that phase 8 changes:

- `test_viewer_widget_rebuilds_and_clear_dispose_shapes_rows` reads the styled layer from the viewer again after the save, since the save replaces it;
- in `test_viewer_widget_shapes_save_or_reload_keeps_the_row_warnings_of_loaded_layers`, the saved element's layer is now removed by its failed rebuild, since its column still holds only missing values. The test checks that the other element's warning is carried over, and that the saved element has no row or warning left;
- `test_viewer_widget_shapes_save_keeps_a_pending_shapes_restyle` also checks that the pending restyle finds the rebuilt layer.

Before phase 5, about 30 references to `add_update_button` in `tests/test_viewer_widget.py` covered the labels and shapes Add / Update flow. Phase 5 rewrote the labels ones. The shapes card switch of phase 7b rewrote the 23 tests that used the shapes card's old controls (its `add_update_button`, `fill_toggle`, `action_hint_label`, and `ShapesLoadRequest` with `_add_or_update_shapes_layer(...)`) and deleted two (see "Implementation Phases"). No test uses those controls now.

Removing `value_kind` from the specs in phase 2a removed about 130 `value_kind=` arguments from spec constructors and test helpers, across nine test files: `tests/test_viewer_adapter.py`, `tests/test_shapes_styling.py`, `tests/test_viewer_widget.py`, `tests/test_viewer_status_card.py`, `tests/test_color_source.py`, `tests/test_labels_styling.py`, `tests/test_table_color_sources.py`, `tests/test_shapes_annotation_widget.py` and `tests/test_spatialdata.py`. The style results keep their `value_kind`, so assertions on `result.value_kind` stay, and so do the `value_kind` fields of load-result stubs in `tests/test_viewer_widget.py`.
