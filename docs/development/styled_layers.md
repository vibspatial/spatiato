# Styled layers: loading, restyling and removal

This document describes how Spatiato creates, restyles and removes the styled
labels and shapes layers of the Viewer widget: what identifies a styled layer,
in which order a layer is built, colored, added and registered, which state
lives on its binding, and which signals report that the loaded layers changed.
It is an internal developer contract, not user documentation.

Not covered here: how a labels layer's colors are drawn
([`labels_coloring.md`](labels_coloring.md)), how annotations are written to
the table ([`classifier.md`](classifier.md), [`table_state.md`](table_state.md)),
and which columns are offered as color sources
([`src/spatiato/core/color_source_options.py`](../../src/spatiato/core/color_source_options.py)).

## Terminology

- **Primary layer:** the main napari layer of a labels or shapes element, the
  one the annotation widgets color and edit. One per element and coordinate
  system.
- **Styled layer:** an extra, viewer-only layer of the same element, colored
  by one color source and named `<element>[<source label>]`, for example
  `blobs_labels[obs: cell_type]`. An element can have several, one per
  source.
- **Color source spec:** what a styled layer is colored by.
  `TableColorSourceSpec` names an `obs` column, or a var of one matrix, of a
  linked table. `ShapeColumnColorSourceSpec` names a column of the shapes
  GeoDataFrame itself, and is used for shapes only.
- **Binding:** the entry of a layer in `LayerBindingRegistry`, keyed by the
  layer object: `LabelsLayerBinding` or `ShapesLayerBinding`. It records the
  SpatialData object, element, coordinate system and role of the layer and,
  for a styled layer, its spec. Bindings are frozen dataclasses.
- **Rendering mode** (shapes): `"shapes"` for a napari `Shapes` layer, or
  `"points"` for point-radius shapes (every geometry a circle), which are drawn
  as a napari `Points` layer.
- **Rendered-row mapping** (shapes): `source_row_id_by_rendered_row`, the
  GeoDataFrame row of each napari row. One source row can give several napari
  rows, for example the parts of a `MultiPolygon`. Coloring uses it to give
  every part the value of its source row.

## One layer per source

A styled layer is identified by its SpatialData object, element, coordinate
system and spec. `ensure_styled_labels_loaded` and
`ensure_styled_shapes_loaded` look the layer up by these and restyle it when
it is already loaded, so loading a source twice never gives two layers.

This works because a spec names only the data (the table, source kind, key
and matrix, or the shapes column) and is compared by plain equality. It does
not say how the data is colored. Whether values are colored as categories or
with a continuous colormap is decided by `classify_color_values` from the
current values, each time a layer is colored, and reported in the style
result (`value_kind`). A column whose values changed kind, for example from
0/1 integers to other numbers, therefore restyles the same layer, now with a
continuous colormap.

Do not add fields to a spec that describe how its data is colored or shown:
two specs for the same data would no longer be equal, and one source could
get two layers. Display state such as Fill belongs on the binding (see "State
on the binding").

## Loading and restyling

`ensure_styled_labels_loaded` and `ensure_styled_shapes_loaded` load a new
layer, or restyle the loaded one from the current data:

```mermaid
flowchart TD
    start(["ensure_styled_*_loaded(sdata, element,<br/>coordinate system, spec)"]) --> lookup{"Layer loaded<br/>for this spec?"}
    lookup -- no --> build["Build the layer,<br/>named after the spec"]
    build --> color_new["Set its colors from the data"]
    color_new --> add["Add it to the viewer"]
    add --> register["Register its binding"]
    lookup -- yes --> color_existing["Set its colors again<br/>from the current data"]
    color_existing --> fill{"Shapes: fill changed?"}
    fill -- yes --> replace["Replace the binding"]
    fill -- no --> done(["Done"])
    replace --> done
    register --> done
```

Coloring only sets the layer's colors and features: the colormap of a labels
layer, or the face and edge colors of a shapes layer (face and border colors
when it is rendered as `Points`). napari draws them once the layer is in the
viewer, so a new layer shows its colors when it is added, and a loaded layer
shows the new colors right away.

**A new layer is colored before it is added.** If coloring raises, for
example for a column without any value, the layer was never shown or
registered: it is dropped and the error is raised. No uncolored layer is left
in the viewer.

**A failed restyle keeps the layer.** If coloring a loaded layer raises, the
layer keeps its binding and the colors it had, and the error is raised.

**A failed registration removes the layer.** Registration runs once the layer
is in the viewer. If it raises, `_remove_layer_after_failed_registration`
removes the layer again before the error is raised. A layer without a binding
would look like one the user added; the Annotation widget, for example, adopts
unbound shapes layers.

**The name is set when the layer is built.** A new layer is named
`<element>[<source label>]`; napari appends a number when it is inserted if a
layer with that name exists already. A restyle does not set the name again,
so a name the user gave the layer in napari survives restyles, including the
automatic ones after table changes (see "Refresh after table changes").

**Coloring uses only the layer and the data.** This is what makes the order
possible. `apply_table_color_source_to_labels_layer`,
`apply_table_color_source_to_shapes_layer` and
`apply_shape_column_color_source_to_shapes_layer` read the layer, `sdata` and
the spec, never the viewer or the binding registry. New coloring code must
keep to this: if it needed the binding, a new layer could only be colored
after registration, and a failed first coloring would leave a layer behind.
napari keeps the colors and features set on a layer before it is inserted;
tests load styled layers into a real `ViewerModel` to check this.

**Shapes are colored through the rendered-row mapping.** A new shapes layer
has no binding yet, so it is colored with the mapping from the build result
(`_BuiltShapesLayer`). The same mapping is then stored on the binding, and a
restyle reads it from there. `_apply_styled_shapes_color_source` picks the
coloring function for the spec in both cases. Labels need no such mapping: a
label id is matched to its table row directly.

### Rebuilding a styled shapes layer after a geometry write

In short: a styled shapes layer is a copy of the element's geometry, colored
by one source. When Shapes Annotation saves or reloads the element, that copy
is out of date, so the Viewer widget rebuilds every styled layer of the
element from the new geometry, and the new layer takes the old one's place.
The rebuild succeeds unless the data no longer fits the new geometry. Most
often, the layer is colored from a linked table (by an `obs` column or a var),
and a polygon that has a row in that table was deleted: Shapes Annotation does
not update the table, so the table still has a row for a polygon that is gone.
Then the old layer is removed.

```mermaid
flowchart TD
    loaded["Viewer: the primary layer and the styled layers<br/>of a shapes element are loaded"] --> edit["Shapes Annotation: the user adds,<br/>deletes or edits polygons"]
    edit --> write["Save or Reload: sdata.shapes holds<br/>a new element"]
    write -.-> primary["Primary layer: kept in sync<br/>by Shapes Annotation"]
    write --> stale["Each styled layer still shows<br/>the geometry from before the write"]
    stale --> rebuild["Viewer: rebuild each styled layer<br/>from the new element"]
    rebuild --> ok{"Rebuild<br/>succeeds?"}
    ok -- "yes" --> swap["Swap in the new layer:<br/>same place, name, look and Fill"]
    ok -- "no, e.g. the layer is colored from a linked table<br/>that still has a row for a deleted polygon" --> remove["Remove the old layer and show<br/>'Colored Layer Removed'"]
```

A styled shapes layer copies the element's geometry when it is built, and its
rendered-row mapping points at the rows of that geometry. When Shapes
Annotation saves or reloads the element (`shapes_element_written`,
`shapes_element_reloaded`), a restyle cannot fix the copy: deleted shapes
leave row ids that no longer exist, added shapes are missing, and the
rendering mode may have changed. So the Viewer widget rebuilds every styled
layer of the written element with `rebuild_styled_shapes_layer`, after it has
rebuilt the shapes cards. The event does not say what changed, so every save
or reload rebuilds. The primary layer is left alone: Shapes Annotation keeps
it in sync itself.

A rebuild replaces the layer with a new one, built and colored like a new
layer, from the spec and `fill` of the old binding:

- **The old layer's place, look and name stay.** The replacement takes the
  old layer's index in the layer list, its `visible` and `opacity`, and its
  current name, which the user may have changed in napari. Fill is kept,
  unless the replacement is rendered as `Points`.
- **The active layer stays active.** napari makes every inserted layer
  active. The rebuild makes the layer that was active before active again, or
  the replacement when the old layer was active, so a save does not move the
  user's next click away from the layer they edit. It reads that layer with
  `get_active_layer`: in a plugin widget, `viewer.layers.selection.active`
  can return a proxy around the layer, which `is` never matches.
- **A layer that cannot be rebuilt is removed.** A failed rebuild changes
  nothing in the viewer: a failed build or coloring adds nothing, and a failed
  insertion, registration or removal of the old layer removes the replacement
  again. The Viewer widget then removes the old layer, and with it its row.
  The old layer still shows the geometry from before the write, and its
  rendered-row mapping points at the rows of that geometry, so a later
  restyle, after a table or Fill change, would color it by position with the
  rows of the new element. One status card names the removed layers and their
  errors. The element's other styled layers are still rebuilt. A rebuild that
  succeeds clears the row's warning and shows no status card.
- **A layer colored from a linked table needs the table to match.** Shapes
  Annotation writes the shapes element, not the tables linked to it. A
  deleted shape that had a table row leaves that row in the table, and
  coloring from a table raises for table rows whose shape is missing. So a
  save that deletes such a shape removes each styled layer of the element
  that is colored from that table, by an `obs` column or a var. Once the table
  no longer has rows for deleted shapes, the source can be picked again.
  Shapes without a table row, such as added ones, are hidden, as always.

**Why a swap, not a removal and a new load.** Removing the old layer and then
loading the source again with `ensure_styled_shapes_loaded` would be simpler,
and a layer whose rebuild fails is removed anyway. But for a rebuild that
succeeds:

- the new layer would be added at the top of the layer list, with the
  generated name and default visibility and opacity;
- the card would see the source disappear and come back, and would rebuild
  its row in between.

The swap also keeps `rebuild_styled_shapes_layer` atomic: it either replaces
the layer or changes nothing, and the Viewer widget decides what happens to a
layer it could not rebuild.

## State on the binding

Spatiato reads the state of a styled layer from its binding, not from the
layer or from a widget:

- `style_spec`: the source, used to find the layer and to restyle it;
- shapes only: `shapes_rendering_mode`, the rendered-row mapping,
  `source_shapes_index_feature_name`, `skipped_geometry_count` (source rows
  whose geometry could not be drawn) and `fill`.

**Fill.** `ShapesLayerBinding.fill` records whether a styled layer fills its
shapes with their colors or only colors their edges. It is stored because it
cannot be read back from the layer: fill only sets the face alpha
(`_styled_shapes_face_alpha`), and shapes without a table row or with a
not-detected value get face alpha 0 as well, so a layer whose shapes are all
hidden looks unfilled either way. Code that restyles a layer passes the
binding's `fill`, so the layer keeps it.

- Only a styled layer rendered as `Shapes` can have `fill=True`; the binding
  rejects any other. A `Points` layer is always filled, so
  `ensure_styled_shapes_loaded` records `False` for it, whatever `fill` it is
  given.
- A restyle with another `fill` replaces the binding. Bindings are frozen, so
  the new one is built with `dataclasses.replace`, which keeps every other
  field, and stored with `LayerBindingRegistry.replace_binding`. It is replaced
  only after coloring succeeded, so it always records the fill the layer shows.
- A restyle with the same `fill` keeps the binding object.
- A rebuild after a geometry write registers a new binding for the new
  layer, with the old binding's spec and `fill` and the rendered-row mapping
  of the new geometry. When the rebuild fails, the Viewer widget removes the
  old layer, and with it the old binding and its mapping (see "Rebuilding a
  styled shapes layer after a geometry write").

## Membership signals

`ViewerAdapter.labels_layers_changed` and `ViewerAdapter.shapes_layers_changed`
report that the set or order of loaded labels or shapes layers changed,
primary or styled. They carry no data. A listener re-queries the registry and
the viewer, for example with `get_loaded_labels_layers` or
`get_loaded_shapes_layers`, which return every layer of an element, primary
and styled, in viewer order: after a removal the binding is already gone when
the signal fires, so a payload would be out of date. `get_loaded_shapes_layers`
includes the `Points` layers of point-radius shapes. The Viewer widget's labels
and shapes cards are such listeners (see "The labels and shapes cards"). So is
Shapes Annotation, which ends its edit session on `shapes_layers_changed` when
its layer is no longer in the viewer (see "How removing a primary shapes layer
asks first").

They are emitted:

- when a layer in the viewer gets a binding (`_handle_registered_binding`);
- when a layer that has a binding is inserted into the viewer
  (`_on_viewer_layer_inserted`);
- when a layer with a binding is removed from the viewer
  (`_on_viewer_layer_removed`), or removed by the adapter from a viewer that
  emits no removal event (`_remove_layer_from_viewer_and_registry`);
- when the viewer's layers are reordered and a layer with a binding is among
  them (`_on_viewer_layers_reordered`);
- shapes only: when the binding of a loaded shapes layer is replaced, after a
  Fill change or by `sync_primary_shapes_layer_binding`. Code that keeps
  binding objects must read them again then.

`replace_primary_shapes_layer` adds and registers the new primary shapes layer
before it removes the old one, so that a failure keeps the old layer. In
between, both layers are loaded, and a listener that re-queried then would see
two primary layers of one element. The swap therefore runs inside
`_deferred_membership_signals`, which holds the two signals back and emits each
one that was asked for once, when the swap ends, also when it fails. Every
emission of the two signals goes through `_emit_membership_signal`, so the
block holds back all of them.

The block changes when listeners hear about the swap, not the order of its
steps: the new layer is still added before the old one is removed. A Qt signal
runs its listeners inside `emit()`, before the next line of the emitting code,
so without the block a listener would run in the middle of the swap:
registering the new layer would emit while both layers are loaded, and removing
the old layer would emit a second time. The comment above the `with` block in
`replace_primary_shapes_layer` walks through the steps.

`rebuild_styled_shapes_layer` swaps a styled shapes layer in the same order,
inside the same block. It inserts the replacement at the old layer's index
rather than appending it and moving it there: a move emits napari's
`reordered`, which `_on_viewer_layers_reordered` answers with
`primary_labels_layers_changed` and `image_layers_changed` at once, since the
block holds back only the two membership signals. Inserting an unregistered
layer emits none of them.

Every labels or shapes binding counts, also one without a SpatialData object
or coordinate system; listeners filter on those when they re-query. A restyle
that keeps the binding object emits nothing, so a listener that rebuilds its
rows does not do so on every restyle. Changes to visibility, opacity or colors
emit nothing either: a listener that follows those connects to the napari
layer's own events. `image_layers_changed` follows the same rules for image
layers.

### Layers inserted without a binding

A layer inserted into the viewer without a binding, in practice one the user
created or imported through napari, is reported with `unbound_layer_inserted`,
which carries the layer. The adapter reports it one event-loop turn after
napari's `inserted` event, and only if the layer is then still in the viewer
and still has no binding. The wait has two reasons:

- napari makes an inserted layer active only after its `inserted` event. A
  listener that replaced or removed the layer at once would make napari
  activate a layer that is no longer in the list.
- Spatiato's loading paths add a layer to the viewer before they register it,
  in the same call. By the next turn a layer Spatiato loads has its binding,
  so it is not reported.

The signal is emitted for every layer type, and listeners filter. Shapes
Annotation adopts a 2D `Shapes` layer for a new shapes element. When the user
keeps a session with unsaved edits instead, it removes the layer again with
`remove_unbound_layer`. That method refuses a layer with a binding: a bound
layer is removed through its element, for example with `remove_shapes_layer`,
so that the registry and the membership signals stay right.

## Removing a styled layer

`remove_styled_labels_layer` and `remove_styled_shapes_layer` remove the layer
of one source and leave the element's other layers, primary and styled. They
find it with the `style_spec` filter of `get_loaded_styled_labels_layers` and
`get_loaded_styled_shapes_layers`, return `None` when no layer is loaded for
the spec, and raise `ValueError` when more than one is, since that breaks the
one-layer-per-source rule. The layer is removed through
`_remove_layer_from_viewer_and_registry`, which also unregisters its binding,
so the membership signal fires.

`remove_layers_for_sdata` and `remove_layers_outside_coordinate_system`
remove styled layers together with every other layer of a SpatialData object
or of the other coordinate systems.

## The labels and shapes cards

The labels and shapes cards of the Viewer widget (`_LabelsCardWidget` and
`_ShapesCardWidget`) are where a user loads, hides and removes the layers of
one labels or shapes element. Both follow the image card's pattern:

- **Loading on pick.** Accepting a source in the card's search field, by
  picking a completion or pressing Enter on an exact name, loads its styled
  layer at once through `ensure_styled_labels_loaded` or
  `ensure_styled_shapes_loaded`. There is no apply button. The search field
  offers only sources that are not loaded, so the card never restyles a
  loaded layer. A failed first load leaves no layer (see "Loading and
  restyling"), so no row appears and the source stays offered. A new styled
  shapes layer starts unfilled.
- **Shapes columns come first.** Besides the sources of its linked tables,
  the shapes card offers the element's own columns. When the element has
  columns that can color it, "Shapes column" is the first **Color source**
  entry, whichever table is selected and also when the element has no linked
  table.
- **The primary layer has its own row.** It is loaded only with the **Load**
  button of the card's "Not in viewer" row, never as a side effect of picking
  a source, and is kept out of the list of styled layers and out of "Remove all".
- **Removing a primary shapes layer asks first.** The primary shapes layer
  may be the layer Shapes Annotation edits, and removing it ends that edit
  session, with any unsaved edits. So the × of a primary shapes row asks
  Shapes Annotation first, through the app state and the Annotation widget.
  The primary labels row never asks. See "How removing a primary shapes
  layer asks first".
- **Rows come from live state.** A card keeps no list of loaded layers of its
  own. On every `labels_layers_changed` or `shapes_layers_changed`, the Viewer
  widget reads the element's layers with `get_loaded_labels_layers` or
  `get_loaded_shapes_layers`, splits them into the primary binding and the
  styled bindings, and passes both to `set_loaded_bindings`. A row is kept
  while its binding object is unchanged, and built again when it changes. The
  styled rows are in napari layer order. The `Points` layers of point-radius
  shapes get rows like any other.
- **Row labels start with the picked value.** A styled row reads
  `leiden · obs`, `CD3 · vars (counts)` or `area · column`, because a label is
  elided from the right. When the element has more than one linked table, the
  table name comes last, as in `leiden · obs · table_multi`, and a kept row is
  relabelled with `set_display_label` when that is switched on or off. As in
  the image card's rows, a label that is elided shows its full text, table
  included, on hover. `source_label` (`vars (counts): CD3`) is unchanged:
  status cards, errors and napari layer names use it.
- **Rows only emit intent.** A row's eye and × buttons, and its Fill
  checkbox, emit intent with the binding the row was built for. The Viewer
  widget resolves the live binding and then sets `layer.visible`, or calls
  `remove_labels_layer`, `remove_styled_labels_layer`, `remove_shapes_layer`,
  `remove_styled_shapes_layer` or `ensure_styled_shapes_loaded`. Only the
  adapter listens to, changes or reads napari's layer list: a widget adds,
  removes, replaces or activates a layer through it, follows the list
  through its signals, and asks it whether a layer is loaded with
  `is_layer_loaded`. A simple property of one layer, such as `visible`, the
  Viewer widget sets on the layer itself. For the × of a primary shapes row,
  it asks first (see "How removing a primary shapes layer asks first"). The
  rows follow visibility through napari's own `visible` event. See "How a
  row's intent reaches its napari layer".
- **A click on a row makes its layer active.** A left click on a row, outside
  its buttons and controls, makes the row's layer napari's active layer, as a
  click in napari's layer list does, and changes nothing else. The row of the
  active layer is highlighted, whatever made the layer active: a row click, a
  load, or napari's layer list. The image card's rows do the same, and so
  does the channel row of a Histogram card: the Histogram widget checks the
  row's binding, activates its layer through the adapter, and follows
  `active_layer_changed` to highlight the row in every card. A click on
  a primary shapes row is a selection like any other, so Shapes Annotation
  reacts as it does to one in napari's layer list: it opens the layer for
  editing, and asks first when its current session has unsaved edits.
- **Fill on shapes rows.** The row of a styled shapes layer rendered as
  `Shapes` has a **Fill** checkbox; a layer rendered as `Points` is always
  filled, and labels rows have none. The checkbox shows the binding's `fill`
  (see "State on the binding"), and the loaded list sets it from the binding
  again whenever it keeps a row, so a click that changed no binding does not
  leave it flipped. Toggling it restyles the layer from the current data,
  with `ensure_styled_shapes_loaded(..., fill=...)`. A change that succeeds
  replaces the binding, which rebuilds the row, and shows no status card; a
  failed one keeps the layer and shows the error as the row's warning. When
  the old checkbox had keyboard focus, the rebuilt row's checkbox gets it.
- **Rows are disposed.** Before the labels or shapes cards are rebuilt or
  cleared, the Viewer widget disposes them, so no deleted row stays connected
  to a layer event. A save or reload of a shapes element in Shapes Annotation
  rebuilds only the shapes cards.
- **Warnings survive a partial rebuild.** Row warnings live on the cards.
  Code that replaces cards while their layers stay loaded carries the warnings
  over, by element name and spec, as the shapes-only rebuild after a save or
  reload in Shapes Annotation does. The rebuild of the written element's
  styled layers then clears their warnings, or removes the layers, and with
  them their rows and warnings (see "Rebuilding a styled shapes layer after a
  geometry write"). The full refresh after a
  coordinate-system change or a new SpatialData object drops them, together
  with the layers.

### How a row's intent reaches its napari layer

Every action on a row, its eye, its ×, its Fill checkbox or a click on the
row, asks the same way. Its result returns by one of four ways back.

Asking:

1. The row emits its intent. It changes nothing itself.
2. Whoever built the row checks that the row still holds the binding it was
   built for, and ignores the intent otherwise: it may come from a row that a
   reconcile has just replaced. The card does this for the primary row, the
   loaded list (`_StyledLayerList`) for the rows of the styled layers.
3. The intent reaches the Viewer widget, which never changes a row itself.
   - The eye, the × and Fill send an identity: the element name, which the
     card adds, and for a styled row also the spec. A styled row's intent
     arrives as `styled_source_visibility_requested`,
     `styled_source_remove_requested` or, on a shapes card only,
     `styled_source_fill_requested`; the primary row's as
     `primary_visibility_requested` or `primary_remove_requested`. The Viewer
     widget finds the card by the element name and resolves the live binding
     again, from the viewer and the binding registry, before it changes the
     layer. The eye, × and Fill keep the identity contract of their cards:
     the Viewer widget looks the layer up again in the current SpatialData
     object and coordinate system, and refreshes the card when the layer is
     gone.
   - A click sends the binding itself, as `layer_activation_requested`. Every
     card sends a click the same way, image cards included, so one handler
     serves them all: it takes the layer from the binding, and ignores the
     click when the binding is no longer the one registered for its layer,
     for example because the layer was removed and the card's refresh is
     still to come. The difference from the eye, × and Fill is deliberate:
     both ways act only on a live layer, and moving those to the binding as
     well would change the signals of every card and drop the card refresh
     when the layer is gone.

The way back depends on the action:

| Action | The Viewer widget | How the row learns the result |
|---|---|---|
| Eye | sets `layer.visible` on the live layer | itself, from its layer's `visible` event |
| × | removes the live layer through the adapter; for a primary shapes layer, it asks first | it does not: the membership signal makes the card dispose the row |
| Fill | restyles the live layer with `ensure_styled_shapes_loaded(..., fill=...)` | the membership signal rebuilds the row with the new binding |
| Click | makes the layer active with `activate_layer` | it is told: after napari's active-layer event, `set_active` is called on it, through the Viewer widget and the card |

**The eye: the short way back.** The row follows its layer's `visible` event
itself, without the adapter, the Viewer widget or the card. A change made in
napari's layer list takes only the last arrow.

```mermaid
sequenceDiagram
    participant Row as Row (_LayerRow)
    participant List as _StyledLayerList
    participant Card as Labels or shapes card
    participant Viewer as ViewerWidget
    participant Adapter as ViewerAdapter
    participant Layer as napari layer
    Row->>List: visibility_change_requested(visible)
    Note over List: ignore the intent if the row no longer holds its binding
    List->>Card: visibility_requested(spec, visible)
    Card->>Viewer: styled_source_visibility_requested(element name, spec, visible)
    Viewer->>Adapter: look up the element's loaded layers and their bindings
    Adapter-->>Viewer: the live binding of the source
    Viewer->>Layer: layer.visible = visible
    Layer->>Row: events.visible
    Note over Row: update the eye button, without a reconcile of the card
```

**Fill and the ×: the long way back.** A Fill change replaces the binding,
which records the new fill, so it returns through the adapter's membership
signal and the card's reconcile, which rebuilds the row. A removal returns
the same way, except that the reconcile disposes the row instead:

```mermaid
sequenceDiagram
    participant Checkbox as Fill checkbox, in the row (_LayerRow)
    participant List as _StyledLayerList
    participant Card as _ShapesCardWidget
    participant Viewer as ViewerWidget
    participant Adapter as ViewerAdapter
    participant Layer as napari layer
    Checkbox->>List: toggled(fill)
    Note over List: ignore the intent if the row no longer holds its binding
    List->>Card: fill_requested(spec, fill)
    Card->>Viewer: styled_source_fill_requested(shapes name, spec, fill)
    Viewer->>Adapter: look up the element's loaded layers and their bindings
    Adapter-->>Viewer: the live binding of the source
    Viewer->>Adapter: ensure_styled_shapes_loaded(..., fill=fill)
    Adapter->>Layer: recolor in place from the current data, with the new fill
    Note over Layer: no event that the rows follow
    Note over Adapter: only when that succeeds, replace the binding,<br/>which records the new fill
    Adapter->>Viewer: shapes_layers_changed
    Viewer->>Card: set_loaded_bindings(...)
    Card->>List: rebuild the row, and move focus to its new checkbox
    Viewer->>Card: clear the row's warning, or set it when the restyle failed
    Note over List: on any outcome that keeps the row, set the checkbox from binding.fill
```

A Fill change runs its whole round trip inside the click on the checkbox: Qt
runs a signal's listeners inside `emit()`, so the row is rebuilt before the
click returns.

**A click: the way back through napari's active layer.** The highlight
returns through napari's active-layer event. The rows do not follow it,
because the active layer is viewer state, not a layer event. The adapter
forwards it as `active_layer_changed`, with the active layer read by
`get_active_layer`. The Viewer widget follows that signal and passes the
layer to every card with `set_active_layer`, and to each card it builds. A
card keeps the active layer, so a row built later is highlighted too. A
click takes this path on every row of the labels, shapes and image cards:

```mermaid
sequenceDiagram
    participant Row as Row (_LayerRow)
    participant Card as Card, or its loaded list
    participant Viewer as ViewerWidget
    participant Adapter as ViewerAdapter
    participant Selection as napari layer selection (viewer.layers.selection)
    Row->>Card: activation_requested()
    Note over Card: ignore the click if the row no longer holds its binding
    Card->>Viewer: layer_activation_requested(binding)
    Note over Viewer: ignore the click if the binding is no longer registered for its layer
    Viewer->>Adapter: activate_layer(layer)
    Adapter->>Selection: select_only(layer)
    Selection->>Adapter: events.active
    Adapter->>Viewer: active_layer_changed(layer)
    Viewer->>Card: set_active_layer(layer), for every card
    Note over Card: highlight the row of that layer, and no other
```

A layer made active in napari's layer list takes only the last three arrows.

### How removing a primary shapes layer asks first

The × of a primary shapes row reaches the Viewer widget like any other row
intent. The Viewer widget first looks for the element's live primary layer:
with none it refreshes the card, and with two it shows the error. Only with
exactly one does it ask before removing it:

- **One participant.** The app state holds at most one removal participant,
  the Annotation widget, which registers itself when it is built. A second
  one is rejected, so no widget can silently switch off another widget's
  protection of unsaved edits. Without a participant, the layer is removed
  without asking.
- **Only the edited layer with unsaved edits asks.** The Annotation widget
  passes the question on to Shapes Annotation, which shows its discard dialog
  only for the layer it edits, and only when that layer has unsaved edits.
  Only an explicit yes lets the removal go on.
- **Asking changes nothing.** A cancel keeps the layer, its row and the edit
  session, and shows no status card. After a yes, Shapes Annotation still
  changes nothing: the Viewer widget removes the layer through the adapter,
  and Shapes Annotation ends its session when the adapter reports the removal
  with `shapes_layers_changed`, after it has unregistered the layer. It does
  the same for a removal from napari's layer list, which asks nobody. So the
  session ends the same way whether the layer is removed with the row's × or
  from napari's layer list.
- **A yes counts only for the same layer.** The dialog runs its own event
  loop, so timers and worker callbacks can change the viewer while it is
  open. After a True answer, the Viewer widget removes the layer only while
  the SpatialData object and coordinate system are unchanged and the layer
  is still the element's live primary layer. Otherwise it removes nothing,
  and the card shows the live state.

```mermaid
sequenceDiagram
    participant Viewer as ViewerWidget
    participant AppState as SpatiatoAppState
    participant Annotation as AnnotationWidget (removal participant)
    participant Shapes as ShapesAnnotation
    participant Adapter as ViewerAdapter
    participant Layers as napari layer list
    Note over AppState,Annotation: when it is built, AnnotationWidget registers itself<br/>as the one removal participant
    Note right of Viewer: × of a primary shapes row:<br/>resolve the live primary layer
    Viewer->>AppState: request_primary_shapes_layer_removal(request)
    Note over AppState: no participant registered: answer True at once
    AppState->>Annotation: prepare_primary_shapes_layer_removal(request)
    Annotation->>Shapes: confirm_primary_shapes_layer_removal(request.layer)
    Note over Shapes: ask only for the layer it edits, when it has unsaved edits,<br/>otherwise answer True. Change no state.
    Shapes-->>Annotation: True or False
    Annotation-->>AppState: True or False
    AppState-->>Viewer: True only for an explicit True
    alt False: the user cancels, or the participant answers anything but True
        Note right of Viewer: keep the layer and its row, show no status card
    else True: the layer is still the live primary layer
        Viewer->>Adapter: remove_shapes_layer(...)
        Adapter->>Layers: remove the layer
        Layers->>Adapter: events.removed
        Note over Adapter: unregister the layer
        Adapter->>Shapes: shapes_layers_changed
        Note over Shapes: its layer is no longer in the viewer: end the session<br/>as for a removal from napari's layer list: clear, target back to create-new
    else True: the layer changed while the dialog was open
        Note right of Viewer: remove nothing, the card shows the live state
    end
```

## Refresh after table changes

Widgets that change a table send a `TableStateChangedEvent`: the table, the
changed paths, the elements whose rows changed (`regions`), and the sender.
On each event, the Viewer widget restyles the styled labels and shapes layers
that read the changed data (`_on_table_state_changed`), so their colors follow
the table:

- **Only the layers that read the changed data.** A layer is restyled when the
  event names its table and lists its `obs` column, for the layer's element,
  or the column's stored palette in `uns`. Other changes restyle nothing, and
  deciding reads no data. So a palette change restyles every layer of the
  column, also when its element's colors stay the same, for example after a
  new class that only rows of another element have. A var source never
  matches: table events cannot report changes to `X` or `layers`. A
  shapes-column source never matches either: a shapes column is not table
  data.
- **With the spec on the binding.** The restyle calls
  `ensure_styled_labels_loaded` or `ensure_styled_shapes_loaded`, which reads
  the current data. A failure, for example a column that is gone, keeps the
  layer and shows the error as a warning on its row; a success shows nothing
  and clears the warning.
- **A shapes layer keeps its Fill.** The restyle passes the `fill` of the
  layer's binding, read when the restyle runs, so a table change never
  changes Fill.
- **Annotation clicks together.** Object Classification recolors the clicked
  label in its own layer at once. Styled layers only follow the annotations,
  so its events are restyled once, shortly after the last click. A Fill
  change, or a save or reload of a shapes element, in that time keeps the
  pending restyles. A pending restyle looks its layer up again when it runs,
  so after a save or reload it restyles the rebuilt layer, and skips a layer
  that could not be rebuilt and was removed. Only the full
  refresh of the cards, after a SpatialData load or a coordinate-system
  change, drops them: it usually removes their layers.

After a table change, the cards also refresh the sources they offer in their
search, for the changed table only.

## Where to find it

- Adapter: `ensure_styled_labels_loaded`, `ensure_styled_shapes_loaded`,
  `get_loaded_labels_layers`, `get_loaded_shapes_layers`,
  `get_loaded_styled_labels_layer(s)`, `get_loaded_styled_shapes_layer(s)`,
  `remove_styled_labels_layer`, `remove_styled_shapes_layer`,
  `rebuild_styled_shapes_layer` with `_insert_layer_into_viewer` and
  `_reactivate_layer`, `_build_labels_layer`, `_build_shapes_layer`,
  `_apply_styled_shapes_color_source`,
  `_remove_layer_after_failed_registration`,
  `_remove_layer_from_viewer_and_registry`, and the membership signals with
  `_emit_membership_signal`, `_deferred_membership_signals`,
  `_handle_registered_binding`, `_on_viewer_layer_inserted`,
  `_on_viewer_layer_removed` and `_on_viewer_layers_reordered`, and
  `activate_layer`, `get_active_layer` and `active_layer_changed` with
  `_on_viewer_active_layer_changed`, and `is_layer_loaded`, in
  [`src/spatiato/viewer/adapter.py`](../../src/spatiato/viewer/adapter.py).
- Bindings: `LabelsLayerBinding`, `ShapesLayerBinding` and
  `LayerBindingRegistry` (`register_*_layer`, `replace_binding`,
  `find_bindings`), in the same module.
- Layers inserted without a binding: `unbound_layer_inserted` with
  `_report_unbound_layer_inserted`, and `remove_unbound_layer`, in
  [`src/spatiato/viewer/adapter.py`](../../src/spatiato/viewer/adapter.py);
  `ShapesAnnotation._maybe_adopt_native_shapes_layer` and
  `_remove_pending_native_shapes_layer` in
  [`src/spatiato/widgets/shapes_annotation/widget.py`](../../src/spatiato/widgets/shapes_annotation/widget.py).
- Specs: `TableColorSourceSpec` and `ShapeColumnColorSourceSpec` in
  [`src/spatiato/core/_color_source.py`](../../src/spatiato/core/_color_source.py).
- Classification: `classify_color_values` in
  [`src/spatiato/core/color_value_classification.py`](../../src/spatiato/core/color_value_classification.py).
- Coloring and names: `apply_table_color_source_to_labels_layer` and
  `build_styled_labels_layer_name` in
  [`src/spatiato/viewer/labels_styling.py`](../../src/spatiato/viewer/labels_styling.py);
  `apply_table_color_source_to_shapes_layer`,
  `apply_shape_column_color_source_to_shapes_layer`,
  `build_styled_shapes_layer_name` and `_styled_shapes_face_alpha` in
  [`src/spatiato/viewer/shapes_styling.py`](../../src/spatiato/viewer/shapes_styling.py).
- Viewer widget: the handlers of both card types, `_add_styled_source`,
  `_remove_styled_source`, `_remove_all_styled_sources`,
  `_change_styled_visibility`, `_load_primary_layer`, `_remove_primary_layer`
  and `_change_primary_visibility`, connected by `_connect_card` and finding
  their card with `_find_card`; for shapes only, `_change_styled_shapes_fill`,
  `_restyle_styled_shapes_layer` and the question before a primary shapes
  layer is removed, `_confirm_primary_shapes_layer_removal`; the adapter calls
  for a card's kind,
  `_ensure_card_primary_loaded`, `_ensure_card_styled_loaded`,
  `_remove_card_primary_layer` and `_remove_card_styled_layer`; the live
  bindings, `_on_labels_layers_changed`, `_on_shapes_layers_changed`,
  `_refresh_card_membership`, `_get_live_card_bindings`,
  `_get_live_labels_bindings`, `_get_live_shapes_bindings`,
  `_split_live_bindings`, `_resolve_live_primary_binding` and
  `_resolve_live_styled_binding`; disposing rows, `_dispose_cards`; after a
  save or reload, `_refresh_shapes_section_for_shared_event`, the shapes-only
  refresh `_refresh_shapes_section` and the rebuild of styled shapes layers
  `_rebuild_styled_shapes_layers`; the
  full refresh, `_refresh_coordinate_system_content`; after table changes,
  `_on_table_state_changed`, `_restyle_styled_layers_for_table_event`,
  `_restyle_styled_layer`, `_restyle_styled_labels_layer`,
  `_restyle_pending_annotation_layers`, `_cancel_pending_annotation_restyles`,
  `_table_event_changes_styled_layer`, `_paths_read_by`,
  `_refresh_cards_linked_tables` and `_get_linked_tables_after_table_change`;
  the active layer, `_activate_card_layer` and `_on_active_layer_changed`;
  in [`src/spatiato/widgets/viewer/widget.py`](../../src/spatiato/widgets/viewer/widget.py).
- Histogram widget, the active layer of a card's channel row:
  `_activate_card_overlay_layer`, which checks the row's binding with
  `_resolve_exact_card_overlay_binding`, `_on_active_layer_changed` and
  `_apply_active_layer_to_card_row`, in
  [`src/spatiato/widgets/histogram/widget.py`](../../src/spatiato/widgets/histogram/widget.py).
- The status card for styled shapes layers removed after a failed rebuild:
  `build_styled_shapes_removed_card_spec` in
  [`src/spatiato/widgets/viewer/status_card.py`](../../src/spatiato/widgets/viewer/status_card.py).
- Removing a primary shapes layer: `PrimaryShapesLayerRemovalRequest`,
  `PrimaryShapesLayerRemovalParticipant`,
  `request_primary_shapes_layer_removal`,
  `register_primary_shapes_layer_removal_participant` and
  `unregister_primary_shapes_layer_removal_participant` in
  [`src/spatiato/_app_state.py`](../../src/spatiato/_app_state.py);
  `AnnotationWidget.prepare_primary_shapes_layer_removal` in
  [`src/spatiato/widgets/annotation/widget.py`](../../src/spatiato/widgets/annotation/widget.py);
  `ShapesAnnotation.confirm_primary_shapes_layer_removal` and
  `ShapesAnnotation._on_shapes_layers_changed` in
  [`src/spatiato/widgets/shapes_annotation/widget.py`](../../src/spatiato/widgets/shapes_annotation/widget.py).
- Cards: `_ImageCardWidget` in
  [`src/spatiato/widgets/viewer/image_widget.py`](../../src/spatiato/widgets/viewer/image_widget.py),
  `_ElementCardWidget` in
  [`src/spatiato/widgets/viewer/element_card.py`](../../src/spatiato/widgets/viewer/element_card.py),
  `_LabelsCardWidget` in
  [`src/spatiato/widgets/viewer/labels_widget.py`](../../src/spatiato/widgets/viewer/labels_widget.py),
  `_ShapesCardWidget` in
  [`src/spatiato/widgets/viewer/shapes_widget.py`](../../src/spatiato/widgets/viewer/shapes_widget.py),
  `_StyledLayerList` in
  [`src/spatiato/widgets/viewer/styled_layer_list.py`](../../src/spatiato/widgets/viewer/styled_layer_list.py),
  and the rows `_LayerRow` and `_LoadLayerRow`, the "Not in viewer" row with
  its **Load** button, in
  [`src/spatiato/widgets/common/layer_row.py`](../../src/spatiato/widgets/common/layer_row.py).
- Tests: [`tests/test_viewer_adapter.py`](../../tests/test_viewer_adapter.py),
  [`tests/test_labels_styling.py`](../../tests/test_labels_styling.py),
  [`tests/test_shapes_styling.py`](../../tests/test_shapes_styling.py),
  [`tests/test_styled_layer_list.py`](../../tests/test_styled_layer_list.py),
  [`tests/test_layer_row.py`](../../tests/test_layer_row.py),
  [`tests/test_viewer_widget.py`](../../tests/test_viewer_widget.py),
  [`tests/test_histogram_widget.py`](../../tests/test_histogram_widget.py) for
  the channel row of a Histogram card, and, for
  the Viewer widget together with Shapes Annotation,
  [`tests/integration/test_viewer_and_shapes_annotation.py`](../../tests/integration/test_viewer_and_shapes_annotation.py).
  The removal participant is tested in
  [`tests/test_app_state.py`](../../tests/test_app_state.py),
  [`tests/test_annotation_widget.py`](../../tests/test_annotation_widget.py) and
  [`tests/test_shapes_annotation_widget.py`](../../tests/test_shapes_annotation_widget.py).
