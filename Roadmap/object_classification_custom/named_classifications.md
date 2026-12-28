# Named Classifications In Object Classification

Status: data model and widget agreed, with renaming and removing a class. The
widget's layout was agreed from the Object Classification mockups, step 3 of
[`ui/ui_cleanup.md`](../ui/ui_cleanup.md). Steps 1 and 2 of the
[order of the work](#order-of-the-work) are done.

## Goal

A user who needs one classifier on CD8 and another on CD14, for the same
labels element, now has to create two tables. Object Classification reads its
annotations from `user_class` and writes its predictions to `pred_class` and
`pred_class_confidence`, names fixed in the code. Its classes are positive
integers, so the user also has to remember what 1 and 2 stand for.

The user names the annotation column, and gives each class a name. One table
then holds several classifications side by side. The columns follow the AnnData
convention of scanpy and squidpy: a categorical column, with its colours in
`uns[f"{column}_colors"]`.

## Current State

- `USER_CLASS_COLUMN = "user_class"`
  (`src/spatiato/core/object_classification/annotation.py`), and
  `set_user_class_for_rows(...)` accepts positive integer class ids only. The
  same check is in `_validate_categorical_class_column(...)`
  (`src/spatiato/core/object_classification/classifier.py`), in
  `_read_class_categories(...)`
  (`src/spatiato/widgets/object_classification/viewer_styling.py`) and in the
  export bundle's `class_labels_seen`.
- The prediction side is generic already, except in the widget:
  - the confidence column and the colours are derived from the prediction
    column (`prediction_confidence_column(...)`, `f"{column}_colors"`);
  - `uns["classifier_config"]` holds one entry per prediction column;
  - headless `apply_classifier(...)` writes to any `pred_class_column`;
  - the widget always writes `pred_class`.
- Spatial Query annotates existing categorical columns with string or positive
  integer classes. It treats `user_class` apart (positive integers only),
  reserves `user_class`, `pred_class` and `pred_class_confidence` for Object
  Classification, and refuses to annotate the two prediction columns.

## Terminology

- **Annotation column:** the `obs` column the user annotates and the
  classifier learns from, chosen or created by the user. A categorical column
  whose categories are class names.
- **Class:** one category of the annotation column, a name such as "CD8+".
- **Prediction column** and **confidence column:** derived from the annotation
  column. The widget and headless write them; the user does not.

## Data Model

For an annotation column `cd8`:

| | Today | Agreed |
| --- | --- | --- |
| Annotations | `user_class`, positive integers | `cd8`, class names such as "CD8+" and "other" |
| Annotation colours | `user_class_colors` | `cd8_colors` |
| Predictions | `pred_class` | `cd8_pred` |
| Confidence | `pred_class_confidence` | `cd8_pred_confidence` |
| Prediction colours | `pred_class_colors` | `cd8_pred_colors` |
| Config entry | `classifier_config["pred_class"]` | `classifier_config["cd8_pred"]`, which also records `annotation_column` |

- **One name is chosen, the rest is derived.** The user chooses the annotation
  column's name only. The prediction column is `f"{column}_pred"`, and its
  confidence column follows the existing rule,
  `prediction_confidence_column(...)`: `f"{column}_pred_confidence"`. The
  colours are `f"{column}_colors"`, as now. Two classifications therefore never
  share a column.
- **The config entry** stays keyed by prediction column, and also records the
  annotation column it learned from.
- **Classes are names.** A class name is a non-empty string, unique in its
  column. The categories hold the class list, so a class can exist before an
  object has it. An unlabeled row stays missing (`pd.NA`). scikit-learn trains
  on string labels as they are.
- **New names** of columns and classes cannot be empty or start or end with
  whitespace; the widget trims what the user types before it passes it on.
- **An object gets a class the column has.** A class is added to the list
  first, then given to objects; assigning a name the column does not have is
  refused.
- **The prediction column has the annotation column's classes.** Each
  training gives the prediction column exactly the categories the annotation
  column has at that moment, in the same order. Today
  `_update_table_prediction_state(...)` keeps every category the prediction
  column ever had; a removed class would then stay in it for good.
- **Colours.** The annotation column's colours line up with its categories. A
  new class gets the first default colour that no other class of the column
  has. Today a new class gets the default colour of its position; after a
  class is removed, that colour can be one another class already has. A
  prediction takes the colour its class has in the annotation column, so the
  two columns' colours line up one to one.
- **Which columns can be the annotation column:** a categorical column whose
  categories are strings, or that has no categories yet; not the region or
  instance column; and not a prediction column, that is, a column with a
  `classifier_config` entry. Or a new column the user names.
- **No overwriting.** When the prediction column exists without a
  `classifier_config` entry, it is a column of the user's own: training stops
  with a message that names it, instead of writing over it.

## Removing And Renaming A Class

- **Removing a class that no object has** takes it out of the categories and
  its colour out of the colours, without asking.
- **Removing a class that objects have** asks first, for example '12 objects
  have "CD8+". Remove the class and clear their annotations?'. It then clears
  those annotations and removes the class. The user does not have to clear
  each object first.
- **Predictions of a removed class** stay until the next training, as after
  any other change to the annotations: the model is marked stale, only when
  there is a model, and Auto-train replaces them at once. The next training
  takes the class out of the prediction column too, as the prediction column
  gets the annotation column's classes.
- **Renaming a class** renames it in the annotation column and in the
  prediction column; the class keeps its colour, in both. The model is marked
  stale, only when there is a model, because the model in memory, and so its
  export, still has the old name.
- **A name that is in use** is refused. Merging two classes is not renaming;
  it would be a feature of its own.
- Spatial Query shares the classes: a value typed there adds a class to the
  list, and a class removed from the list is no longer one of its values.

## Existing Tables And Bundles

A clean break, without migration:

- Integer class columns are not annotation columns. A `user_class` column of
  an earlier version, with integer classes, is not offered.
- `pred_class` and `pred_class_confidence` of an earlier version stay in the
  table as ordinary columns; nothing writes or reads them again.
- The export bundle moves to schema version 3. A bundle of version 2 is
  refused, as any other version already is.

## Export And Headless

- The bundle records the annotation column, the class names
  (`class_labels_seen`) and their colours.
- `apply_classifier(...)` and the other headless entry points take an
  annotation column, by default the bundle's, and write its derived prediction
  and confidence columns. The caller no longer names the prediction column
  itself, so headless predictions follow the same naming rule as the widget's.
- A prediction takes its class's colour from the target table's annotation
  column; when that column has no colour for the class, from the bundle.

## Spatial Query

- It annotates an annotation column as any column with string classes; the
  `user_class` special case goes.
- It refuses prediction columns, the columns with a `classifier_config` entry,
  in place of the three fixed names.
- Object Classification marks its model stale when its annotation column
  changes, from either widget, as it does now for `user_class`.
- A value typed in Spatial Query gets its colour by the same rule as a class
  added in Object Classification: the first default colour not in use.

## The Widget

Agreed from the mockups of step 3 of the UI cleanup, which also has the rest
of the layout. The annotation parts sit in the "Annotate objects" section:

- **Annotations**, a `SearchableChoiceInput` that lists the annotation columns
  and "Create column…", as Feature Extraction lists the tables and "Create
  table…". "Create column…" shows a "New column name" field. The new column is
  written to the table with its first class, so the widget never writes an
  empty column.
- **A column with integer classes** is not offered. While no column is chosen,
  the status card names the columns it leaves out, for example 'Left out:
  "user_class", whose classes are numbers.'
- **Color by**, under Annotations, offers the annotations, the predictions or
  the confidence of the chosen column, in place of three fixed column names.
- **Classes**, in place of the user-class box: a field that adds a class by
  name, then the class list in the Viewer's rounded list box. Each row shows
  its number, a colour swatch, the class name, how many objects have it, and a
  ×. A click on a row, or its number key (1 to 9), makes that class the active
  class, and the active row is highlighted.
- **Removing and renaming:** the × removes a class, and asks first when
  objects have it. A double-click on a class name renames it in place.
- **Picked object**, a form row with the picked object and its class, for
  example "12 · CD8+", or "Click an object in the viewer" in grey. Under it,
  "Assign (A)" gives the picked object the active class and "Clear (R)" clears
  its class. They were "Add (A)" and "Remove (R)"; "Add" would now read as
  adding a class.
- The widget trains one model at a time, for the chosen annotation column.
  Choosing another column rebinds, as choosing another table does: the model is
  dropped, and nothing is reported stale.

## Order Of The Work

1. Mockups of Object Classification with the new fields (step 3 of the UI
   cleanup). Done.
2. Core: the annotation column and class names, and removing and renaming a
   class. Done:
   - The new functions sit next to `set_user_class_for_rows(...)` in
     `core/object_classification/annotation.py`. The widget keeps the old
     function and the integer `user_class` until step 6, so it keeps working.
   - Renaming changes the annotation column only. The prediction column
     follows in step 3: until the config entry records the annotation column,
     nothing links the two columns.
   - `CLASSIFIER_CONFIG_KEY` moved to `core/object_classification/columns.py`.
     The annotation module needs it to recognise a prediction column, and
     importing it from the classifier module, which imports the annotation
     module, would be an import cycle.
3. Core: the derived prediction columns, with the annotation column's
   classes, string classes and colours by class name
   (`_update_table_prediction_state(...)`,
   `validate_object_classification_table_state(...)`) and the config entry,
   which records the annotation column. Renaming a class also renames it in
   the prediction column. The rule `f"{column}_pred"` goes in `columns.py`.
4. The export bundle, version 3, and the headless entry points.
5. Spatial Query: the special case and the reserved names, and colours of
   typed values by the rule of the annotation columns.
6. The widget, in small steps, with the cleanup items of step 3. It moves to
   the new annotation functions; `set_user_class_for_rows(...)` and
   `USER_CLASS_COLUMN` are then removed.
7. Docs: `docs/development/classifier.md`,
   `docs/development/labels_coloring.md`, the README and the notebooks.

Each step has its own tests and leaves a working widget.

## Non-Goals

- Choosing the colour of a class. Later; the default colours serve until then.
- Several models in memory at once: the widget keeps the model of the chosen
  annotation column only.
- Reading integer classes, or migrating tables and bundles of earlier
  versions.
- Merging two classes.
