# Named Classifications In Object Classification

Status: data model agreed, with renaming and removing a class. The widget's
layout follows from the Object Classification mockups, step 3 of
[`ui/ui_cleanup.md`](../ui/ui_cleanup.md).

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
- **The prediction column has the annotation column's classes.** Each
  training gives the prediction column exactly the categories the annotation
  column has at that moment, in the same order. Today
  `_update_table_prediction_state(...)` keeps every category the prediction
  column ever had; a removed class would then stay in it for good.
- **Colours.** The annotation column's colours line up with its categories. A
  new class gets the next default colour, as now, and as Spatial Query does
  for its columns. A prediction takes the colour its class has in the
  annotation column, so the two columns' colours line up one to one.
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

## The Widget

The layout follows from the mockups of step 3 of the UI cleanup. What changes:

- A field for the annotation column, a `SearchableChoiceInput` with "Create
  column…", as Feature Extraction offers "Create table…".
- A class list in place of the user-class box: per class a colour swatch, its
  name and how many objects have it; a field that adds a class by name; a
  click on a row makes it the active class. A assigns the active class to the
  picked object, and R clears it. A class can be removed and renamed from the
  list.
- Color by offers the annotations, the predictions or the confidence of the
  chosen column, in place of three fixed column names.
- The widget trains one model at a time, for the chosen annotation column.
  Choosing another column rebinds, as choosing another table does: the model is
  dropped, and nothing is reported stale.

To settle with the mockups:

- the name of the annotation column field;
- how the widget says that it leaves out a column with integer classes, such
  as the `user_class` of an earlier version;
- whether "Create column…" writes the new column at once, or with its first
  class;
- whether the number keys pick a class;
- how a class is removed and renamed in the list.

## Order Of The Work

1. Mockups of Object Classification with the new fields (step 3 of the UI
   cleanup).
2. Core: the annotation column and class names
   (`set_user_class_for_rows(...)` and its validation), and removing and
   renaming a class.
3. Core: the derived prediction columns, with the annotation column's
   classes, string classes and colours by class name
   (`_update_table_prediction_state(...)`,
   `validate_object_classification_table_state(...)`) and the config entry.
4. The export bundle, version 3, and the headless entry points.
5. Spatial Query: the special case and the reserved names.
6. The widget, in small steps, with the cleanup items of step 3.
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
