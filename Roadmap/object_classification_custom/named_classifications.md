# Named Classifications In Object Classification

Status: data model and widget agreed, with renaming and removing a class. The
widget's layout was agreed from the Object Classification mockups, step 3 of
[`ui/ui_cleanup.md`](../ui/ui_cleanup.md). Steps 1 to 5 of the
[order of the work](#order-of-the-work) are done; step 6, the widget, is
agreed in seven parts, of which parts 1 and 2 are done.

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
  - headless `apply_classifier(...)` writes to any `pred_class_column` (until
    step 4);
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
  column has at that moment, in the same order. Before,
  `_update_table_prediction_state(...)` kept every category the prediction
  column ever had; a removed class would then stay in it for good. A
  prediction outside the prediction scope whose class the annotation column no
  longer has loses its class and its confidence.
- **Clearing the predictions**, when training is not possible, keeps the
  prediction column's classes and colours; it empties the rows of the
  prediction scope only.
- **Colours.** The annotation column's colours line up with its categories. A
  new class gets the first default colour that no class has, neither in the
  annotation column nor in its prediction column, which can still have a
  removed class until the next training. A removed class that the predictions
  still have gets its colour back when it is added again, unless another class
  has that colour by then. Before, a new class got the default colour of its
  position; after a class is removed, that colour can be one another class
  already has. The first class of a new annotation column follows the same
  rule: from step 4, a table can have the predictions of a column before the
  column itself. At training, a prediction takes the colour its class has in
  the annotation column, so the two columns' colours line up one to one. For
  an exported classifier, see "Export And Headless".
- **Which columns can be the annotation column:** a categorical column whose
  categories are strings, or that has no categories yet; not the region or
  instance column; and not a prediction column, that is, a column with a
  `classifier_config` entry. Or a new column the user names.
- **No overwriting.** When the prediction or confidence column exists without
  a `classifier_config` entry that records this annotation column, it is a
  column of the user's own: training stops with a message that names it,
  instead of writing over it. The check is
  `validate_classification_columns(...)`, which the writers call before they
  write.

## Removing And Renaming A Class

- **Removing a class that no object has** takes it out of the categories and
  its colour out of the colours, without asking.
- **Removing a class that objects have** asks first, for example '12 objects
  have "CD8+". Remove the class and clear their annotations?'. It then clears
  those annotations and removes the class. The user does not have to clear
  each object first.
- **Predictions of a removed class** stay until the next training. When
  objects had the class, the model is marked stale, only when there is a
  model, and Auto-train replaces the predictions at once. The next training
  takes the class out of the prediction column too, as the prediction column
  gets the annotation column's classes.
- **Renaming a class** renames it in the annotation column and in the
  prediction column; the class keeps its colour, in both. The model is marked
  stale, only when there is a model, because the model in memory, and so its
  export, still has the old name.
- **Renaming to the name of a removed class** that the predictions still have
  first clears the predictions of that removed class and takes it out of the
  prediction column: they are stale, and the name is now another class's.
  Otherwise the prediction column would have two classes of one name.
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
- A bundle of version 3 with integer classes, exported before the widget had
  class names, is refused from part 4 of step 6 on, with a message to train
  and export again.

## Export And Headless

- The bundle records the annotation column, the class names
  (`class_labels_seen`) and their colours.
- `apply_classifier(...)` and the other headless entry points take an
  annotation column, by default the bundle's, and write its derived prediction
  and confidence columns. The caller no longer names the prediction column
  itself, so headless predictions follow the same naming rule as the widget's.
- **Applying an exported classifier never changes a colour that is already in
  the table.** Each class of the prediction column takes the first of these
  colours that it has:
  1. its colour in the annotation column, as at training;
  2. its colour in the prediction column;
  3. its colour in the bundle;
  4. the first default colour that no class has.

  A colour from 2 or 3 is skipped when another class in the table, in the
  annotations or in the predictions, already has it, so two classes never
  share a colour. Consequences:
  - Without 2, a class that only the predictions have would change colour when
    a classifier that does not know it is applied to another region: a class
    removed from the annotations, or any class of a table without
    annotations. The new class could even get the colour that class had.
  - The table comes before the bundle: a class that is yellow in the table and
    red in the bundle stays yellow. A table without these classes, for example
    of a new sample, gets the colours of the bundle.
  - Only prediction colours that break the rules already are replaced, for
    example after an edit in another tool: one that differs from the class's
    colour in the annotations, or that another class has. When the stored
    colours do not fit the classes, for example because their number differs,
    none of them count, and those classes continue at 3.
  - Training does not change: the predictions get exactly the classes and
    colours of the annotation column.
- **Headless keeps classes.** It predicts only the regions it is asked to, so
  the prediction column keeps the classes it has, and gets the bundle's other
  classes after them. It does not take out a class, as training in the widget
  does: that would clear the predictions of other regions.

## Spatial Query

- It annotates an annotation column as any column with string classes; the
  `user_class` special case goes.
- It refuses prediction columns, the columns with a `classifier_config` entry,
  in place of the three fixed names.
- Object Classification marks its model stale when objects get or lose a class
  of its annotation column, from either widget, as it does now for
  `user_class`.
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
- **The widget never chooses a column itself**, also when the table has only
  one. The list has every categorical column with text values, so also
  `condition` or `leiden`, and a stray click would edit it. When the user
  chooses another table, the chosen column stays if the new table has it too.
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
- **The number keys take over keys of napari.** On a labels layer, napari uses
  1 to 7 for its own tools: 1 erases and 2 paints. The widget therefore uses
  the number keys only while a column with classes is chosen; napari's tools
  stay available as buttons. A test first has to show that the widget's key
  wins: otherwise 2 would start painting over the segmentation.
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
- **Which edits make the model stale**, when there is a model. Before, every
  edit did:

  | Edit | Model | Why |
  | --- | --- | --- |
  | Assign or clear a class, here or in Spatial Query | stale | the training data changed |
  | Remove a class that objects have | stale | the training data changed |
  | Rename a class | stale | the model, and so its export, still has the old name |
  | Add a class | stays | no object has it yet |
  | Remove a class that no object has | stays | the training data is the same |

  `AnnotationStateChange` does not tell these apart: `annotation_changed` is
  also true when only the list of classes changes.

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
   classes, string classes and colours by class name, and the config entry,
   which records the annotation column. Renaming a class also renames it in
   the prediction column. Done:
   - The rules `prediction_column(...)` and `prediction_confidence_column(...)`
     are in `columns.py`.
   - The prediction writer takes the classes and their colours from its
     caller, and works the same for class names and integers. The widget
     keeps training on the integer `user_class` and writing `pred_class` until
     step 6, under the new rules: `pred_class` gets the classes of
     `user_class`, in its order and with its colours, and the widget's entry
     records `user_class` as its annotation column.
   - Headless records no annotation column (`None`) until step 4.
   - The no-overwriting check, `validate_classification_columns(...)`, is
     there; the widget calls it from step 6, and headless has its own version
     from step 4. The legacy `pred_class` of the widget is not checked.
4. The export bundle, version 3, and the headless entry points. Headless
   records the annotation column in its entry, and checks the columns before it
   writes. Done:
   - **Colours of an exported classifier**, in the order of "Export And
     Headless". Done in `prediction_classes_from_column_and_classifier(...)`.
   - **Bundle version 3** has the annotation column and the colour of each
     class. Done. Its classes are names, or, until the widget moves to names in
     step 6, integers.
   - **The headless entry points** take the annotation column, by default the
     bundle's, in place of the name of the prediction column. Done.
     `resolve_annotation_column_to_predict(...)` checks the columns before
     anything is read, calculated or written. It allows a table without the
     annotation column, which `validate_classification_columns(...)` does not.
     Until step 6, a bundle of the widget has integer classes: it applies to
     `user_class` only, and its predictions go to `user_class_pred`, which the
     widget does not show yet.
   - **A test of the whole route, with a real model and class names.** Done:
     train a model on "CD8+", "CD14+" and "NK", export it, read the file and
     apply it to one region of a table with its own annotations and
     predictions, as in the example of
     `docs/development/annotation_columns.md`.
   - **The random edits with a real classifier.** Done: the same edits and
     checks as the test with random edits, but a training fits a model on the
     annotated rows and exports it, and applying reads such a file and calls
     the headless function, on one region or all. The expected predictions come
     from the model itself. The test fits the model and writes its predictions
     with the core functions the widget uses; step 6 replaces that part. The
     test with made-up predictions stays: it is faster, so it tries more
     sequences.
   - **The colour of the first class** follows the rule of
     `add_annotation_class(...)`. Done in `create_annotation_column(...)`.
   - `docs/development/annotation_columns.md` has both rules, and the test
     with random edits checks that applying a classifier never changes a
     colour that is already in the table. Done.
5. Spatial Query. Done, except for the special case of `user_class`:
   - It refuses every prediction column, and every confidence column that goes
     with one, by their `classifier_config` entry (`is_prediction_column(...)`).
   - A typed value that is a new class gets its colour by the rule of
     `add_annotation_class(...)` (`new_class_color(...)`), also as the first
     class of a new column, and also in a column with integer classes.
   - The tests with random edits also annotate in Spatial Query.
   - **The special case of `user_class`, and the reserved names `user_class`,
     `pred_class` and `pred_class_confidence`, stay until step 6.** The widget
     still needs integers in `user_class`: it would refuse the table when
     Spatial Query could write names there. They are now in one place,
     `_WIDGET_COLUMNS` in `core/spatial_query/annotation.py`.
6. The widget, with the cleanup items of step 3 of the UI cleanup, in seven
   parts. The fixed names and the integers run through annotating, training,
   colouring and the widget at once. What can move first does, so that the
   switch itself, part 3, stays as small as possible. Parts 2, 3, 5 and 6 are
   reviewed with renders.

   | Part | What changes | What the user sees |
   | --- | --- | --- |
   | 1. Training and colouring | Both take the annotation column, and handle names and integers | Predictions in `user_class_pred` |
   | 2. Class list | A component of its own, not yet in the widget | Nothing |
   | 3. The switch | The chosen column and class names | Named columns and class names |
   | 4. Old code | The fixed names and the integers go | Spatial Query treats `user_class` as any column |
   | 5. Layout | Three sections and the other layout items | The agreed mockup, with the old cards |
   | 6. Status card | One card in place of five | The agreed card states |
   | 7. Replaced colours | The core reports why colours changed | A message when stored colours were replaced |

   1. **Training and colouring.** Done. The classifier controller and the viewer
      styling get the annotation column when they bind. The widget still
      passes `user_class`, with integers. Recolouring one object after a click
      still takes an integer class; names come there with part 3.
      - The predictions go to the derived columns, `user_class_pred` and
        `user_class_pred_confidence`, as headless already writes them. Nothing
        writes `pred_class` any more. As in headless, prediction columns of
        the user's own are not overwritten.
      - The predictions are coloured by their stored colours. Before,
        `_read_prediction_class_color_lookup(...)` worked the colours out
        again from the class number and ignored the stored ones, against
        `docs/development/annotation_columns.md`.
      - **The random edits with a real classifier, through the widget's
        controller:** in the test of step 4, a training then goes through the
        controller, with its worker and its export, instead of a model that
        the test fits itself. It comes with this part, so that it protects the
        switch.
   2. **Class list.** Done. The list of "The Widget", with its own tests: adding
      a class, the active class, counts, renaming in place and the ×. The list
      only asks for a change. Changing the table, and the question before a
      class that objects have is removed, come with part 3.
   3. **The switch.** The Annotations field with "Create column…", the class
      list, Color by, the Picked object row, "Assign (A)" and "Clear (R)".
      - The widget moves to the new annotation functions, and calls
        `validate_classification_columns(...)` when it binds and before it
        writes.
      - It follows what Spatial Query changes in the chosen column.
      - **A test of the whole route in the widget, with a real model and class
        names:** train, remove and rename a class, and train again, with the
        rules of `docs/development/annotation_columns.md` checked after each
        step.
   4. **Old code.** Removed: `set_user_class_for_rows(...)`,
      `USER_CLASS_COLUMN`, `PRED_CLASS_COLUMN`,
      `validate_object_classification_table_state(...)`, Spatial Query's
      special case of `user_class` and its reserved names (`_WIDGET_COLUMNS`),
      and the integer classes in headless and in the export bundle.
   5. **Layout.** The sections "Annotate objects", "Classify objects" and
      "Table state", the shorter scope names, the "Register feature matrix"
      row only when it is needed, and texts in the empty fields.
   6. **Status card.** One card, with the states of the UI cleanup, and no
      stale model before there is a model.
   7. **A message when stored colours are replaced.** When the stored colours
      do not fit the classes, for example after an edit in another tool, every
      class gets a default colour, also those whose colour was valid: it is
      unknown which colour belonged to which class. The widget tells the user
      so. `AnnotationStateChange` says that the colours changed, but not yet
      why, so the core has to report the reason.
7. Docs: `docs/development/classifier.md`,
   `docs/development/labels_coloring.md`, the README and the notebooks.
   `docs/development/annotation_columns.md` has the contract between an
   annotation column, its classes, colours and predictions. It was written
   before step 4, because steps 4 to 6 build on it. It starts with a list of
   what does not follow the contract yet: each step takes out what it solves.

Each step has its own tests and leaves a working widget.

## Non-Goals

- Choosing the colour of a class. Later; the default colours serve until then.
- Several models in memory at once: the widget keeps the model of the chosen
  annotation column only.
- Reading integer classes, or migrating tables and bundles of earlier
  versions.
- Merging two classes.
