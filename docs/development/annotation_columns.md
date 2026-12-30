# Annotation columns: classes, colors and predictions

This document describes the contract between an annotation column, its classes,
their colors, and the predictions a classifier makes from them: which part
follows which, and when. Object Classification, Spatial Query and the headless
API all have to follow it, so that a class or a color never changes without the
user expecting it. It is an internal developer contract, not user
documentation.

Not covered here: how a classifier is trained, applied and exported
([`classifier.md`](classifier.md)), how changes are announced and written
([`table_state.md`](table_state.md)), and how colors reach the Labels layer
([`labels_coloring.md`](labels_coloring.md)).

**Not everything follows the contract yet.** The core functions, the headless
API and Spatial Query do, for any annotation column. In Object Classification,
training, export and the coloring of the labels do too: they are given the
annotation column, whose classes are names or integers. Until the rest of the
widget does:

- the widget still annotates one fixed column, `user_class`, with integer
  classes, and that is the column it gives to training and coloring. Its
  predictions are in `user_class_pred`;
- so a classifier exported by the widget has integer classes. Headless applies
  it to `user_class` only;
- Spatial Query treats three columns by name, next to the prediction columns of
  rule 10 (`_WIDGET_COLUMNS`). `user_class` can only have integer classes and
  cannot be created: with anything else in it, the widget refuses the table.
  `pred_class` and `pred_class_confidence`, the predictions of earlier versions
  of the widget, cannot be annotated or created, although nothing writes them
  any more.

Spatial Query can also annotate a column with integer classes, such as cluster
numbers, which Object Classification cannot (rule 11). The rules about colors
hold for these columns too.

## The parts

The user names one column, here `cd8`. Every other name is derived from it, so
two classifications in one table never share a column.

```text
           the user edits               a classifier writes

rows       obs["cd8"]                   obs["cd8_pred"]
                                        obs["cd8_pred_confidence"]

classes    categories of cd8    ----->  categories of cd8_pred

colors     uns["cd8_colors"]    ----->  uns["cd8_pred_colors"]

                              at training
```

`uns["classifier_config"]["cd8_pred"]` records that `cd8_pred` belongs to
`cd8`.

## The rules

**Classes**

1. A class is a name, and the categories of the column are the list of
   classes. A class can be in the list before any row has it. A row without a
   class is missing (`pd.NA`).
2. A row can only get a class that is in the list. In Spatial Query the user
   types the class; one that is not in the list yet is added at its end first.

**Colors**

3. There is one color per class, in the order of the classes. An edit keeps
   the order of the classes it does not touch. pandas'
   `remove_categories(...)` does not: it sorts them, and the colors then
   belong to the wrong classes.
4. A class keeps its color when it is renamed, and when another class is added
   or removed.
5. A new class gets the first default color that no class has, neither in the
   annotations nor in the predictions. A class that was removed, and that the
   predictions still have, gets its color back when it is added again, unless
   another class has that color by then. The first class of a new column
   follows the same rule: a classifier can have been applied before the table
   has any annotations.

**Predictions**

6. The annotations lead, and the predictions follow. At training, the
   prediction column gets exactly the classes of the annotation column, with
   their colors. The colors it had before are not used.
7. Between trainings, only renaming a class reaches the predictions. The class
   stays the same, so its predictions get the new name too.
8. A prediction whose class is no longer in the prediction column's list loses
   its class and its confidence, on every row of the table.
9. An exported classifier is the exception to rule 6. It predicts only the
   regions it is asked to, so the prediction column keeps the classes it has,
   and gets the classifier's other classes after them. A class keeps the color
   it has in the table. Each class takes the first of these colors that it has:
   1. its color in the annotation column, if the table has that column;
   2. its color in the prediction column, unless another class has it;
   3. its color in the exported classifier, unless another class has it;
   4. the first default color that no class has, neither in the annotations
      nor in the predictions.

   The colors in the exported classifier are those its annotation column had
   when it was trained. So a table without any of its classes looks like the
   one it was trained on.

**Ownership**

10. A prediction column belongs to an annotation column only when its
    `uns["classifier_config"]` entry says so. Any other column of that name is
    the user's own, and is never changed. This also holds when the table does
    not have the annotation column: a classifier can be applied to a new
    sample without annotations. A training checks it right before it writes,
    because the table can have changed since it started.
11. A prediction column cannot be an annotation column, nor can the region or
    instance column, or a column whose classes are not names.

## An example, step by step

The colors are the first three default colors: yellow, cyan and magenta. The
test `test_classes_and_colors_step_by_step` follows the same steps. Next to
it, `test_random_edits_keep_the_contract` checks the rules after each of many
random edits, in Spatial Query too, trainings and applied classifiers; when it
fails, it names the steps. It makes the predictions up.
`test_random_edits_with_classifiers_keep_the_contract` makes the same edits and
checks with real classifiers: the widget's controller trains and exports them,
and the headless API applies the files. Extend both with every new kind of
edit.

| Step | `cd8` | `cd8_pred` | Rule |
| --- | --- | --- | --- |
| Train | CD8+ yellow, other cyan | CD8+ yellow, other cyan | 6 |
| Remove "other" | CD8+ yellow | CD8+ yellow, other cyan | 4, 7 |
| Add "unsure" | CD8+ yellow, unsure magenta | CD8+ yellow, other cyan | 5, 7 |
| Rename "CD8+" to "CD8 T cell" | CD8 T cell yellow, unsure magenta | CD8 T cell yellow, other cyan | 4, 7 |
| Train | CD8 T cell yellow, unsure magenta | CD8 T cell yellow, unsure magenta | 6, 8 |

After "other" is removed, the predictions still show it in cyan until the next
training. That is why "unsure" does not get cyan: the viewer would show two
different classes in one color.

An exported classifier that knows CD8+, CD14+ and NK, applied to one region
only, keeps the colors the table has (rule 9). The test
`test_prediction_classes_from_column_and_classifier_keep_the_color_of_a_removed_class`
has the same example, and `test_train_export_and_apply_to_another_sample`
follows it from training on one sample to applying the file to another.

| Class | `cd8` | `cd8_pred` before | Classifier | `cd8_pred` after | Its color comes from (step of rule 9) |
| --- | --- | --- | --- | --- | --- |
| CD8+ | yellow | yellow | blue | yellow | 1. the annotations |
| unsure, removed from `cd8` | | magenta | | magenta | 2. the predictions |
| CD14+, new | | | red | red | 3. the exported classifier |
| NK, new | | | yellow | cyan | 4. the default colors |

NK cannot have yellow, because CD8+ has it. The first default color that no
class has is cyan.

## What can surprise the user

| Situation | What happens | Why |
| --- | --- | --- |
| A class is removed from the annotations | Its predictions stay until the next training | They are still what the classifier predicted; the model is marked stale |
| A class is renamed to the name of a removed class that the predictions still have | The old predictions of that name are cleared | They would seem to belong to the renamed class |
| The number of stored colors does not match the classes, or one is not a color, for example after an edit in another tool | Every class gets the default color of its position, also those with a valid color | It is unknown which color belonged to which class |
| The column has no stored colors | Every class gets the default color of its position | There is no color to keep |
| A prediction color is changed by hand | It is replaced at the next training. Applying an exported classifier replaces it only when it differs from the annotations, or when another class has it | Rules 6 and 9: change it in the annotations instead |

The two rows about stored colors that do not fit, or are missing, are about
reading a column's colors, also to color the labels, which never changes the
table. When an exported classifier is applied, prediction
colors that do not fit, or are missing, are skipped instead: each class takes
its color in the annotations, or else in the exported classifier, or else the
first default color that no class has (rule 9, without 2).

Default colors that replace stored ones are written with the next edit of the
column. Its result says that the colors changed
(`AnnotationStateChange.palette_changed`), but not why, so the user is not told
yet.

## Where to find it

- Annotation columns: `get_annotation_column_names`,
  `read_annotation_classes`, `count_annotation_classes`,
  `create_annotation_column`, `add_annotation_class`,
  `remove_annotation_class`, `rename_annotation_class`,
  `set_annotation_class_for_rows`, `AnnotationStateChange`,
  `is_prediction_column` (rules 10 and 11), `new_class_color` (rule 5),
  `_annotation_column_problem`, `_remove_class_in_order`,
  `_own_prediction_values` and `_rename_prediction_class` in
  [`src/spatiato/core/object_classification/annotation.py`](../../src/spatiato/core/object_classification/annotation.py).
- Names: `CLASSIFIER_CONFIG_KEY`, `prediction_column` and
  `prediction_confidence_column` in
  [`src/spatiato/core/object_classification/columns.py`](../../src/spatiato/core/object_classification/columns.py).
- Predictions: `prediction_classes_from_annotations` (rule 6),
  `prediction_classes_from_column_and_classifier` (rule 9),
  `write_prediction_state` (rule 8), `validate_classification_columns`,
  `resolve_annotation_column_to_predict` and
  `validate_own_prediction_columns` (rules 10 and 11) in
  [`src/spatiato/core/object_classification/classifier.py`](../../src/spatiato/core/object_classification/classifier.py).
- Classes and colors of a column: `read_classes`, `read_class_values`,
  `resolve_table_categorical_palette` and `next_unused_default_color` in
  [`src/spatiato/core/class_palette.py`](../../src/spatiato/core/class_palette.py).
- Training: `ClassifierController.bind` (the annotation column),
  `_on_worker_returned` (rule 6), `_can_write_predictions` (rule 10) and
  `_get_annotation_class_values` in
  [`src/spatiato/widgets/object_classification/controller.py`](../../src/spatiato/widgets/object_classification/controller.py).
- Coloring the labels: `ViewerStylingController.bind` (the annotation column),
  `color_by_column` and `_get_class_color_lookup` (the stored colors) in
  [`src/spatiato/widgets/object_classification/viewer_styling.py`](../../src/spatiato/widgets/object_classification/viewer_styling.py).
- Spatial Query: `prepare_spatial_annotation`, `apply_spatial_annotation`,
  `_build_annotation_replacement`,
  `get_compatible_spatial_annotation_column_names`,
  `require_compatible_spatial_annotation_column`,
  `is_reserved_for_object_classification`, `_is_classifier_owned` and
  `_WIDGET_COLUMNS` in
  [`src/spatiato/core/spatial_query/annotation.py`](../../src/spatiato/core/spatial_query/annotation.py).
- Tests: over several edits and a write and read, in
  [`tests/object_classification/test_annotation_columns_contract.py`](../../tests/object_classification/test_annotation_columns_contract.py);
  per function, in
  [`tests/object_classification/test_annotation.py`](../../tests/object_classification/test_annotation.py),
  [`tests/object_classification/test_classifier.py`](../../tests/object_classification/test_classifier.py),
  [`tests/test_class_palette.py`](../../tests/test_class_palette.py),
  [`tests/test_viewer_styling.py`](../../tests/test_viewer_styling.py)
  and
  [`tests/test_spatial_query_annotation.py`](../../tests/test_spatial_query_annotation.py).
