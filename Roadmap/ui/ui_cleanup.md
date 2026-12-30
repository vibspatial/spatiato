# UI Cleanup Of The Analysis Widgets

## Motivation

The Viewer widget has had a UI pass: napari blue accent, grouped sections,
muted form labels, compact layer rows with an active-row highlight, the
"Not in viewer … Load" row, the Overlay | Stack segmented control and a thin
combo-box chevron. The four other dock widgets did not get this pass:

- Feature Extraction
- Image Histogram
- Object Classification
- Annotation (Shapes Annotation and Spatial Query)

Next to the Viewer they look unfinished. They are not yet good enough to show
to customers. This document records what a review of the four widgets found,
the rules the cleanup follows, and the order of the work.

The review rendered each widget on macOS in napari's dark theme, at the dock
width, with the blobs dataset, once in its first state and once with its main
choices made.

## Goals

- Give the four widgets the look and behavior of the Viewer widget.
- Make the main action of each widget obvious.
- Show amber and red only for real problems, not for the next step.
- Make long forms readable through sections.
- Keep behavior: the cleanup changes presentation, wording and layout, not
  what the widgets do.

## Non-Goals

- New features or new controls beyond what the cleanup needs.
- Changes to workers or `spatiato.core`. A controller changes only where it
  chooses the kind of a status message (rule 2).
- A light theme.
- Changes to the Viewer widget, other than shared parts that change for all
  widgets (for example a status-card tone).

## Rules

These rules apply to every widget in the cleanup:

1. **One main action per widget.** Calculate, Train classifier, Apply
   annotation and Show histogram use `MAIN_ACTION_BUTTON_STYLESHEET`: filled
   napari blue when enabled, and like any other disabled action when not, so
   the fill also says the action can run. Other actions stay outlined
   (`ACTION_BUTTON_STYLESHEET`), Write table state and Reload table state
   too: a flat, muted style makes an enabled button look like a disabled one,
   and an enabled Write table state is how the widget shows unsaved table
   changes.
2. **Amber and red mean a problem.** A message that tells the user what to do
   next ("choose a labels element", "annotate at least 2 objects") is an
   `info` card, not a `warning` card. The kind follows the reason, not the
   card title: "Annotation column not ready" is `info` while the new column
   name is still empty, and `warning` when the name is a table linkage
   column. The code that knows the reason marks it as a next step; the card
   builder does not guess from the text.
3. **One status card per area.** A widget does not stack several cards. The
   most important message comes first; details go in the tooltip.
4. **Sentence case** for buttons, form labels and section headings: "Train
   classifier", "Coordinate system", "Histogram settings". Card titles are
   uppercased by the card style, so their case shows only if the capitals go
   (see Open Questions).
5. **Forms fill the width.** A `QFormLayout` uses `AllNonFixedFieldsGrow`. On
   macOS, `FieldsStayAtSizeHint` centers the form and leaves the fields
   narrow. The exception is the Histogram settings form: its fields share one
   fixed width on purpose (`_set_compact_setting_control`), so it keeps
   `FieldsStayAtSizeHint`.
6. **Long forms have sections.** A section starts with a heading
   (`create_section_heading` in `common/labels.py`): a semibold title in the
   text colour, at the size of the form labels, on a line across the form.
   The title stands above the muted, regular form labels, and the line marks
   where the section starts. Each way of grouping has one job: a card holds a
   repeated object, such as a histogram; a bar opens and closes a list, as the
   Viewer's sections do; a heading on a line divides a form. The Viewer's
   small muted label, as "Channels", heads a part of a card only: on a page
   without cards it looks weaker than the labels below it.
7. **A placeholder is a hint, never a value.** A field with a default has the
   default as its text. A placeholder that looks like a value, followed by a
   "must not be empty" warning, is a trap.
8. **Empty states say what to do**, instead of showing an empty control (an
   empty combo box, empty plot axes).
9. **Shared parts live in `spatiato.widgets.common`.** A style or widget that
   a second widget starts to use moves there, as the package docstring says.
   For example, the Viewer's "Not in viewer … Load" row (`_LoadLayerRow`)
   lives in `common/layer_row.py`, as the Histogram uses it too, while the
   Viewer's empty-state label style (`EMPTY_STATE_STYLESHEET`), which only the
   Viewer uses, stays in `viewer/styles.py`.
10. **A list that can be long is searchable.** A choice among names that can
    be many, such as coordinate systems, is a `SearchableChoiceInput` (in
    `common/inputs.py`), not a combo box: a field with a combo box's chevron
    that lists every choice on entry and narrows the list as the user types.
11. **Several choices are added from a search field**, not checked in a list
    of checkboxes, as the Viewer adds coloured layers. The field offers the
    names not added yet. After a pick its list stays closed, as the Viewer's
    does, so that it does not cover the row just added; typing or a click in
    the field opens it again. Under it, a
    header counts the added names ("2 of 3 channels"), with "Add all" while
    some names are left and "Remove all" while the list has rows; one row per
    added name, with a ×, in the order of the data, not of the picks. The rows
    sit in the Viewer's rounded list box, which shows at most 8 rows and then
    scrolls. The field is shared, in `spatiato.widgets.common`; the Viewer's
    own list of coloured layers keeps its rows, which have an eye, Fill and a
    click that activates the layer.

## Findings In All Four Widgets

### Amber on first open

Feature Extraction shows an amber "Choose coordinate systems" card before the
user has done anything. Annotation shows two amber cards on first open
("Invalid shapes name", "Saved shapes required"). Object Classification shows
an amber "Classifier preparation" card of eight lines when the only thing
missing is labeled samples. The widgets look broken on first open.

### Too many status cards

Object Classification shows three cards at once: `classifier_feedback`
("Classifier preparation"), `selection_status` ("Selection") and
`warning_status` ("Classifier warning"), in
`src/spatiato/widgets/object_classification/widget.py`. Together they are a
wall of colored text.

Cards also sit in a different place in each widget: under the load button in
the Viewer, near the top in Feature Extraction, between the form rows in
Annotation, at the bottom in Object Classification and in each card in the
Histogram.

### No main action

Every action button uses `ACTION_BUTTON_STYLESHEET` from
`src/spatiato/widgets/common/stylesheets.py`, so Calculate, Train and Apply
look like Reload. The only filled style, `PRIMARY_BUTTON_STYLESHEET`, is green
and is used in dialogs only. The cleanup needs a filled napari-blue style for
the main action, built on `WIDGET_ACCENT_COLOR`.

### Mixed capitalization

Title Case:

- "Train Classifier", "Export Classifier", "Register Feature Matrix" in
  `object_classification/widget.py`
- "Apply Annotation" in `spatial_query/widget.py`
- "Write Table State", "Reload Table State" in `persistence/controls.py`
- "Histogram Settings" in `histogram/widget.py`
- "Intensity Features", "Morphology Features" in
  `feature_extraction/widget.py`
- the form label "Coordinate System" in `annotation/widget.py`, where every
  other widget says "Coordinate system"

Sentence case: "Create layer", "Save shapes", "Load SpatialData", "Load",
"Remove all".

Status-card titles such as "Choose Coordinate Systems" are Title Case in the
`status_card.py` modules, but the card style renders them in capitals, so the
user does not see their case.

### Long forms without sections

Object Classification is one form of nine rows, followed by buttons. Annotation
puts two tools in one column without a boundary.

### Long coordinate system lists

A SpatialData object can have many coordinate systems, for example one per
sample. The coordinate system was a combo box in the Viewer, Annotation,
Object Classification and each Histogram card, which then opens a long list
that cannot be searched. Feature Extraction shows one checkbox per coordinate
system, and that list grows the same way.

### A page that narrows when it scrolls

Each widget, the Viewer too, is a page in a scroll area whose vertical scroll
bar shows only when the page is taller than the dock. With napari's style
sheet, that scroll bar takes room beside the page, so the page became narrower
the moment the scroll bar appeared, and every card, button and plot reflowed.
In the Histogram, opening "Histogram settings" made the page scroll, and the
plot looked narrower and taller, with fewer intensity labels.

## Findings Per Widget

### Annotation

- **Narrow, centered forms.** Three forms set `FieldsStayAtSizeHint`: the
  selector form in `annotation/widget.py`, the form in
  `shapes_annotation/widget.py` and the form in `spatial_query/widget.py`. On
  macOS the form is then centered and its fields stay narrow, so the labels
  column does not line up with the other widgets and "Choose a labels element"
  is elided.
- **Two tools, no boundary.** Shapes annotation and Spatial query follow each
  other without a heading. A "Shapes" and a "Spatial query" section would show
  where one ends.
- **Fields that do not line up.** The selector form, the Shapes form and the
  Spatial query form each make their label column as wide as their own widest
  label, so their fields start at three different x. The Spatial query fields
  also move when "Target mode" swaps "New column name" for the shorter
  "Existing column".
- **Empty Table field.** Before a labels element is chosen, the Table field is
  empty, without a placeholder.
- **"Target mode".** The Shapes field lists "Create shapes…" with the shapes
  elements, and Feature Extraction lists "Create table…" with the tables. Spatial
  query instead asks for a "Target mode" (New column or Existing column) in a
  row of its own, and then shows one of two rows.
- **Placeholders that look like values.** The shapes name field shows
  `_DEFAULT_NEW_SHAPES_NAME` ("new_shapes") as its placeholder, and the widget
  then warns "Shapes element name must not be empty". The new column field
  shows `_PREFERRED_ANNOTATION_COLUMN_NAME` ("spatial_annotation") as its
  placeholder, and the widget then warns "Enter a new annotation column name".
  Filling in the default as text removes both warnings.
- **Many disabled buttons** on first open: Create layer, Create holes, Save
  shapes, Reload shapes, Apply annotation, Write table state, Reload table
  state.

### Object Classification

- **Three status cards**, see above. One card for the classifier, with the
  selection message folded in.
- **The user-class editor is a box in a box.** `class_editor` has its own
  border and radius (`_CLASS_EDITOR_STYLESHEET`) around the class spin box and
  the Add (A) / Remove (R) buttons, inside the form. It reads better as a plain
  row.
- **"Feature metadata" row.** A form row holds only the "Register feature
  matrix" button, which is disabled most of the time.
- **Sections:** Data (coordinate system, labels element, table, feature
  matrix), Annotate (user class, color by), Classifier (training scope,
  prediction scope, auto-train, train, export), Table state.
- **Main action:** "Train classifier".
- **Empty table combo.** Before a labels element is chosen, the Table and
  Feature matrix combos are empty, without a placeholder.
- **Stale model before any model.** Choosing a labels element marks the
  classifier stale with the reason "the labels element selection changed"
  (`classifier_dirty_reason` in `object_classification/widget.py`), so the
  amber "model is stale because the labels element selection changed" shows
  before a model was ever trained. Without a model, the card should say what
  to do next instead.

### Feature Extraction

- **Group boxes with notched titles.** The coordinate-system card
  (`_create_triplet_card_widgets`) and the two feature groups
  (`_create_feature_group`) are `QGroupBox`es with the title cut into the top
  border. No other widget uses this; it looks dated next to the Viewer's
  sections and cards.
- **Checkboxes for every choice of several.** Coordinate systems, channels and
  features are checkboxes. 7 intensity and 12 morphology features in one
  column take about 860 px. A dataset of 60 samples gives 60 coordinate
  system checkboxes, and the channels of a 40-plex image sit in a box three
  rows high that scrolls.
- **Combo boxes.** Labels, Image and Table are combo boxes that cannot be
  searched (rule 10).
- **One card per coordinate system.** Each checked coordinate system adds a
  group box with its Labels and Image. With 60 samples checked, the page is
  16,219 px tall, and Calculate is at its bottom.
- **Nothing filled in.** A card does not fill in its labels element or its
  image, also when there is only one, so 60 samples take 60 labels choices
  and 60 image choices.
- **A status card that lists every sample.** "Batch incomplete" gives one
  line per unfinished sample: 58 lines with 60 samples.
- **Repeated message.** The amber `intensity_features_hint` inside the
  intensity group ("Intensity features are selected, so choose an image …")
  repeats the "Batch incomplete" card at the top.
- **Empty table combo** on first open, without a placeholder.
- **Two green cards when ready.** Once the batch can run, the selection card
  ("Batch ready") and the controller feedback card ("Feature extraction
  ready") are both green and say the same thing.
- **Main action:** "Calculate".

### Image Histogram

- **A lone "Add" button.** A small "Add" button, left aligned, above a dashed
  "No histograms" box. A full-width "Add histogram" button, or the action
  inside the empty state, says what it adds.
- **Card without a title.** Each card's first row holds only the trash
  button (`remove_button`), and the rest of the row is empty. A title such as
  "blobs_image · 0", with the remove button on the same row, uses the row and
  tells cards apart.
- **Empty axes before calculating.** `_HistogramPlotWidget` shows axes with
  ticks 0.2–0.8 before there is a histogram. A "Not calculated yet" state looks
  finished.
- **"Load in viewer" with a color swatch** differs from the Viewer's
  "Not in viewer … Load" row (`_LoadLayerRow` in `common/layer_row.py`).
- **Repeated card text.** "Histogram calculated" is both the card title and
  its first line.
- **A bins box unlike the fields around it.** The Bins spin box in the
  settings form had − / + buttons at its ends, with the number centered
  between them, while the fields below it are plain text fields. A step of one
  bin is of no use at 256 bins. The settings fields also had three widths
  (Scale 150, Bins 96, the others 112), so their right edges did not line up.
- **Awkward zoom and pan.** The plot used pyqtgraph's defaults. The wheel
  zoomed both axes around the cursor, so the bars lifted off their base, and a
  drag also panned up and down. The plot caught every scroll, so the panel
  stopped scrolling when the cursor passed over a plot. Nothing kept the view
  on the data, and the only way back to the whole histogram was to click "Show
  histogram" again.
- **A plot that looked unfinished.** The plot sat in a square box of its own,
  in a grey that matched nothing else in the widget. Its 256 see-through bars
  showed seams between them. The
  contrast limits were a green block over the bars, green being the colour of
  success elsewhere. The axes had rotated titles, labels such as 1e6, a grid in
  both directions, and a log count axis that ended at the decade above the data.
- **Contrast lines that left the plot.** A contrast line could be dragged past
  the ends of the histogram. Dragged past the left edge of the plot, the lower
  limit went below zero, also for unsigned integer data: the line left the
  view, napari widened the layer's contrast range to follow it, and resetting
  the zoom did not bring the line back.
- **Main action:** "Show histogram". "Sync contrast limits" stays secondary.

## Plan

Each step is one change that can be reviewed on its own, with before/after
renders on macOS.

1. **Shared pass.** Done.
   - Forms fill the width: `AllNonFixedFieldsGrow` in the Annotation, Shapes
     annotation and Spatial query forms.
   - Sentence case for buttons, form labels and group titles.
   - `MAIN_ACTION_BUTTON_STYLESHEET` in `common/stylesheets.py`, on the main
     action of each widget. `CALCULATE_BUTTON_STYLESHEET` is gone.
   - Next-step messages become `info` cards, chosen per reason in each
     widget.
   - The coordinate system is a `SearchableChoiceInput` (rule 10) in the
     Viewer, Annotation, Object Classification and each Histogram card.
   - Each page keeps one width whether or not it scrolls:
     `reserve_scroll_bar_space` (in `common/scroll_area.py`) keeps the scroll
     bar's width free beside the page while the scroll bar is hidden, in the
     four widgets and the Viewer. A scroll bar that floats over the page, as
     on macOS without napari's style sheet, takes no room, and nothing is kept
     free.
2. **Annotation.** Sections; defaults filled in as text; fields that line up;
   one "Column" field. Done so far:
   - "Draw shapes" and "Annotate objects in shapes" section headings (rule
     6). The coordinate system sits above both, as both tools use it; the
     "Draw shapes" section starts with the Shapes field. A first version used
     the Viewer's small muted subsection label, which looked weaker than the
     form labels below it and did not mark where a section starts.
   - The headings say what each tool does, not the method's name ("Spatial
     query") or the widget's own name ("Shapes annotation"). The cards and
     messages follow them: "Ready to Annotate", "Annotating Objects",
     "Annotation Finished", "Annotation Failed", and the table-busy reason
     other widgets show names "Annotation", as Feature Extraction's names
     itself. The code keeps its names (`SpatialQuery`, `ShapesAnnotation`).
   - The shapes name and the new column name hold a free name as text:
     "new_shapes", or "new_shapes_1" when an element has that name, and
     "spatial_annotation", or "spatial_annotation_1" when the table has that
     column. A suggested name follows the SpatialData object and the table; a
     name the user typed or cleared stays. "Create layer" is enabled on first
     open, without the amber "Invalid shapes name" card. The placeholders are
     hints ("Enter a shapes name", "Enter a column name"), and an emptied
     shapes name is an `info` card. When the table's "spatial_annotation"
     column cannot be used, the suggested name is "spatial_annotation_1", and
     why that column cannot be used shows only once the name is cleared.
   - The labels of the three forms share one width, that of the widest label,
     also of a hidden row (`align_form_label_widths` in `common/labels.py`).
     The labels are measured again when the font changes. The fields start at
     one x and stay there when "Target mode" changes.
   - The empty Table field says why it is empty: "Choose labels first", or "No
     table annotates these labels".

   Still to do: one "Column" field that lists the columns and "Create
   column…", in place of the "Target mode" and "Existing column" rows. A table
   column can have any name, also "Create column…", so the field must not tell
   the create choice apart by its text. Left as they are for now: the shapes
   buttons that stay disabled until there is a layer; hiding them until they
   apply is a choice about the workflow.
3. **Object Classification.** One status card; a class list in place of the
   user-class box; sections; placeholders on the empty combos; no stale-model
   warning before a model exists. Agreed from before/after mockups at first
   open, with labels chosen, with a new annotation column, with too few
   annotations, ready to train, trained, stale, and for each feature matrix
   problem:
   - Done together with
     [named classifications](../object_classification_custom/named_classifications.md):
     the user names the annotation column and its classes, so one table holds
     several classifiers. That brings a field for the annotation column, the
     class list, and Color by for the chosen column; that document describes
     them, and has the order of the work, in seven parts (its step 6). It
     changes `spatiato.core`, the controllers and what the widget does, an
     exception to the non-goals, agreed because the same form changes either
     way.
   - The coordinate system, labels element and table, which both sections
     use, sit at the top without a heading, as in Annotation and Feature
     Extraction. Then three section headings (rule 6): "Annotate objects"
     (Annotations, Color by, Classes, Picked object, then "Assign (A)" and
     "Clear (R)"), "Classify objects" (Feature matrix, "Register feature
     matrix" when it shows, Training scope, Prediction scope, Auto-train) and
     "Table state" (Write table state and Reload table state). The feature
     matrix is in "Classify objects" because only training and predicting use
     it: annotating needs none. The form labels of all sections have one width
     (`align_form_label_widths`).
   - Write table state and Reload table state have a section of their own,
     because they save and reload the annotations as much as the predictions:
     a user who only annotates needs them too. Their feedback card, today
     "Persistence Updated", sits in that section, under the buttons. Annotation
     keeps its buttons under "Annotate objects in shapes", the one section
     there that writes the table; "Draw shapes" has Save shapes and Reload
     shapes.
   - One status card, just above "Train classifier" and "Export classifier",
     as in Annotation (rule 3). It replaces the five cards of today:
     Classifier Preparation, Selection, the annotation feedback, the
     classifier feedback and the warning card. The counts, scopes and features
     of the Classifier Preparation card go in its tooltip. A row of "Picked
     object", such as "12 · CD8+", takes the place of the Selection card.
   - The card in the main states. It shows the first state that applies, in
     the order of the page, so a table without a feature matrix first leads
     the user through annotating, which needs none:

     | State | Title | Kind |
     | --- | --- | --- |
     | No labels element chosen | Choose Labels | `info` |
     | No annotation column chosen | Choose a Column | `info` |
     | A new column without classes | Add Classes | `info` |
     | Fewer than 2 annotated objects, or objects in fewer than 2 classes | Annotate Objects | `info` |
     | The table has no feature matrix | Calculate Features | `info` |
     | A matrix without metadata | Register Feature Matrix | `info` |
     | Metadata that does not match the matrix | Feature Matrix Unusable | `warning` |
     | Enough annotations to train | Ready to Train | `success` |
     | Trained | Classifier Trained | `success` |
     | The class of an object changed, or a class was renamed, after training | Classifier Stale | `warning` |

     "Annotate Objects" says "Annotate at least 2 objects, in at least 2
     classes." A table without a feature matrix is a next step: 'Table
     "table" has no feature matrix. Calculate one in Feature Extraction.'
     Today it is an amber "Feature Metadata Warning".
   - Empty fields say why they are empty (rule 8): Table "Choose labels
     first"; Feature matrix "Choose a table first", or "No feature matrix in
     this table"; Annotations "Choose a table first", then "Choose or create a
     column"; Classes "Choose a column first".
   - The scopes read "Whole table" and "Selected labels", in place of "All
     eligible annotated rows in table", "All eligible rows in table" and
     "Selected labels element only", which are cut at 20 pt. Their tooltips
     say what each scope takes in.
   - The "Register feature matrix" row shows only when the chosen feature
     matrix has no metadata, the one state its button can fix. A matrix with
     metadata has no row, also when that metadata does not match the matrix:
     the widget does not overwrite metadata that is already there. Messages
     about metadata then no longer mention the button. The button spans the
     "Classify objects" form, under Feature matrix: in the field column its
     text is cut at 20 pt.
   - A matrix without metadata is a next step, an `info` card (rule 2): one
     click on "Register feature matrix" fixes it. The controller marks it as
     a next step. Metadata that does not match the matrix, a matrix that
     cannot be used and a matrix gone from `.obsm` stay `warning`.
   - At 20 pt a `CompactComboBox` is at least 250 px wide, wider than the
     field column (226 px). A form whose fields are all such combo boxes then
     lays its fields over its labels: in a first mockup, where "Classify
     objects" had only the two scopes, "Training scope" showed as "T". With
     Feature matrix in that form, the combo boxes are only narrowed, but any
     form of combo boxes only would hit it, so `CompactComboBox` gets a lower
     minimum.
4. **Feature Extraction.** Done. Agreed from before/after mockups at first
   open, with two samples and with 60 samples:
   - Labels, Image and Table become `SearchableChoiceInput`s (rule 10). "No
     image" and "Create table..." stay text choices: element names have no
     spaces, so no element has either name.
   - Coordinate systems, channels, intensity features and morphology features
     are added from search fields (rule 11), in place of checkboxes.
   - The list of coordinate systems sits above the card. Each row shows the
     coordinate system, then its labels element and image in grey, or
     "Choose a labels element" in blue while it has none (a next step,
     rule 2). The header reads "60 of 60 coordinate systems · 3 to
     complete". Users have up to 60 samples, so a compact overview at the top
     matters more than not repeating the names in the card.
   - One card, in the Viewer's style, for the chosen row. A click on a row
     selects it, with the highlight of the active layer row, and the card
     below shows its Labels and Image. A coordinate system just added is
     selected; removing the selected row selects the next one. The page keeps
     its height whatever the number of samples: 1,276 px with 60 samples in
     the mockup. One collapsible card per coordinate system was turned down:
     3,317 px with 60 samples, the Features section about 2,400 px down, and
     the collapsed cards repeat the list above them.
   - A card fills in its labels element when it is the only one in its
     coordinate system that no other card uses, and its image when it is the
     only one that fits that labels element. A choice the user made stays.
     This changes what the widget does, an exception to the goals, agreed
     because 60 samples would otherwise take 120 choices.
   - One status card, just above Calculate, as in Annotation. It names at
     most about five samples, then "and N more", instead of one line per
     sample. One green card when the batch is ready.
   - "Features" (channels and both feature lists) and "Output" (table and
     feature matrix key) section headings (rule 6), with the form labels of
     all sections at one width (`align_form_label_widths`).
   - The amber note inside the intensity group goes: the status card says the
     same (rule 3). Empty fields say why they are empty: "Choose an image
     first" in Channels, "Add a coordinate system first" in Table.

   Order of the work, each step reviewed with renders:
   1. The shared search-and-add field (rule 11), with its own tests.
   2. Labels, Image and Table.
   3. Coordinate systems: the list, the card of the chosen row, filling in
      the card, and the shorter status card.
   4. Channels, keeping the memory of the chosen channels across images.
   5. Intensity and morphology features.
   6. Section headings, the status card above Calculate, aligned labels.

   `docs/development/feature_extraction.md` gets the rules for filling in a
   card.

   Added along the way:
   - "Table Busy", a blue card, while another job writes the table and nothing
     else keeps Calculate off. During its own calculation, the card says what
     that calculation does.
   - The amber note under the channels goes too. An image whose channel names
     the list cannot use is a problem only for intensity features: then the
     status card names its sample ("global: channel names do not match"), and
     the tooltip of Calculate names the images and says why. When every image
     has duplicate channel names, the empty Channels field says "Duplicate
     channel names".
   - A click on a row's × or on "Add all" or "Remove all" no longer moves the
     focus. Before, removing the last row hid the list with the focus in it,
     and Qt moved the focus on as if Tab were pressed, which opened the list
     of the next field.

   Still open:
   - After a calculation, the card keeps the title "Batch Ready" above 'Wrote
     "features" into table "table"'.
   - The controller still marks its next-step messages as warnings. The status
     card catches those cases before the controller's message shows.
   - At 20 pt, the hints in the narrow fields are cut: "Choose an imag…", "Add
     a coordinat…".
5. **Image Histogram.** Card title row; empty plot state; the "Not in viewer
   … Load" row; one-line card text. Done so far:
   - A full-width "Add histogram" button with a plus icon, above the cards.
   - The image and channel fields are `SearchableChoiceInput`s, as the
     coordinate system field.
   - The bins box is a plain number field without − / + buttons, and every
     field in the settings form has the same width.
   - Zoom and pan move the intensity axis only, and the count axis fits the
     bins in view, from their base. Panning stays on the histogram, widened to
     reach the contrast limits, and zooming in stops at 10 bins. The mouse does
     nothing on an empty plot.
   - A plain scroll scrolls the panel, and "Use ⌘ + scroll to zoom" shows over
     the plot for a moment. ⌘-scroll or a trackpad pinch zooms; a drag, or a
     sideways or Shift-scroll, pans.
   - Double-clicking the plot, or the "Reset zoom" button that shows while
     zoomed in, brings back the whole histogram.
   - The histogram is one filled step curve in the channel's colour: the
     loaded layer's colour, else the colour of the swatch in the "Not in viewer"
     row. A gray colormap gives white; a colormap of many colours, such as
     viridis, has no single colour and gets the default blue. Bright colours
     get a lighter fill than dark ones, so that both look about as strong.
   - The plot, with its caption and axes, is a dark rounded panel inset in the
     card, so that the histogram stands apart from the controls around it. The
     panel has the colour of the surface between the cards and the cards' border
     and radius.
   - The contrast limits are two thin lines, without handles: they thicken on
     hover, under a sideways-arrow cursor. Outside them, where the image shows
     intensities clipped, the curve fades into the panel; the background does
     not change.
   - The contrast lines stop at the ends of the histogram, so a drag sets no
     limits outside the intensities the histogram covers. Limits set outside
     the histogram in napari stay where they are, with their lines, and can be
     dragged back in. A new histogram of another intensity range moves where
     the lines stop.
   - A caption at the top of the panel names the count axis ("Count, log
     scale"), in place of the rotated axis titles, and "Reset zoom" sits at the
     right of that row. Tick labels are short (5k, 100k) and a little smaller
     than the panel font. The intensity axis has one label at most every 40
     pixels, at a step of 1, 2 or 5 times a power of ten: enough labels to read
     (0, 2k, 4k … on a narrow dock), with room between even the widest ones. The
     log count axis labels every decade for up to eight decades, and every
     second or third decade beyond. The grid is horizontal only, and on a log
     scale the count axis ends just above the highest visible count.
   - A channel that is not loaded shows the Viewer's "Not in viewer … Load"
     row (`_LoadLayerRow`), with the colour it will load in just before "Load",
     in place of a "Load in viewer" button. Unlike the Viewer's, this row has no
     empty slot for the eye button: in the narrow field column of the form the
     slot looked like a gap, and left so little room that the text was cut to
     "Not in …". Without it, "Not in viewer" starts at the left edge of the
     field and fits in full at the minimum dock width. Where the row is still
     too narrow, at a large font size, the text ends in "…" rather than making
     the card wider than the dock. Once loaded, its layer row takes the row's
     place, with the channel name after the eye button. As in the Viewer, a
     click on that row makes the layer napari's active layer, and the row of
     the active layer is highlighted.

## Checking The Result

- Render each widget before and after, on macOS (`QT_QPA_PLATFORM=cocoa`), in
  napari's dark style, at the dock width, in its first state and with its main
  choices made.
- Render at napari's default font size and at a large one (20 pt), because the
  widgets follow napari's font size setting.
- Run the focused tests of each widget changed, and pre-commit on the changed
  files.

## Open Questions

- **Header logo.** The logo header takes about 95 px at the top of every dock
  widget. With several widgets docked, a smaller header leaves more room. This
  is a brand decision.
- **Card titles in capitals.** Status-card titles are uppercase with letter
  spacing ("CURRENT VIEW"). Keep this, or use sentence case in semibold? Only
  in the second case do the titles in the `status_card.py` modules need
  sentence case.
- **Tone of `info`.** Is the filled blue `info` card quiet enough for next-step
  messages, or do they need a quieter kind without a fill?
- **Histogram button wording.** "Show histogram" or "Calculate", as in Feature
  Extraction?
