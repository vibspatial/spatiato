# Feature extraction into an existing feature key

This document describes how Spatiato calculates a feature matrix with
`hp.tb.add_feature_matrix(...)`, in particular when `obsm[feature_key]` already
exists. It covers who decides what, what is rejected, and how memory and store
relate. It also gives the rules by which the widget fills in the card of a
coordinate system and keeps the channels the user added. It is an internal
developer contract, not user documentation.

## Terminology

- **Feature matrix entry:** `table.obsm[feature_key]` together with its metadata
  record `table.uns["feature_matrices"][feature_key]`.
- **Kind of the existing entry** (`ExistingFeatureMatrixKind`):
  - **absent:** there is no matrix. Extraction creates one; nothing is lost.
  - **compatible:** harpy accepts the matrix for a regional update.
  - **incompatible:** anything else, with a reason. The matrix is replaced
    entirely.
- **Regional update:** harpy replaces the rows of the selected labels elements
  and keeps the rows of the other labels elements. This is what harpy does with
  an existing matrix since 0.5.0.
- **Full replacement:** Spatiato removes the matrix and its metadata, then harpy
  calculates a fresh matrix. Rows of the labels elements that were not selected
  become NaN, so their values are lost.
- **Orphaned metadata:** a metadata record without a matrix. It counts as
  absent; the record is replaced.
- **Confirmed kind** (`confirmed_existing_entry`): the kind the caller found
  before launching. The core checks again and stops if the kind changed.
- **Backed:** `sdata.path` is set, so the table also lives in a Zarr store.
  **Unbacked:** the table exists only in memory.
- **Promotion:** after a job created a new table (create-table mode, "Create
  table..." in the Table field), the widget switches its selection from
  "create `<table>`" to the existing `<table>`. The next Calculate then updates
  that table instead of trying to create it again.
- **Active job:** the running job while the current selection is the one it
  was launched for. Changing an input (a feature, the key, the table) detaches
  it: it is no longer active, but its harpy call cannot be interrupted and runs
  to completion. Changing the input back makes it active again, and promotion
  does not detach it: the selection is still that job's, now as an existing
  table. Calculate stays disabled until the
  job has finished writing, because harpy does not protect concurrent writers
  to one store, so a widget has at most one job. Nothing is queued: the user
  clicks Calculate again afterwards.

## Entry points

Both entry points end in one shared function,
`calculate_feature_matrix(...)` in
[`src/spatiato/core/feature_extraction.py`](../../src/spatiato/core/feature_extraction.py).
The widget checks the existing entry on the main thread to pick a dialog, and
the core checks again in the worker. Headless has no dialog and acts on what
the core finds.

```mermaid
flowchart TD
    subgraph headless["Headless"]
        h_entry(["compute_features_for_classifier<br/>(also via apply_classifier_with_feature_extraction)"]) --> h_core["calculate_feature_matrix<br/>overwrite_feature_key: the caller's flag<br/>confirmed_existing_entry: None"]
        h_core --> h_bundle["Check the new matrix against the classifier;<br/>apply_classifier_with_feature_extraction<br/>then applies it"]
    end
    subgraph widget["Widget, main thread"]
        w_click(["Calculate"]) --> w_create{"Create a new table?"}
        w_create -- yes --> w_launch_new["Launch: overwrite False,<br/>confirmed None"]
        w_create -- no --> w_dirty{"Backed, and the obsm or metadata<br/>path of the key has unsaved changes?"}
        w_dirty -- yes --> w_block[/"Status: unsaved changes;<br/>write or reload the table first"/]
        w_dirty -- no --> w_check["check_existing_feature_matrix"]
        w_check -- raises --> w_error[/"Status: the error;<br/>nothing is launched"/]
        w_check -- kind --> w_kind{"Kind?"}
        w_kind -- absent --> w_launch_absent["Launch: overwrite False,<br/>confirmed absent"]
        w_kind -- compatible --> w_dialog_c{"Dialog: Replace selected regions"}
        w_kind -- incompatible --> w_dialog_i{"Dialog: Replace entire feature matrix<br/>(reason, labels elements that lose values)"}
        w_dialog_c -- confirm --> w_launch_c["Launch: overwrite True,<br/>confirmed compatible"]
        w_dialog_i -- confirm --> w_launch_i["Launch: overwrite True,<br/>confirmed incompatible"]
        w_dialog_c -- cancel --> w_cancel[/"Nothing"/]
        w_dialog_i -- cancel --> w_cancel
    end
    w_launch_new & w_launch_absent & w_launch_c & w_launch_i --> w_request["controller.calculate:<br/>FeatureExtractionRequest carries<br/>overwrite and confirmed kind"]
    w_request --> w_worker["Worker thread:<br/>calculate_feature_matrix"]
```

The unsaved-changes block runs only on the main thread, at launch: dirty state
lives in `SpatiatoAppState`, so the widget passes the table's dirty paths to the
controller's `check_existing_feature_matrix(...)`, which applies the block. The
worker's re-check does not repeat it; a change made between launch and the
re-check is not caught (accepted).

## Classification in `check_existing_feature_matrix`

`check_existing_feature_matrix(...)` classifies the existing entry without
changing anything. The widget calls it on the main thread to pick a dialog,
and `calculate_feature_matrix(...)` calls it again in the worker. It
raises when no update can succeed: rows that harpy would reject, an unknown
channel or a missing image, or a backed table that is not in the store. It
also raises before a regional update of an unbacked matrix that is not in
memory.

```mermaid
flowchart TD
    start(["check_existing_feature_matrix"]) --> rows{"_validate_table_rows:<br/>rows that harpy accepts?"}
    rows -- no --> rows_error[/"Raise harpy's row error"/]
    rows -- yes --> backed{"Backed?"}
    backed -- no --> read_memory["Read the matrix and metadata<br/>in memory"]
    backed -- yes --> read_store["Read the matrix (as a handle) and<br/>metadata from the store"]
    read_store --> memory_only{"Matrix in memory,<br/>but not in the store?"}
    memory_only -- "yes: it is not saved" --> incompatible(["incompatible, with a reason"])
    memory_only -- no --> found
    read_memory --> found{"Matrix found?"}
    found -- no --> absent(["absent<br/>(orphaned_metadata if a<br/>metadata record exists)"])
    found -- yes --> reason{"_incompatibility_reason"}
    reason -- "None" --> lazy{"Unbacked, and the matrix<br/>not in memory?"}
    lazy -- yes --> lazy_error[/"Raise: load it into memory<br/>or write to a store"/]
    lazy -- no --> compatible(["compatible"])
    reason -- "a reason" --> incompatible
```

- **Row validation comes first, for every kind.** harpy rejects any feature
  update of a table whose rows are invalid or, when backed, differ from the
  store. `remove_table_components(...)` does not check rows, so without this an
  incompatible entry would be removed before harpy's rejection.
- **The check reads what harpy will merge against.** For backed SpatialData,
  harpy reads the existing entry from the store, so the check does too. Memory
  is only used to detect a matrix that was never saved.
- **A regional update needs an unbacked matrix in memory.** For unbacked
  SpatialData, harpy merges a regional update into the attached matrix, and
  computes the merge only when that matrix is in memory: a NumPy array that is
  not memory-mapped, or a SciPy CSR/CSC matrix (`is_in_memory_matrix(...)`).
  Into a Dask, Zarr or memory-mapped array, which may read from storage, it
  attaches the merge lazily, so every later update chains onto it and keeps its
  values in memory. The check raises instead, and the message says to load the
  matrix into memory or write the SpatialData to a store. Absent and
  incompatible entries give a new matrix, and backed SpatialData ends every
  write with a fresh read of the store, so nothing chains there.

Reasons for an incompatible entry, in the order they are checked:

| Reason                                                   | Cause                                                                   |
| -------------------------------------------------------- | ----------------------------------------------------------------------- |
| it is not saved                                          | backed: the matrix is in memory but not in the store                    |
| it has no harpy feature metadata                         | no metadata record for the key                                          |
| it is registered as a custom matrix                      | `source_kind` is Spatiato's custom `obsm` kind                          |
| its metadata does not come from harpy feature extraction | any other `source_kind`                                                 |
| its metadata has an unsupported schema version           | `schema_version` differs from harpy's                                   |
| its metadata does not describe its regions               | `regions` is missing or not a mapping                                   |
| it was calculated with different features or channels    | `feature_columns` differ from the request                               |
| it was calculated from different channels                | `source_channels` differ from the request                               |
| it is not a dense matrix                                 | sparse, DataFrame or another type                                       |
| its shape ... does not match ...                         | not `(n_obs, number of feature columns)`                                |
| its dtype ... cannot hold float64 values                 | dtype cannot hold float64 safely                                        |

All reasons except the first come from `_incompatibility_reason(...)`.

## Decisions in `calculate_feature_matrix`

`calculate_feature_matrix(...)` runs the check, applies the rules below, and
only then removes or calculates. Every rejection before the harpy call leaves
the table unchanged.

```mermaid
flowchart TD
    start(["calculate_feature_matrix"]) --> create{"create_table?"}
    create -- yes --> new_table["absent<br/>(no check: the table does not exist yet)"]
    create -- no --> check["check_existing_feature_matrix:<br/>raises, or returns the kind"]
    new_table & check --> confirmed{"Confirmed kind given,<br/>and different?"}
    confirmed -- yes --> changed_error[/"Raise FeatureMatrixChangedError"/]
    confirmed -- no --> exists{"Entry exists, and<br/>overwrite_feature_key is False?"}
    exists -- yes --> exists_error[/"Raise: already exists"/]
    exists -- no --> kind{"Kind?"}
    kind -- absent --> act_absent["created, selected labels elements<br/>(info log for orphaned metadata)"]
    kind -- compatible --> act_compatible["updated, selected labels elements"]
    kind -- incompatible --> labels{"Selected labels elements exist<br/>and have rows in the table?<br/>(harpy checks this too, but only<br/>after our removal)"}
    labels -- no --> labels_error[/"Raise before removing anything"/]
    labels -- yes --> remove["Warn about lost values;<br/>remove matrix and metadata<br/>(memory and store);<br/>updated, every table region"]
    act_absent & act_compatible & remove --> harpy["hp.tb.add_feature_matrix"]
    harpy -- returns --> result(["Return FeatureMatrixCalculation:<br/>change kind and regions"])
    harpy -- raises --> removed{"Removed before?"}
    removed -- no --> reraise[/"Re-raise harpy's error"/]
    removed -- yes --> removed_error[/"Raise FeatureMatrixRemovedError"/]
```

- **The overwrite rule is Spatiato's.** harpy only requires
  `overwrite_feature_key` for entries in the store. Spatiato requires it for an
  existing entry in both storage modes, so headless behaves the same unbacked
  and backed. Spatiato itself always passes `overwrite_feature_key=True` to
  harpy for an existing table, because the entry was checked already, and
  harpy needs the flag for orphaned metadata in the store.
- **Labels elements are validated before the removal**, because harpy would
  reject them only after it.
- **Removal plus extraction is not atomic.** If harpy fails after the removal,
  the old matrix is gone. `FeatureMatrixRemovedError` records that, with every
  region of the table.

## Memory versus store

| Situation                                              | Unbacked                                   | Backed                                                                                   |
| ------------------------------------------------------ | ------------------------------------------ | ---------------------------------------------------------------------------------------- |
| Where the existing entry is read                       | memory                                     | store, as a handle without loading values                                                |
| No matrix                                              | absent                                     | absent: none in the store and none in memory                                             |
| Metadata without a matrix                              | absent, orphaned metadata replaced         | the same, for metadata in the store or in memory                                         |
| Matrix only in memory (never saved)                    | –                                          | incompatible, "it is not saved": full replacement                                        |
| Matrix only in the store (changed outside Spatiato)    | –                                          | the stored entry is checked; a regional update brings its other rows back into memory    |
| Unsaved changes to a stored entry, tracked by Spatiato | –                                          | widget: blocked at launch; headless: the store wins                                      |
| Changes Spatiato does not track (notebook, other process) | –                                       | the store wins silently (accepted, as in harpy)                                          |
| Rows invalid, or differ between memory and store       | invalid rows: raise before any change      | raise before any change                                                                  |
| Compatible matrix not in memory (Dask, Zarr, memory-mapped) | raise before any change               | –: harpy merges from the store and attaches a fresh read                                 |
| Where the result lands                                 | memory; the widget marks the paths dirty   | store and memory; already persisted                                                      |

## After the worker

The worker returns the `FeatureMatrixCalculation` of the core, or raises. The
controller decides what to publish. Jobs that are no longer active still
publish their table change, because the harpy call cannot be interrupted and
still writes. A returned job also refreshes the widget's table choices, since it
may have created a table. The current selection is kept, unless the created
table is still the create-table target: then it is promoted to an existing
table.

```mermaid
flowchart TD
    finished(["Worker returns or raises"]) --> same{"Widget open, and the job's<br/>SpatialData still selected?"}
    same -- no --> ignore[/"Nothing"/]
    same -- yes --> outcome{"Outcome?"}
    outcome -- returned --> refresh["Refresh table choices:<br/>keep the selection, or promote<br/>the table just created"]
    refresh --> event_ok["Event: change kind and regions<br/>from FeatureMatrixCalculation"]
    outcome -- FeatureMatrixRemovedError --> event_removed["Event: removed,<br/>every region of the table"]
    outcome -- "any other error" --> active_error{"Active job?"}
    active_error -- yes --> status_error[/"Status: calculation failed"/]
    active_error -- no --> ignore
    event_ok --> active_ok{"Active job?"}
    active_ok -- yes --> status_ok[/"Status: wrote the matrix"/]
    event_removed --> active_removed{"Active job?"}
    active_removed -- yes --> status_removed[/"Status: the previous<br/>matrix was removed"/]
    event_ok & event_removed --> record{"Backed?"}
    record -- yes --> persisted["record_persisted_table_change:<br/>already on disk; the job's launch snapshot<br/>clears what was dirty at launch"]
    record -- no --> mutation["record_table_mutation:<br/>the paths become dirty"]
    persisted & mutation --> consumers["Object Classification: updated on its key<br/>invalidates the classifier;<br/>a removed key rebinds its selection"]
```

Every event uses the paths `obsm/<feature_key>` and
`uns/feature_matrices/<feature_key>`, with `source="feature_extraction"`. A full
replacement is published as `updated` rather than `rebuilt`, because Object
Classification only invalidates its classifier on `updated`.

## Errors and outcomes

| Error                                                   | Raised by                                          | Table changed? | Widget                                            | Headless   |
| ------------------------------------------------------- | -------------------------------------------------- | -------------- | ------------------------------------------------- | ---------- |
| Reserved key (`spatial`, `spatial_canonical`)           | the controller's key check; the check and `calculate_feature_matrix` first | no | Calculate disabled, status                     | exception  |
| Unsaved changes to the key (backed)                     | widget, before the check                           | no             | status, nothing launched                          | –          |
| Rows harpy would reject                                 | `_validate_table_rows`, in the check               | no             | main thread: status; worker: status               | exception  |
| Unknown channel, missing image                          | channel resolution, in the check                   | no             | the same                                          | exception  |
| Backed table not in the store                           | the check                                          | no             | the same                                          | exception  |
| Regional update of a matrix not in memory (unbacked)    | the check                                          | no             | the same                                          | exception  |
| `FeatureMatrixChangedError`                             | the re-check, kind differs from the confirmed kind | no             | status (active job)                               | –          |
| Already exists                                          | `overwrite_feature_key=False` with an entry        | no             | not reached: the widget passes the confirmed kind | exception  |
| Labels element missing or without rows                  | before the removal                                 | no             | status (active job)                               | exception  |
| harpy error, entry absent or compatible                 | `hp.tb.add_feature_matrix`                         | no             | status (active job)                               | exception  |
| `FeatureMatrixRemovedError`                             | harpy error after the removal                      | removed        | removed event; status (active job)                | exception  |

## Filling in a card

The widget lists the coordinate systems the user added, one per sample, and
shows one card, for the selected row, with its labels element and image. With
60 samples, choosing both by hand would take 120 choices, so a card fills in an
element when only one fits. The widget then chooses for the user, so the rules
are narrow:

- **A labels element belongs to at most one card.** Otherwise one batch would
  calculate it twice. A card offers the eligible labels elements of its
  coordinate system that no other card has. Images are per card: two cards may
  use the same image.
- **Labels element.** A card without a labels element gets the only eligible
  labels element of its coordinate system that no other card has. Filling in
  one card can leave a single labels element for another, so this repeats until
  nothing more is filled in. Cards are visited in the order of the coordinate
  systems in the SpatialData.
- **Image.** A card with a labels element and no image gets the only image that
  fits that labels element: the same shape, and the same transform to the
  coordinate system. It does not when the user chose "No image".
- **A choice stays.** A filled-in element counts as chosen: the card keeps it
  until the user changes it, or until it no longer fits. "No image" is a choice
  too: when the user changes the labels element of that card, the card still
  fills in no image.
- **Cards already in the list keep their labels elements.** A coordinate system
  that is added again gets its earlier choices back, unless another card has
  its labels element now. Then the card says which card has it, and the fill-in
  rule above still applies. The widget forgets these choices when the
  SpatialData changes.

## Keeping the added channels

The channel list offers the channels of the first image in the cards whose
channel names do not repeat, in the order of the image. A card whose image has
other channel names, or channel names that repeat, cannot calculate intensity
features. That is a problem only while intensity features are chosen: then the
status card names the card, and the tooltip of Calculate names the images and
says why. When every image in the cards has channel names that repeat, the list
has no channels to offer, and its field says "Duplicate channel names" instead
of "Search and add channels".

The user adds the channels to calculate intensity features on:

- **None at first.** Intensity features never run on every channel without a
  choice of the user.
- **The added channels stay when the image changes.** When the channels on
  offer change, because the user chose another image or added or removed a
  coordinate system, the list shows the channels added last if the new image
  has them all. Else it shows the channels added last with exactly these
  channels on offer, else none. Channels the list shows this way count as
  added, also with these channels on offer.
- **An image without them does not lose them.** Showing none because nothing
  fits does not count as a choice: choosing the earlier image again shows the
  earlier channels. The widget forgets the added channels when the SpatialData
  changes.

## Temporary parts

These parts copy or call harpy internals until harpy offers a public check
([saeyslab/harpy#281](https://github.com/saeyslab/harpy/issues/281)):

- `_incompatibility_reason(...)` and its helpers copy harpy's existing-matrix
  checks, because harpy runs them only after computing features, and raises.
- `_resolve_source_channels(...)` calls harpy's private channel resolution
  (`_resolve_channels`, on the image from `_get_spatial_element`), so the
  expected `source_channels` match harpy's exactly.
- `_validate_table_rows(...)` calls harpy's private row validation
  (`_validated_observation_pairs`, `_check_in_memory_versus_storage_axes`).

Once the public check is released, `check_existing_feature_matrix(...)` should
use it, and these parts can go.

## Where to find it

- Core: `check_existing_feature_matrix`, `calculate_feature_matrix`,
  `ExistingFeatureMatrix`, `FeatureMatrixCalculation`,
  `FeatureMatrixChangedError` and `FeatureMatrixRemovedError` in
  [`src/spatiato/core/feature_extraction.py`](../../src/spatiato/core/feature_extraction.py);
  `is_in_memory_matrix` in
  [`src/spatiato/core/table_matrix.py`](../../src/spatiato/core/table_matrix.py).
- Headless: `compute_features_for_classifier` in
  [`src/spatiato/headless.py`](../../src/spatiato/headless.py).
- Widget: `_calculate_feature_matrix` and `_on_controller_feature_matrix_changed`;
  for filling in a card, `_resolve_label_selections` (labels elements) and
  `_recompute_triplet_card_state_for_coordinate_system` (images); for the added
  channels, `_FeatureExtractionChannelSelectionMemory`, in
  [`src/spatiato/widgets/feature_extraction/widget.py`](../../src/spatiato/widgets/feature_extraction/widget.py).
- Controller: `calculate`, `_run_feature_extraction_job`, `_on_worker_returned`
  and `_on_worker_errored` in
  [`src/spatiato/widgets/feature_extraction/controller.py`](../../src/spatiato/widgets/feature_extraction/controller.py).
