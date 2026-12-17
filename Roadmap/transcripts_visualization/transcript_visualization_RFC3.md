# Tiled points on the RFC 3 format, with a new renderer — 17 December 2026

## Context

spatiato has its own cache format (`spatiato-multiscale-points-zarr-cache-0.2`) and
renderer for tiled transcript ("gene cloud") visualization, behind
`SPATIATO_EXPERIMENTAL_TILED_POINTS`. Two things change:

1. The scverse group agreed on **RFC 3, "Tiled and multiscale points"** (`spatial_index`
   convention, `0.1.0-draft`):
   <https://spatialdata-spec.scverse.org/rfcs/0003-tiled-points.html>. SpatialData will
   store tiled transcripts that way, so spatiato reads and writes that format instead of
   its own. An experimental implementation exists in
   [LucaMarconato/spatialdata#13](https://github.com/LucaMarconato/spatialdata/pull/13)
   (branch `tiled-points-spatial-index`, head `fbc498c`).
2. The current renderer is kept only as a source of ideas. The rendering path is written
   fresh, around what RFC 3 makes cheap.

Goal: pan, zoom, gene toggling and recoloring feel immediate on 10^8–10^9 transcripts.

RFC 3 is, in substance, the design of
[continuous_lod_bands_19_10_26.md](continuous_lod_bands_19_10_26.md): one fixed priority
`p` per point, additive bands, rows sorted by tile then `p`. Two differences matter here:
coordinates are absolute float32, and the feature-major table is sorted by gene then `p`
with **no tiles**.

**Status:** plan agreed on 17 December 2026; nothing implemented yet.

## What RFC 3 stores

```text
points/<name>/
├── zarr.json                  attrs incl. spatial_index (version, axes, feature_key, levels)
├── spatial/                   tile-major order, all bands
│   ├── points/                Zarr df: group: columns, column_0 (x), column_1 (y), …,
│   │                          gene as enum: (codes, enum_values), __spatialdata_p__ (uint16)
│   └── tile_offsets/<l>       N+1 global row offsets of band l, on the grid of level l
└── feature/                   optional feature-major table, by feature_key
    ├── points/
    └── feature_offsets/<l>    0: F (n_features+1 entries); l >= 1: E(l) (n_features entries)
```

- Each level has `origin`, `tile_size`, `grid_shape` and a fraction `P` (`P(0) = 1`,
  strictly decreasing). Tile ids are in C order of the declared axes.
- Each point has a fixed priority `p = k / 2^16`. Level `l` is the points with
  `p < P(l)`; band `l` holds `P(l+1) <= p < P(l)`, so every point is in exactly one band.
- Tile-major rows are sorted by band (coarsest first), tile id, then `p`. Feature-major
  rows are sorted by feature, then `p`.
- Reading with a budget `b` means reading the points with `p < b`: the coarsest level
  with `P(l) >= b`, all coarser bands in full, and a prefix of band `l`.

## Decisions (confirmed)

- **Storage: Zarr variant** (`0.1.0-draft+zarr`) for writing. A tile read decodes 1–2
  chunks of ~10k rows per column (Parquet in the PR: a 250k–1M-row row group); gene codes
  are global integers usable directly as a GPU lookup index (Parquet: local per row
  group); `z` and extra columns are never touched; no pandas/arrow on the hot path.
- **Location: nested under the source element**, where today's cache lives
  ([cache_location.py](../../src/spatiato/core/multi_scale_cache_points_zarr/cache_location.py#L19)):
  `points/<name>/<subdir>/` holds a *complete* RFC 3 element group (`zarr.json` with
  `spatial_index`, transformations and `spatialdata_attrs`; `spatial/`; `feature/`).
  Released spatialdata 0.9.0 raises on points version `0.3-experimental`, so nothing is
  written directly under `points/`. Reading also accepts an element that is indexed in
  place, so spatiato works unchanged once spatialdata ships RFC 3. Moving the nested
  directory to `points/<new_name>` later yields a conformant element.
- **Borrow the format by vendoring** the points part of PR #13 (BSD-3, provenance and
  commit recorded in the package docstring). A git dependency is not possible for a PyPI
  package and `.venv` is not to be changed.
- **Parquet reading later**, behind the same row-range interface (phase 6).
- **Building: Python API and script first**, UI action later (phase 6).
- **Old implementation stays** behind the existing flag until parity, then is removed
  (phase 7).

## Design

### What stays, what is replaced

| Keep (copy and adapt into the new package) | Replace |
|---|---|
| Custom layer with no point data and the `_update_draw` hook: [TiledPointsLayerModel](../../src/spatiato/viewer/tiled_points/napari/layer.py#L34) | The format package `core/multi_scale_cache_points_zarr/` |
| Viewport math and density budget: [_viewport_state_from_draw](../../src/spatiato/viewer/tiled_points/napari/viewport.py#L43), [_screen_density_budget](../../src/spatiato/viewer/tiled_points/napari/viewport.py#L130) | Snapshot contracts, `render_batch.py`, the accept/reject handshake |
| Registration in napari's private registries: [register_tiled_points_layer](../../src/spatiato/viewer/tiled_points/napari/registration.py#L37) | Discrete LOD with hysteresis (`runtime/lod.py`) |
| Byte-bounded LRU: [_CpuTileResidency](../../src/spatiato/viewer/tiled_points/runtime/residency.py#L13) | Worker that packs one batch per view (`runtime/cache_session.py`) |
| QThread lifecycle and keep-alive from `cache_session.py`; latest-wins idea of [_TiledPointsViewportScheduler](../../src/spatiato/viewer/tiled_points/runtime/viewport_scheduler.py#L128) | All of `vispy/` (single VBO, full re-upload per view) |
| Palette texture indexed by gene code; origin folded into the float64 transform ([_on_matrix_change](../../src/spatiato/viewer/tiled_points/vispy/layer.py#L327)) | |
| App wiring: `PointsValueWidget`, [TiledPointsController](../../src/spatiato/widgets/viewer/tiled_points_controller.py#L92), [ensure_tiled_points_layer](../../src/spatiato/viewer/adapter.py#L1560), [canonical_value_palette](../../src/spatiato/viewer/tiled_points/application.py#L101) | |

New code lives side by side with the old until phase 7:
`src/spatiato/core/spatial_index/` (format) and `src/spatiato/viewer/indexed_points/`
(viewer; name open). While both exist, the controller picks the new path when an RFC 3
index is found for the element, otherwise the old cache.

### Source: open once, plan without IO

`IndexedPointsSource` (no Qt, no napari) opens the element once and keeps resident:
metadata (levels, axes, `feature_key`), gene names (`enum_values`), every
`spatial/tile_offsets/<l>` and `feature/feature_offsets/<l>` as int64 numpy (hundreds of
kB for a whole slide). Tile lookup and point-count estimates are then pure numpy.

Reads are row ranges of the `x`, `y` and gene-`codes` arrays only. Adjacent tiles along
the fastest axis are adjacent rows, so the tiles of a view coalesce into about one run per
row of tiles; runs for all columns are issued concurrently. Returned positions are
float32 relative to the level-0 grid origin (subtracted in float64), codes as float32.

### Level of detail: a number, not a level

Per view, on the GUI thread, in well under a millisecond:

```text
budget = min(hard cap, density target × canvas pixels)        default hard cap 2M
N_view = points in view from tile offsets, overlap-weighted   × selected share for a subset
b      = min(1, budget / N_view)                              draw the points with p < b
l*     = coarsest level with P(l*) >= b
bands L .. l*+1: every tile in view, all rows
band l*:         every tile in view, first ceil(f·n) rows,  f = (b − P(l*+1)) / (P(l*) − P(l*+1))
```

`b` changes continuously with zoom; raising it only adds points, so nothing flickers.
Coarse bands are shared between zoomed-out and zoomed-in views, so zooming in loads only
the finer band near the view and the picture is never blank.

### Renderer: a GPU arena and sub-range draws

- **One vertex buffer per layer, used as an arena** (default 8M points × 12 bytes).
  Each loaded tile owns a slot `[first, first + n)`. New tiles are uploaded with
  `VertexBuffer.set_subdata`; nothing else is touched. A free-list allocator hands out
  slots; least-recently-needed tiles are evicted, and the CPU LRU makes re-upload cheap.
- **A frame is a draw list** of `(first, count)` ranges issued as GLIR `DRAW` commands
  against the one program (vispy's `Program.draw` already sends `(first, count)`; the
  visual sends one per slot). `count` is the row prefix from the LOD rule. Pan, zoom and
  LOD changes over loaded tiles therefore cost no repacking and no upload.
- **Gene color and visibility in a lookup texture** indexed by global gene code, read in
  the vertex shader: alpha 0 moves the vertex out of clip space, so hidden genes cost no
  fragments. Toggling or recoloring genes uploads at most ~100 kB and reloads nothing.
- Round anti-aliased discs as today; depth test off; diameter and opacity as uniforms.

### Runtime: plan synchronously, load asynchronously

1. `_update_draw` computes the plan and rebuilds the draw list from resident slots in the
   same frame.
2. Missing tiles go to one worker thread as a priority queue (coarsest band first, then
   centre-out, plus a one-tile prefetch ring). A new plan replaces the queue.
3. The worker reads coalesced runs and emits each batch; the GUI thread inserts it in the
   CPU LRU, allocates slots, uploads within a per-tick byte budget and redraws. Loading
   is progressive.

Slots are sized for the whole tile and track `loaded_rows`, so band-`l*` tiles can later
be loaded as chunk-aligned prefixes if the phase-2 benchmark shows whole-tile reads are
too slow (worst case about 4× the budget in rows).

### Gene subsets: two routes, chosen by rows to read

- **Tile route:** tile-major reads; the lookup texture hides other genes. Rows to read
  ≈ `min(N_view_all, budget / φ)`, with `φ` the selected share of all points.
- **Gene route:** from the feature-major table, load for each selected gene the prefix
  `[F_g, F_g + ceil(b_res · n_g))` with one common fraction `b_res`. This is a uniform
  whole-slide sample, independent of the view: while `b <= b_res`, navigation does no IO
  at all, and each gene is one slot drawn with `count = ceil(b · n_g)`.

The planner takes the route with fewer *new* rows to read, given what is resident and a
memory cap on gene residency (RFC 3: "the reader MAY choose per query"). A few rare genes
are loaded whole once; an abundant selection zoomed into a small area uses the tile
route. Both routes show the same `p < b` sample, so switching is not visible.

## Phases

Each phase ends with focused tests passing and `pre-commit` on changed files.

1. **Format package** — `src/spatiato/core/spatial_index/`
   - Vendor from PR #13, points only, kept close to upstream for re-syncing:
     `_metadata.py`, `_zarr_df.py`, `_sidecar.py`, `_build.py`, and the range helpers of
     `_read.py` (`_merge_ranges`, `tile_ranges`, `feature_ranges`, `estimate_count`).
   - `location.py`: nested directory name, `find_points_spatial_index(sdata_path, name)`
     (in-place element first, then nested).
   - `build.py`: `build_points_spatial_index(sdata, points_name, *, feature_key=None,
     overwrite=False, progress=None, **builder_kwargs)`; writes to a temporary sibling
     and renames; records a source signature under a spatiato-owned attribute to detect
     a stale index. `scripts/build_tiled_points.py` wraps it.
   - Tests in `tests/spatial_index/`: upstream's brute-force query tests, layout and
     metadata conformance (`version`, `tile_offsets`, `feature_offsets`, rows sorted by
     tile then `p`), and a cross-read test against `spatialdata._io.spatial_index` that is
     skipped when that module is absent.
2. **Source and planner** — `viewer/indexed_points/source.py`, `plan.py`
   - Tests compare plans and reads with brute force on a dataframe.
   - `scripts/benchmark_indexed_points_read.py` on a real store. Decision gate: if a cold
     view is not interactive with zarr-python, add a small direct shard reader (cached
     shard index, byte-range reads, zstd in threads); also settles chunk length
     (2k/4k/10k rows) and whole-tile versus prefix loading.
3. **Renderer** — `viewer/indexed_points/vispy/` (`arena.py`, `visual.py`, `layer.py`)
   - Allocator unit tests without GL; real-GL test (`SPATIATO_RUN_REAL_GL_TESTS=1`)
     checks sub-range draws, partial uploads and vertex-stage palette lookup, with
     fragment-stage lookup as the fallback.
4. **Runtime and wiring (tile route for everything)** — layer model, viewport,
   registration, loader thread, controls and status (fraction shown, points drawn, tiles
   pending); controller and adapter pick the new path when an RFC 3 index exists.
   First end-to-end milestone.
5. **Gene route** — feature-major residency and route choice.
6. **Independent follow-ups** — Parquet backend (row-group LRU, local-to-global code
   remap); "Build tiled index" action with progress in the Viewer widget; hover/picking
   from CPU-resident tiles (`_get_value` returns the gene); optional `z` slab filter.
7. **Cleanup** — delete `core/multi_scale_cache_points_zarr/`, `viewer/tiled_points/`,
   `_transcript_tiles.py`, their tests and the old `scripts/*multi_scale_cache*` and
   `*tiled_points*` scripts; declare `zarr` and `vispy` as direct dependencies; update
   `docs/development/`; ask Luca to repoint the RFC's link to `CACHE_FORMAT.md`.

## Points to raise with the RFC group (found while planning)

- No per-tile per-feature counts: `N_view` for a gene subset can only be estimated from
  the global share until tiles are decoded.
- The feature-major table has no spatial order, so an abundant gene at mid zoom means
  reading the whole gene; this plan absorbs it with residency.
- `0.3-experimental` under `points/` breaks `sd.read_zarr` on released spatialdata.

## Verification

- Focused tests per phase, e.g. `.venv/bin/pytest -q tests/spatial_index` and
  `.venv/bin/pytest -q -n auto tests/viewer/indexed_points`.
- Build an index for the 136.6M-transcript Xenium section of the earlier roadmap notes
  with `scripts/build_tiled_points.py`, then run the read benchmark.
- In napari with `SPATIATO_EXPERIMENTAL_TILED_POINTS=1`, check against these targets on a
  local SSD:
  - pan and zoom over loaded data: no IO, frame under 16 ms at 2M drawn points;
  - gene toggle and recolor: visible in the next frame, no reads;
  - zooming never blanks; a jump to a cold region shows the coarse bands at once and is
    complete within about 200 ms;
  - whole slide, 1 mm and 0.25 mm views fill the budget (or show every point).
- Compare images with the current renderer at matched views: no tile seams, real density
  differences kept.

## References

- RFC 3, tiled and multiscale points:
  <https://spatialdata-spec.scverse.org/rfcs/0003-tiled-points.html>
- Format implementation: <https://github.com/LucaMarconato/spatialdata/pull/13>
- Companion napari-spatialdata reader: <https://github.com/LucaMarconato/napari-spatialdata/pull/1>
- [continuous_lod_bands_19_10_26.md](continuous_lod_bands_19_10_26.md): the earlier
  spatiato proposal for additive priority bands.
- [comments_16_9_26.md](comments_16_9_26.md): review of the current implementation's
  limits.
- [CACHE_FORMAT.md](../../src/spatiato/core/multi_scale_cache_points_zarr/CACHE_FORMAT.md):
  the current cache contract that RFC 3 replaces.
