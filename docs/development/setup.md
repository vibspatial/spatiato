# Development setup

How to set up a development environment, run spatiato from source, and run
the tests. The other files in this folder describe the design of individual
workflows.

## Environment

Create the development environment in `.venv` with
[uv](https://docs.astral.sh/uv/):

```bash
uv sync --python 3.14 --locked --extra dev
```

`--locked` installs the exact versions from `uv.lock`, and stops with an error
if `uv.lock` no longer matches `pyproject.toml`.

## Run napari

```bash
source .venv/bin/activate
napari
```

The widgets are in **Plugins → spatiato**: Viewer, Annotation, Feature
Extraction, Object Classification and Image Histogram.

## Debug script

[`scripts/debug_widget.py`](../../scripts/debug_widget.py) writes the
`blobs_multi_region` example dataset to a temporary zarr store, loads it into
napari, and docks the spatiato widgets. Use it to reproduce widget behavior
quickly:

```bash
source .venv/bin/activate
python scripts/debug_widget.py
```

## Tests

Run the tests in parallel:

```bash
.venv/bin/pytest -q -n auto
```

### Where a test goes

- A test of one widget or one module goes in `tests/`, in the module of the
  code it tests.
- A test that drives two or more widgets together, or a user flow across them,
  goes in [`tests/integration/`](../../tests/integration/). It belongs in the
  module for the feature those widgets share, for example the table state
  shared by the table workflows, or the shapes layers shared by the Viewer
  widget and Shapes Annotation. A feature without a module gets a new one,
  rather than joining a module about another feature.
- An integration test runs on napari's own `ViewerModel`, not on a fake
  viewer: it checks our assumptions about napari, which a fake would build in.
  A `ViewerModel` needs no OpenGL, and napari's Qt layer list can show its
  layers when a test clicks them. A unit test may use a fake, to isolate one
  widget or to set up a case that is hard to reach in napari.
- Fakes and helpers that several test modules use live in `tests/_*.py`
  modules, such as `tests/_napari_fakes.py`.

Run only the integration tests with:

```bash
.venv/bin/pytest -q -n auto tests/integration
```

### Real-OpenGL renderer qualification

The tiled-points renderer has one opt-in test on a real canvas,
[`tests/viewer/tiled_points/vispy/test_real_canvas.py`](../../tests/viewer/tiled_points/vispy/test_real_canvas.py).
It creates a real canvas, compiles and runs the custom shaders, and compares
the framebuffer with standard VisPy markers. Ordinary test runs skip it,
because it needs a working Qt, VisPy and OpenGL environment; the focused
renderer unit tests still run. Run it explicitly with:

```bash
SPATIATO_RUN_REAL_GL_TESTS=1 \
.venv/bin/pytest -q tests/viewer/tiled_points/vispy/test_real_canvas.py
```

### Continuous integration

[`.github/workflows/test.yaml`](../../.github/workflows/test.yaml) runs the
test suite on pull requests into `main`, on every push to `main`, and on the
1st and 15th of each month. It runs on Ubuntu with Python 3.14 and two sets of
dependencies:

- **locked**: the versions in `uv.lock`. The job fails if `uv.lock` no longer
  matches `pyproject.toml`.
- **stable**: the newest versions that `pyproject.toml` allows, as a fresh
  `pip install` gets them.

A stable job that fails while its locked job passes points at a new upstream
release rather than a change in spatiato. The scheduled runs catch such
releases even when nothing is pushed.

Each job installs the `test` extra, runs pytest under a virtual display so Qt
and VisPy work without a screen, and uploads coverage to Codecov. CI does not
set `SPATIATO_RUN_REAL_GL_TESTS`, so the real-OpenGL test is skipped there.

## Design notes

- [`classifier.md`](classifier.md): object classification, training,
  prediction and export.
- [`feature_extraction.md`](feature_extraction.md): feature extraction into an
  existing feature key, how the widget fills in a card, and how it keeps the
  added channels.
- [`labels_coloring.md`](labels_coloring.md): coloring and rendering labels
  layers.
- [`styled_layers.md`](styled_layers.md): loading, restyling and removing
  styled layers.
- [`table_state.md`](table_state.md): table state, Write and Reload.
