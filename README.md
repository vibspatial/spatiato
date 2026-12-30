<p align="center">
  <img src="https://raw.githubusercontent.com/vibspatial/spatiato/main/src/spatiato/_static/logo.svg" alt="spatiato" width="400">
</p>

<h1 align="center">spatiato: a spatial omics interface for napari.</h1>

<p align="center">
  <a href="https://pypi.org/project/spatiato/"><img src="https://img.shields.io/pypi/v/spatiato.svg" alt="PyPI version"></a>
  <a href="https://github.com/vibspatial/spatiato/actions/workflows/test.yaml"><img src="https://github.com/vibspatial/spatiato/actions/workflows/test.yaml/badge.svg?branch=main" alt="Tests"></a>
  <a href="https://codecov.io/gh/vibspatial/spatiato"><img src="https://codecov.io/gh/vibspatial/spatiato/graph/badge.svg" alt="Coverage"></a>
  <a href="https://github.com/vibspatial/spatiato/blob/main/LICENSE"><img src="https://img.shields.io/github/license/vibspatial/spatiato.svg" alt="License"></a>
</p>

spatiato turns napari into a workspace for spatial omics. Built around
[SpatialData](https://spatialdata.scverse.org/en/stable/) and
[Harpy](https://harpy.readthedocs.io/en/latest/), it lets you work with your
images, cell segmentations, regions and transcripts in one interactive viewer,
from a single sample to a multi-sample study, without writing code.

<p align="center">
  <img src="https://raw.githubusercontent.com/vibspatial/spatiato_docs/main/static/spatiato_demo.gif" alt="spatiato viewer demo: toggling channels, zooming, and coloring labels by group and gene expression" width="900">
</p>

## What you can do

- **Explore.** Browse large multichannel images together with cell
  segmentations, regions and transcripts. Color cells by any value in their
  AnnData table, from cell types and clusters to gene expression, and zoom from
  whole tissue to single cells.
- **Annotate.** Draw and edit regions of interest, and label the cells inside
  them in your table.
- **Phenotype.** Compute cell features with
  [Harpy](https://harpy.readthedocs.io/en/latest/), label a few cells by hand,
  and let a classifier phenotype the rest. Predictions update as you annotate.
- **Save to your dataset.** Annotations, regions, features and predictions are
  written back into your SpatialData `.zarr` store, ready for further analysis
  in Python. You decide when to save: spatiato tracks unsaved changes, writes
  only what changed, and keeps large table matrices on disk instead of in
  memory.

## Installation

```bash
pip install spatiato
```

spatiato supports Python 3.12 to 3.14 and installs napari along with it.
Intel Macs are not supported, because numba, one of its dependencies, no longer
provides builds for them.

## Getting started

### In napari

Start napari, open **Plugins → spatiato → Viewer**, click **Load SpatialData**
and select a SpatialData `.zarr` folder. You can also open the folder with
**File → Open Folder…** or drag it onto the napari window.

The other tools are in the same menu: **Annotation**, **Feature Extraction**,
**Object Classification** and **Image Histogram**.

### From Python

```python
import harpy as hp
from spatiato import Interactive

sdata = hp.io.read_zarr("path/to/data.zarr")
Interactive(sdata)
```

`hp.io.read_zarr` keeps large table matrices on disk until they are needed.
`spatialdata.read_zarr` also works, but loads them into memory.

No dataset at hand? Try spatiato on a small synthetic example with two samples:

```python
import tempfile
from pathlib import Path

import harpy as hp
from spatiato import Interactive
from spatiato.datasets import blobs_multi_region

path = Path(tempfile.mkdtemp()) / "blobs_multi_region.zarr"
blobs_multi_region().write(path)
Interactive(hp.io.read_zarr(path))
```

## Apply a classifier from a script

Export a trained classifier from **Object Classification** and apply it to
other samples or datasets. spatiato computes the features the classifier
needs, then writes the predictions to the table, in columns named after the
annotation column the classifier was trained on: `user_class_pred` and
`user_class_pred_confidence`. An existing column of your own with such a name
is never overwritten.

```python
import harpy as hp
from spatiato import headless

sdata = hp.io.read_zarr("experiment.zarr")

headless.apply_classifier_with_feature_extraction_from_path(
    sdata,
    "my_classifier.spatiato-classifier.joblib",
    table_name="table",
    labels_name=["sample_1_labels", "sample_2_labels"],
    coordinate_system=["sample_1", "sample_2"],
    image_name=["sample_1_image", "sample_2_image"],
)
```

## Contributing

Bug reports and feature requests are welcome on the
[issue tracker](https://github.com/vibspatial/spatiato/issues). To set up a
development environment and run the tests, see the
[development guide](https://github.com/vibspatial/spatiato/blob/main/docs/development/setup.md).

## License

spatiato is released under the
[BSD 3-Clause License](https://github.com/vibspatial/spatiato/blob/main/LICENSE).
It is developed by the
[VIB Spatial Catalyst](https://vib.be/en/technologies/technology-portfolio/spatial-catalyst).
