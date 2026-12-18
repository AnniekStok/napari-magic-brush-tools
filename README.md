# napari-magic-brush-tools

[![License BSD-3](https://img.shields.io/pypi/l/napari-magic-brush-tools.svg?color=green)](https://github.com/AnniekStok/napari-magic-brush-tools/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/napari-magic-brush-tools.svg?color=green)](https://pypi.org/project/napari-magic-brush-tools)
[![Python Version](https://img.shields.io/pypi/pyversions/napari-magic-brush-tools.svg?color=green)](https://python.org)
[![tests](https://github.com/AnniekStok/napari-magic-brush-tools/workflows/tests/badge.svg)](https://github.com/AnniekStok/napari-magic-brush-tools/actions)
[![codecov](https://codecov.io/gh/AnniekStok/napari-magic-brush-tools/branch/main/graph/badge.svg)](https://codecov.io/gh/AnniekStok/napari-magic-brush-tools)
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/napari-magic-brush-tools)](https://napari-hub.org/plugins/napari-magic-brush-tools)
[![npe2](https://img.shields.io/badge/plugin-npe2-blue?link=https://napari.org/stable/plugins/index.html)](https://napari.org/stable/plugins/index.html)
[![Copier](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/copier-org/copier/master/img/badge/badge-grayscale-inverted-border-purple.json)](https://github.com/copier-org/copier)

Extra Labels layer controls for erasing and painting with intensity based snapping.

----------------------------------

This [napari] plugin adds four tools as additional Labels layer controls to help with segmentation curation. 
For this, an intensity layer with the same data shape needs to be linked. 

- **Snapped eraser and paint brush** (Shift+1, Shift+2): paint or erase up to the
  edges in the image.
- **Fragment tool** (Shift+3): split a label in two along the boundary in the image,
  or merge two labels.
- **Dilate / erode / smooth tool** (Shift+4): grow, shrink or smooth individual labels.

The tools work in 2D and 3D, also in a time series. They follow napari's *n edit dims* and *preserve labels*
settings, and work with [orthogonal-views](https://github.com/AnniekStok/napari-orthogonal-views).

## Usage

1. Open the plugin from *Plugins > Magic Brush Tools*. 
2. Select a Labels layer, and choose the intensity image in the panel's *image*
   dropdown. The tool buttons and the slider appear once an image is linked.
3. Make sure that layer.scale is set correctly, as the brush tools use that scaling.
4. Pick a tool by selecting a button or use Shift + 1 / 2 / 3 / 4. The tools show an outline preview, also in the orthogonal views if active. 
All changes are normal paint events of the layer that are added to the Undo history.

### Snapped eraser and paint brush (Shift+1, Shift+2)

![nuclei painting in 2D](docs/nuclei_painting_2d.gif)

In 3D with ortho views:
![membrane based painting in 3D](docs/membrane_painting_3d.gif)

Instead of the whole circle of the brush, the brush paints or erases the region
grown from the mouse up to the edges in the linked image, within the bounds of the brush circle or sphere. The
outline shows what a click will change. Clicking confirms the paint.

- **tolerance** (slider, or `,` and `.`): how strong an edge must be to stop the
  region. A higher tolerance crosses weaker edges. At a tolerance of 1 the brush is the same as
  napari's plain brush.
- **mode**: the kind of boundaries in the image.
  - *nuclei*: bright objects with an edge from bright to dark. The region stops just over the edge.
  - *membranes*: a bright line between dark cells/objects. The region stops in the middle of
    the line. 

The tools follow the other label editing settings: 
- **preserve labels**: painting only takes the background (and the label itself),
  erasing only takes the selected label.
- **brush size**: napari's brush size limits the region.
- **n edit dims**: you can restrict painting to 2D or to 3D.
- With a pen (e.g. an Apple Pencil), touching the screen moves the outline, and
  Control/CMD paints it.


### Fragment tool (Shift+3)

![Splitting a label with the fragment tool](docs/fragment.gif)

- **Click** in a label to select it (green outline).
- **Shift + click** in another part of the same label to preview a split between the
  two clicks. The cut follows the boundary in the image (a bright or dark line) and
  the narrowing of the label. Green is the part that keeps the label, magenta is the
  part that gets a new label.
- **Shift + right click** instead: the second part (red) is deleted.
- The **split position** slider (or `,` and `.`) moves the cut.
- **Enter** applies the split, **Escape** discards it.
- **Shift + click in another label** merges the clicked part of that label into the
  selected label.

A drag pans the view as usual. With 2D *n edit dims*, splits and merges happen in the
displayed plane only.

### Morph tool (Shift+4)

![Morph tool](docs/morphtool.gif)

The morph tool can be used to grow, shrink, or smooth labels.
Click a label to select it (green outline), then:

- `]` dilates it by a pixel, `[` erodes it by a pixel, `\` smooths it.
- **smoothness** (slider, or `,` and `.`): how much `\` smooths.
- **preserve labels**: dilating and smoothing do not take pixels of other labels.
- **preserve interfaces**: eroding and smoothing keep the borders with other labels,
  so no gaps appear between touching labels.
- Changing a setting redoes the last step with the new setting.
- **Enter** applies the outline to the label (one undo step), **Escape** discards the
  changes.

With pixels that are larger along one axis (the layer's scale), that axis takes a
step only every few steps, so the label grows and shrinks evenly in world units.


## Installation

You can install the latest development version of `napari-magic-brush-tools` via [pip]:

```bash
pip install git+https://github.com/AnniekStok/napari-magic-brush-tools.git
```

If napari is not already installed, you can install `napari-magic-brush-tools` with napari and Qt via:

```bash
pip install "napari-magic-brush-tools[all]"
```

## See also
See [napari-magic-wand](https://github.com/EPFL-Center-for-Imaging/napari-magic-wand) for another kind of useful label editing with boundary snapping.

## Contributing

Contributions are very welcome. Tests can be run with [tox], please ensure
the coverage at least stays the same before you submit a pull request.

## License

Distributed under the terms of the [BSD-3] license,
"napari-magic-brush-tools" is free and open source software

## Issues

If you encounter any problems, please [file an issue] along with a detailed description.

[napari]: https://github.com/napari/napari
[copier]: https://copier.readthedocs.io/en/stable/
[MIT]: http://opensource.org/licenses/MIT
[BSD-3]: http://opensource.org/licenses/BSD-3-Clause
[GNU GPL v3.0]: http://www.gnu.org/licenses/gpl-3.0.txt
[GNU LGPL v3.0]: http://www.gnu.org/licenses/lgpl-3.0.txt
[Apache Software License 2.0]: http://www.apache.org/licenses/LICENSE-2.0
[Mozilla Public License 2.0]: https://www.mozilla.org/media/MPL/2.0/index.txt
[napari-plugin-template]: https://github.com/napari/napari-plugin-template

[tox]: https://tox.readthedocs.io/en/latest/
[pip]: https://pypi.org/project/pip/
[PyPI]: https://pypi.org/
