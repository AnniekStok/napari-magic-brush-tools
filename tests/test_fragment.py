"""The previewed splits of the fragment tool (see napari_magic_brush_tools.fragment;
splitting and merging themselves are tested in test_editor). The editor fixtures
are those of test_editor (where pan / zoom is the fragment tool)."""

import numpy as np
import pytest
from napari.utils.key_bindings import coerce_keybinding
from scipy import ndimage as ndi

from napari_magic_brush_tools.editor import LabelEditor
from napari_magic_brush_tools.fragment import Splitter
from tests.test_dilate_erode_smooth import _synchronous
from tests.test_editor import (  # noqa: F401  (fixtures)
    _click,
    _magic_tools,
    cell,
    setup,
)


@pytest.fixture
def fragment(setup):  # noqa: F811  (the fixture of test_editor)
    viewer, editor = setup
    return viewer, _synchronous(editor)


def _shift_click(editor, target, position, **kwargs):
    _click(
        editor.on_mouse_drag, target, position, modifiers=('Shift',), **kwargs
    )


def test_outline_and_preview(fragment):
    """The selected label is outlined in green, a click on another label outlines
    that one. Shift + click previews the split (green: the part that keeps the label,
    magenta: the new label) without changing the labels; Escape discards it, Enter
    applies it (one undo step)."""

    viewer, editor = fragment
    target = editor.target_layer
    target.selected_label = 3
    editor._update_hover(force=True)
    assert np.array_equal(editor.outline_mask(), target.data == 3)
    assert np.array_equal(editor._colors[0], [0.0, 1.0, 0.0, 1.0])

    _click(editor.on_mouse_drag, target, (5, 10, 10))
    assert target.selected_label == 7
    assert np.array_equal(editor.outline_mask(), target.data == 7)
    before = target.data.copy()
    _shift_click(editor, target, (5, 10, 30))
    assert np.array_equal(target.data, before)
    keep, new = editor.outline_mask(), editor.outline_mask(second=True)
    assert np.all(keep[cell(0)]) and not keep[cell(1)].any()
    assert np.all(new[cell(1)]) and not new[cell(0)].any()
    assert np.allclose(editor._colors[1], [1.0, 0.0, 1.0, 1.0])
    assert target.selected_label == 7

    editor.on_key('Escape', target)
    assert np.array_equal(editor.outline_mask(), target.data == 7)
    assert not editor.outline_mask(second=True).any()
    assert np.array_equal(target.data, before)

    # (the first click is kept: Shift + click again)
    _shift_click(editor, target, (5, 10, 30))
    editor.on_key('Enter', target)
    assert np.all(target.data[cell(0)] == 7) and np.all(
        target.data[cell(1)] == 8
    )
    assert target.selected_label == 7
    assert np.array_equal(editor.outline_mask(), target.data == 7)
    target.undo()
    assert np.array_equal(target.data, before)


def test_delete_preview(fragment):
    """Shift + right click previews the part to delete in red, Enter deletes it."""

    viewer, editor = fragment
    target = editor.target_layer
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _shift_click(editor, target, (5, 10, 30), button=2)
    assert np.allclose(editor._colors[1], [1.0, 0.0, 0.0, 1.0])
    assert np.all(editor.outline_mask(second=True)[cell(1)])
    editor.on_key('Enter', target)
    assert not target.data[cell(1)].any() and np.all(target.data[cell(0)] == 7)


def test_keys_while_previewing(fragment):
    """Enter and Escape are bound only while a split is previewed (otherwise the
    bindings the layer had before work); , and . move the cut (the share of the
    green part, by a step)."""

    viewer, editor = fragment
    target = editor.target_layer

    def bound(key):
        return target.keymap.get(coerce_keybinding(key))

    previous = target.keymap.get(coerce_keybinding('Escape'))
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    assert bound('Enter') is None and bound('Escape') is previous
    _shift_click(editor, target, (5, 10, 30))
    assert bound('Enter') is not None and bound('Escape') is not previous
    share = editor.split_position
    editor.on_key('.', target)
    assert editor.split_position == pytest.approx(share + 0.02)
    editor.on_key(',', target)
    editor.on_key(',', target)
    assert editor.split_position == pytest.approx(share - 0.02)
    assert editor._split is not None  # (still previewed)
    editor.on_key('Escape', target)
    assert bound('Enter') is None and bound('Escape') is previous

    # leaving the tool discards the preview
    _shift_click(editor, target, (5, 10, 30))
    target.mode = 'paint'
    assert editor._split is None and bound('Enter') is None


def test_smoothed_cut(make_napari_viewer):
    """The cut is smoothed a little: a zigzag membrane is cut about straight."""

    image = np.full((60, 60), 100.0)
    rows = np.arange(60)
    zigzag = 30 + 3 * ((rows // 3) % 2) * np.where((rows // 6) % 2, 1, -1)
    for row, x in zip(rows, zigzag, strict=True):
        image[row, x : x + 2] = 1000
    image += np.random.default_rng(0).normal(0, 5, image.shape)
    labels = np.zeros((60, 60), dtype=np.uint32)
    labels[5:55, 10:50] = 1
    viewer = make_napari_viewer()
    target = viewer.add_labels(labels)
    editor = _synchronous(LabelEditor(viewer, image))
    editor.set_target(target)
    _click(editor.on_mouse_drag, target, (30, 15))
    _shift_click(editor, target, (30, 45))
    columns = editor.outline_mask(second=True)[5:55].argmax(axis=1)
    assert np.ptp(zigzag) == 6 and np.ptp(columns) <= 3
    assert np.all(target.data[5:55, 10:50] == 1)  # (only previewed)
    editor.close()


# --- where the cut lies --------------------------------------------------------------


def _flat(shape, seed=0):
    """A flat image (only noise): no boundaries."""

    return 100 + np.random.default_rng(seed).normal(0, 5, shape)


def _first_column(part):
    return int(np.nonzero(part.any(axis=0))[0].min())


def test_split_at_neck():
    """Without boundaries in the image, the cut goes through the narrowing of the
    label (the neck of a snowman), also with the clicks away from the centers."""

    y, x = np.mgrid[:60, :80]
    snowman = ((y - 30) ** 2 + (x - 20) ** 2 <= 15**2) | (
        (y - 30) ** 2 + (x - 42) ** 2 <= 9**2
    )
    sl = (slice(0, 60), slice(0, 80))
    for a, b in (((30, 20), (30, 42)), ((25, 12), (33, 45))):
        part_a, part_b = Splitter(
            _flat(snowman.shape), sl, snowman, [a], [b], (1, 1)
        ).split()
        assert 31 <= _first_column(part_b) <= 35  # (the neck: column 34)
        assert np.array_equal(part_a | part_b, snowman)


def test_split_off_background():
    """A part of a label in the background is cut off near the edge of the (bright)
    object (through the narrowing there)."""

    y, x = np.mgrid[:60, :80]
    nucleus = (y - 30) ** 2 + (x - 25) ** 2 <= 12**2
    image = np.where(nucleus, 1000.0, 100.0)
    image += np.random.default_rng(0).normal(0, 20, image.shape)
    label = nucleus | ((abs(y - 30) <= 8) & (x >= 25) & (x <= 60))
    sl = (slice(0, 60), slice(0, 80))
    part_a, part_b = Splitter(
        image, sl, label, [(30, 25)], [(30, 55)], (1, 1)
    ).split()
    assert part_a[nucleus].mean() > 0.9
    assert part_a[label & ~nucleus].sum() <= 5


def test_split_position():
    """The cut starts where the image and the shape say (at a membrane, also off
    center), and moves through every size in between (fraction: the share of part
    a): part a grows steadily (in one piece, keeping what it had)."""

    y, x = np.mgrid[:60, :80]
    rectangle = (y >= 20) & (y < 40) & (x >= 10) & (x < 70)
    sl = (slice(0, 60), slice(0, 80))
    image = _flat(rectangle.shape)
    splitter = Splitter(
        image, sl, rectangle, [(30, 25)], [(30, 55)], (1, 1)
    )
    assert splitter.neutral == pytest.approx(0.5, abs=0.05)  # (halfway)

    image[:, 50:52] = 1000  # (a membrane)
    splitter = Splitter(
        image, sl, rectangle, [(30, 25)], [(30, 60)], (1, 1)
    )
    assert _first_column(splitter.split()[1]) in (50, 51)  # (on the membrane)
    n = rectangle.sum()
    previous = np.zeros_like(rectangle)
    for fraction in np.linspace(0.05, 0.95, 19):
        part_a, part_b = splitter.split(fraction)
        assert abs(part_a.sum() - fraction * n) <= 0.01 * n
        assert np.array_equal(part_a | part_b, rectangle)
        assert not np.any(previous & ~part_a)
        assert ndi.label(part_a, structure=np.ones((3, 3)))[1] == 1
        previous = part_a


def test_preview_position(fragment):
    """Moving the split position updates the preview (the green part grows) without
    changing the labels; Enter applies what is shown. A new split starts where the
    image and the shape say."""

    viewer, editor = fragment
    target = editor.target_layer
    before = target.data.copy()
    changes = []
    editor.on_split_changed = lambda: changes.append(editor.splitting())
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _shift_click(editor, target, (5, 10, 30))
    assert changes == [True]
    assert editor.split_position == pytest.approx(
        0.5, abs=0.1
    )  # (at the membrane)
    green = editor.outline_mask().sum()
    editor.set_split_position(0.9)
    assert editor.outline_mask().sum() > green
    editor.set_split_position(0.1)
    assert editor.outline_mask().sum() < green
    assert np.array_equal(target.data, before)
    shown = editor.outline_mask(second=True)
    editor.on_key('Enter', target)
    assert np.array_equal(target.data == 8, shown)
    assert changes == [True, True, True, False]

    _click(editor.on_mouse_drag, target, (5, 10, 42))  # (label 3)
    _shift_click(editor, target, (5, 10, 46))
    assert editor.splitting()
    assert editor.split_position == pytest.approx(0.5, abs=0.15)


def test_preview_while_hidden(fragment):
    """Hiding the layer hides the previewed split (and unbinds Enter / Escape), and
    showing it shows the same preview again (also after an update of the outline
    while hidden)."""

    viewer, editor = fragment
    target = editor.target_layer
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _shift_click(editor, target, (5, 10, 30))
    editor.set_split_position(0.8)
    shown = editor.outline_mask(second=True).copy()
    target.visible = False
    assert not editor.preview_layer.visible
    assert target.keymap.get(coerce_keybinding('Enter')) is None
    editor._update_hover(force=True)  # (e.g. the timer of a change before)
    target.visible = True
    assert editor.splitting() and editor.preview_layer.visible
    assert editor.split_position == pytest.approx(0.8)
    assert np.array_equal(editor.outline_mask(second=True), shown)
    editor.on_key('Enter', target)
    assert np.array_equal(target.data == 8, shown)
