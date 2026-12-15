"""PARKED: the tests of dilate / erode / smooth (D), as they were in test_editor.py
(see napari_magic_brush_tools/dilate_erode_smooth.py). Skipped while D is not part
of the editor."""

import pytest

pytest.skip(
    'dilate / erode / smooth are parked (dilate_erode_smooth.py)',
    allow_module_level=True,
)

import numpy as np  # noqa: E402
from napari.utils.key_bindings import coerce_keybinding  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from napari_magic_brush_tools.dilate_erode_smooth import (  # noqa: E402
    DILATE,
    SMOOTH_KEY,
    UNDO_BUTTON,
)
from napari_magic_brush_tools.editor import (  # noqa: E402
    GREEN,
    HOVER_DELAY,
    LabelEditor,
)
from tests.test_editor import (  # noqa: E402
    _atoms,
    _click,
    _data,
    _hover,
)


def test_dilate_keys(setup):
    """The tolerance and stiffness keys are bound while editing, D only in pan /
    zoom mode, [ ] \\ Enter Escape only after D: otherwise napari's own shortcuts
    work (e.g. [ and ] for the paint brush), or the bindings the layer had before."""

    viewer, editor = setup
    target = editor.target_layer

    def bound(key):
        return target.keymap.get(coerce_keybinding(key))

    editor.set_target(None)
    # (another plugin)
    target.bind_key(SMOOTH_KEY, lambda layer: None, overwrite=True)
    editor.set_target(target)
    target.mode = 'paint'
    assert bound(',') and bound('.') and bound(';') and bound("'")
    assert bound('[') is None and bound('d') is None
    target.mode = 'pan_zoom'
    assert bound('d') and bound('[') is None
    previous = bound(SMOOTH_KEY)
    assert (
        previous is not None and previous is editor._previous_keys[SMOOTH_KEY]
    )
    _hover(editor, (5, 10, 44))
    editor.on_key('d', target)
    assert bound('[') and bound('Enter') and bound(SMOOTH_KEY) is not previous
    editor.on_key('Escape', target)
    assert bound('[') is None and bound(SMOOTH_KEY) is previous
    target.visible = False
    assert bound(',') is None
    target.visible = True
    editor.set_target(None)
    assert bound(',') is None and bound(SMOOTH_KEY) is previous


def test_dilate_claims_shortcut(setup, qtbot):
    """While its keys are bound, the editor claims them in the canvas: other
    shortcuts (e.g. of other plugins) do not fire."""

    from qtpy.QtCore import QEvent, Qt
    from qtpy.QtGui import QKeyEvent

    viewer, editor = setup
    target = editor.target_layer
    canvas = viewer.window._qt_viewer.canvas.native

    def override(key, modifiers=Qt.KeyboardModifier.NoModifier):
        event = QKeyEvent(QEvent.Type.ShortcutOverride, key, modifiers)
        return editor.pen.eventFilter(canvas, event) and event.isAccepted()

    target.mode = 'paint'
    assert override(Qt.Key.Key_Period)  # (the tolerance)
    assert not override(Qt.Key.Key_D)  # (only in pan / zoom)
    target.mode = 'pan_zoom'
    assert override(Qt.Key.Key_D)
    assert not override(Qt.Key.Key_D, Qt.KeyboardModifier.ShiftModifier)
    assert not override(Qt.Key.Key_Backslash)  # (only after D)
    _hover(editor, (5, 10, 44))
    editor.on_key('d', target)
    assert override(Qt.Key.Key_Backslash) and override(Qt.Key.Key_Return)
    # not in other widgets, nor for another layer
    assert not editor._claims_shortcut(viewer.window._qt_window, None)
    viewer.layers.selection.active = viewer.layers['image']
    assert not override(Qt.Key.Key_Backslash)


def test_dilate_paint_events(setup):
    """Each write of D and split is a paint event with one value, the selected
    label while it is written (as with napari's paint tools, e.g. for
    napari-track-edit). The writes of D are one undo step."""

    viewer, editor = setup
    target = editor.target_layer
    events = []

    def on_paint(event):
        values = {value for _, value in _atoms(event)}
        events.append((int(target.selected_label), values))

    target.events.paint.connect(on_paint)
    target.data[1:9, 2:18, 30:38] = 0
    target.data[1:9, 9, 30:38] = 7  # a thin protrusion of label 7
    before = target.data.copy()
    # D: smoothing removes the protrusion and fills the corners (two values)
    _hover(editor, (5, 10, 10))
    editor.stiffness = 1
    editor.on_key('d', target)
    editor.on_key(']', target)
    editor.on_key(SMOOTH_KEY, target)
    editor.on_key('Enter', target)
    assert events == [(0, {0}), (7, {7})]
    target.undo()
    assert np.array_equal(target.data, before)

    # split, split-delete
    events.clear()
    target.data[:] = _data()[1]
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _click(editor.on_mouse_drag, target, (5, 10, 30), modifiers=('Shift',))
    assert events == [(8, {8})]
    _click(editor.on_mouse_drag, target, (5, 10, 44))  # (label 3)
    _click(
        editor.on_mouse_drag,
        target,
        (5, 10, 46),
        button=2,
        modifiers=('Shift',),
    )
    assert events[-1] == (0, {0})
    assert target.selected_label == 3


def test_dilate_erode_smooth(setup):
    """D, then ] / [ dilate the label into the background / erode it where it
    faces the background by a pixel, \\ smooths it: other labels and the
    interfaces with them stay."""

    viewer, editor = setup
    target = editor.target_layer
    target.data[:] = 0
    target.data[:, 5:15, 30:40] = 3
    target.data[:, 5:15, 40:50] = 7  # (touching label 3 at x = 39 / 40)
    _hover(editor, (5, 10, 35))
    editor.on_key('d', target)
    assert editor.mode == DILATE and editor.label == 3
    assert np.array_equal(editor.overlay.colormap.color_dict[1], GREEN)
    assert np.array_equal(editor.outline_mask(), target.data == 3)

    # ] dilates into the background only
    editor.on_key(']', target)
    grown = editor.outline_mask()
    assert grown[5, 10, 29] and grown[5, 4, 35]
    assert grown.sum() > (target.data == 3).sum()
    assert not np.any(grown & (target.data == 7))
    editor.on_key('Escape', target)

    # [ erodes where the label faces the background (not along z: the image
    # border), the interface with label 7 stays
    editor.on_key('d', target)
    for _ in range(3):
        editor.on_key('[', target)
    shrunk = editor.outline_mask()
    assert not shrunk[5, 10, 32] and not shrunk[5, 7, 35]
    assert shrunk[5, 10, 33] and shrunk[0, 10, 35]
    assert np.all(shrunk[:, 8:12, 39])  # (the interface)
    # (steps are undone with the mouse back button)
    _click(editor.on_mouse_drag, target, (5, 10, 35), button=UNDO_BUTTON)
    assert editor.outline_mask().sum() > shrunk.sum()
    editor.on_key(']', target)
    final = editor.outline_mask()
    editor.on_key('Enter', target)
    assert np.array_equal(target.data == 3, final)
    assert np.all(target.data[:, 5:15, 40:50] == 7)

    # \\ smooths: a thin protrusion goes, the interface stays
    target.data[:] = 0
    target.data[:, 5:15, 30:40] = 3
    target.data[:, 5:15, 40:50] = 7
    target.data[:, 9, 20:30] = 3
    editor.stiffness = 1
    editor.on_key(SMOOTH_KEY, target)  # (only in D)
    assert editor.mode is None
    editor.on_key('d', target)
    editor.on_key(SMOOTH_KEY, target)
    smooth = editor.outline_mask()
    assert not smooth[5, 9, 22]
    assert np.all(smooth[:, 7:13, 33:40])
    assert not np.any(smooth & (target.data == 7))
    # D is discarded with another tool
    target.mode = 'paint'
    assert editor.mode is None


def test_smooth_large_radius(setup):
    """\\ with a large radius in 3D is fast (an FFT convolution)."""

    import time

    viewer, editor = setup
    target = editor.target_layer
    target.data[:] = 0
    target.data[:, 2:18, 10:70] = 3
    target.data[:, 9, 0:10] = 3
    editor.stiffness = 1
    _hover(editor, (5, 10, 35))
    editor.on_key('d', target)
    start = time.perf_counter()
    editor.on_key(SMOOTH_KEY, target)
    assert time.perf_counter() - start < 1
    assert not editor.outline_mask()[5, 9, 3]


def _disc_editor(viewer, label_radius):
    """A blurred bright disc of radius 12, and a label of label_radius in it."""

    yy, xx = np.ogrid[:60, :60]
    distance = np.sqrt((yy - 30) ** 2 + (xx - 30) ** 2)
    image = ndi.gaussian_filter((distance <= 12) * 100.0, 1)
    target = viewer.add_labels((distance <= label_radius).astype(np.uint32))
    editor = LabelEditor(viewer, image)
    editor.set_target(target)
    editor.last_position = (30, 30)
    return editor, target, distance


def test_dilate_snaps(make_napari_viewer):
    """] and [ stop at the edge of a cell: dilating does not leave it, eroding from
    outside does not enter it. With a tolerance of 1, they ignore the edges."""

    editor, target, distance = _disc_editor(make_napari_viewer(), 4)
    editor.on_key('d', target)
    for _ in range(20):
        editor.on_key(']', target)
    assert distance[editor.outline_mask()].max() < 14
    editor.on_key('Enter', target)

    target.data[:] = distance <= 25
    editor.on_key('d', target)
    for _ in range(20):
        editor.on_key('[', target)
    assert distance[editor.outline_mask()].max() > 11
    editor.on_key('Escape', target)

    target.data[:] = distance <= 4
    editor.tolerance = 1
    editor.on_key('d', target)
    for _ in range(20):
        editor.on_key(']', target)
    assert distance[editor.outline_mask()].max() > 20


def test_dilate_replays(make_napari_viewer, qtbot):
    """Changing the tolerance or stiffness redoes the D steps with the new setting
    (also the ones that do nothing with it, for the next change), and they can
    still be undone one by one."""

    editor, target, distance = _disc_editor(make_napari_viewer(), 4)
    editor.tolerance = 1
    editor.on_key('d', target)
    for _ in range(15):
        editor.on_key(']', target)
    plain = editor.outline_mask().copy()
    assert distance[plain].max() > 17

    def change(tolerance):
        editor.set_tolerance(tolerance)
        qtbot.wait(int(HOVER_DELAY * 2000))
        return editor.outline_mask().copy()

    assert distance[change(0.5)].max() < 14
    assert np.array_equal(change(1), plain)
    editor.undo_step()
    undone = editor.outline_mask().copy()
    assert undone.sum() < plain.sum()
    editor.on_key('Enter', target)
    assert np.array_equal(target.data == 1, undone)

    # the smoothing of a square follows the stiffness
    target.data[:] = 0
    target.data[15:45, 15:45] = 1
    editor.stiffness = 0.2
    editor.on_key('d', target)
    editor.on_key('\\', target)
    smoothed = editor.outline_mask().copy()
    editor.set_stiffness(1)
    qtbot.wait(int(HOVER_DELAY * 2000))
    assert editor.outline_mask().sum() < smoothed.sum()
    editor.set_stiffness(0.2)
    qtbot.wait(int(HOVER_DELAY * 2000))
    assert np.array_equal(editor.outline_mask(), smoothed)


def test_dilate_anisotropic(setup):
    """With a lower resolution along z, z takes a step only every few steps."""

    viewer, editor = setup
    editor.tolerance = 1  # (plain steps)
    target = editor.target_layer
    target.scale = (4, 1, 1)
    target.data[:] = 0
    target.data[5, 9:11, 68:70] = 3  # (the middle of cell 3: flat)
    target.selected_label = 3
    editor.on_key('d', target)
    for _ in range(4):
        editor.on_key(']', target)
    z = np.nonzero(editor.outline_mask())[0]
    x = np.nonzero(editor.outline_mask())[2]
    assert z.max() - z.min() == 2  # (one step along z)
    assert x.max() - x.min() >= 1 + 2 * 3


def test_dilate_preserve_labels(setup):
    """Without the layer's preserve labels, D dilates into other labels; without
    preserve interfaces, it erodes where the label faces them."""

    viewer, editor = setup
    target = editor.target_layer
    target.preserve_labels = False
    target.data[:] = 0
    target.data[:, 5:15, 30:40] = 3
    target.data[:, 5:15, 40:50] = 7
    _hover(editor, (5, 10, 35))
    editor.on_key('d', target)
    editor.on_key(']', target)
    grown = editor.outline_mask()
    assert grown[5, 10, 40] and grown[5, 10, 29]
    editor.on_key('Enter', target)
    assert target.data[5, 10, 40] == 3
    # (preserve interfaces: it does not shrink where it faces label 7)
    editor.on_key('d', target)
    editor.on_key('[', target)
    assert editor.outline_mask()[5, 10, 40]
    assert not editor.outline_mask()[5, 10, 29]  # (faces the background)
    editor.on_key('Escape', target)
    editor.preserve_interfaces = False
    editor.on_key('d', target)
    editor.on_key('[', target)
    assert not editor.outline_mask()[5, 10, 40]
