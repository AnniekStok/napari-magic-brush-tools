from contextlib import suppress
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pytest
from napari.layers import Labels
from napari.layers.labels._labels_mouse_bindings import draw
from napari.utils.key_bindings import coerce_keybinding
from scipy import ndimage as ndi

from napari_magic_brush_tools import brush as brush_module
from napari_magic_brush_tools import region_growing as rg
from napari_magic_brush_tools.editor import TOOL_MODES, LabelEditor
from napari_magic_brush_tools.fragment import Splitter
from napari_magic_brush_tools.keybindings import MORPH_TOOL


@pytest.fixture(autouse=True)
def _magic_tools(monkeypatch):
    """The editors of these tests use the magic brush tool of the mode of the layer:
    napari's paint brush and eraser are the snapped ones, pan / zoom is the
    fragment tool, unless the dilate / erode / smooth tool is picked (see
    test_controls for picking the tools)."""

    tools = {
        mode: tool for tool, mode in TOOL_MODES.items() if tool != MORPH_TOOL
    }

    def active_tool(self, layer=None):
        layer = layer or self.target_layer
        if layer is None:
            return None
        if self.tool == MORPH_TOOL and layer.mode == TOOL_MODES[MORPH_TOOL]:
            return MORPH_TOOL
        return tools.get(layer.mode)

    monkeypatch.setattr(LabelEditor, 'active_tool', active_tool)


SHAPE = (10, 20, 80)
CELLS = [
    (0, 19),
    (21, 39),
    (41, 58),
    (60, 78),
]  # x ranges between the membranes
BRUSH = 26  # (napari's brush size: a radius of 13.5 pixels)


def cell(i):
    """Slices of the (segmented part of the) i-th cell."""
    lo, hi = CELLS[i]
    return (slice(1, 9), slice(2, 18), slice(lo + 1, hi - 1))


def _data():
    """Four dark cells along x, separated by bright membranes (with some noise).
    Label 7 covers cells 0 and 1 (an undersegmentation), label 3 a part of cell 2,
    cell 3 is not labeled."""

    image = np.full(SHAPE, 100.0)
    for x in (19, 39, 58, 78):
        image[:, :, x : x + 2] = 1000
    # some noise, as in real images (perfectly flat regions give ties)
    image = (image + np.random.default_rng(0).normal(0, 5, SHAPE)).astype(
        np.uint16
    )
    labels = np.zeros(SHAPE, dtype=np.uint32)
    labels[1:9, 2:18, 1:38] = 7
    labels[1:9, 2:18, 42:47] = 3
    return image, labels


def _no_smoothing(monkeypatch):
    """The brush takes the grown region as it is (exact: see test_smoothing)."""

    monkeypatch.setattr(
        LabelEditor, '_smooth_stroke', lambda self, sl, take, *args: take
    )


@pytest.fixture
def setup(make_napari_viewer):
    image, labels = _data()
    viewer = make_napari_viewer()
    viewer.add_image(image, name='image')
    target = viewer.add_labels(labels, name='target')
    target.preserve_labels = True  # (see test_preserve_labels)
    target.brush_size = BRUSH
    target.n_edit_dimensions = 3  # (a ball: see test_n_edit_dimensions)
    editor = LabelEditor(viewer, image)
    _synchronous(editor)
    editor.set_target(target)
    return viewer, editor


def _synchronous(editor):
    """Update the outline right away after every change (not once quick changes
    stop: see test_quick_changes)."""

    editor._schedule_hover = lambda force=False, defer=False: (
        editor._update_hover(force=True)
    )
    return editor


def _atoms(event):
    """(time / first index, new value) of the (masked) atoms of a paint event."""

    return [
        (atom.slice_key[0].start, int(atom.new_value)) for atom in event.value
    ]


def _event(
    position, event_type='mouse_press', button=1, pos=(0, 0), modifiers=()
):
    return SimpleNamespace(
        position=position,
        view_direction=None,
        dims_displayed=[len(position) - 2, len(position) - 1],
        type=event_type,
        modifiers=modifiers,
        button=button,
        pos=pos,
    )


def _click(callback, layer, position, **kwargs):
    """Simulate a click with a mouse drag callback."""

    event = _event(position, **kwargs)
    gen = callback(layer, event)
    if gen is None:
        return
    try:
        next(gen)
        event.type = 'mouse_release'
        next(gen)
    except StopIteration:
        pass


def _drag(callback, layer, start, end, **kwargs):
    """Simulate a drag (by more than DRAG_THRESHOLD pixels on the screen) with a
    mouse drag callback."""

    event = _event(start, **kwargs)
    gen = callback(layer, event)
    if gen is None:
        return
    try:
        next(gen)
        event.type = 'mouse_move'
        event.pos = (50, 0)
        next(gen)
        event.type = 'mouse_release'
        event.position = end
        next(gen)
    except StopIteration:
        pass


def _hover(editor, position, layer=None):
    editor.on_mouse_move(
        layer or editor.target_layer, _event(position, 'mouse_move')
    )


def _brush(layer, positions, mode='paint'):
    """Click (one position) or drag with napari's paint brush or eraser."""

    layer.mode = mode
    event = _event(positions[0])
    gen = draw(layer, event)
    next(gen)
    for position in positions[1:]:
        event.type = 'mouse_move'
        event.position = position
        next(gen)
    event.type = 'mouse_release'
    with suppress(StopIteration):
        next(gen)


def _x_range(mask):
    x = np.nonzero(mask)[-1]
    return x.min(), x.max()


def test_overlay(setup):
    viewer, editor = setup
    overlay = editor.preview_layer
    assert overlay.data.dtype == np.uint8
    assert not overlay.data.any()
    assert viewer.layers[-1] is overlay
    assert overlay.blending == 'translucent_no_depth'
    assert viewer.layers.selection.active is editor.target_layer

    viewer.add_labels(np.zeros(SHAPE, dtype=np.uint8), name='new')
    editor._update_layer_list()
    assert viewer.layers[-1] is overlay
    layer_list = viewer.window._qt_viewer.layers
    hidden = [layer_list.isRowHidden(r) for r in range(len(viewer.layers))]
    assert hidden == [True, False, False, False]

    editor.close()
    assert overlay not in viewer.layers


def test_click_selects_label(setup):
    viewer, editor = setup
    target = editor.target_layer
    _click(editor.on_mouse_drag, target, (5, 10, 44))
    assert target.selected_label == 3

    # not with napari's tools
    target.mode = 'paint'
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    assert target.selected_label == 3


def test_paint(setup, monkeypatch):
    """The paint brush paints the region grown from the mouse up to the membranes,
    within the brush. It is outlined (in the color of the label) while hovering."""

    viewer, editor = setup
    _no_smoothing(monkeypatch)
    target = editor.target_layer
    target.mode = 'paint'
    target.selected_label = 9
    _hover(editor, (5, 10, 69))
    outline = editor.outline_mask()
    assert _x_range(outline) == (60, 77)  # between the membranes
    assert outline[5, 10, 69] and editor.preview_layer.visible
    assert np.allclose(editor._colors[0][:3], target.get_color(9)[:3])

    events = []
    target.events.paint.connect(
        lambda event: events.append(int(target.selected_label))
    )
    before = target.data.copy()
    _brush(target, [(5, 10, 69)])
    assert np.array_equal(target.data == 9, outline)
    assert events == [9]  # one paint event, with the selected label
    # the outline is the label now
    assert np.array_equal(editor.outline_mask(), outline)
    target.undo()
    assert np.array_equal(target.data, before)

    # no outline with other tools
    target.mode = 'pan_zoom'
    assert not editor.preview_layer.visible and not editor.outline_mask().any()


def test_erase(setup, monkeypatch):
    """The eraser erases the region grown from the mouse (within the label with
    preserve labels), outlined in red."""

    viewer, editor = setup
    _no_smoothing(monkeypatch)
    target = editor.target_layer
    target.selected_label = 7
    target.mode = 'erase'
    _hover(editor, (5, 10, 30))  # (cell 1, label 7)
    assert np.array_equal(editor._colors[0], [1.0, 0.0, 0.0, 1.0])
    erased = editor.outline_mask()
    assert _x_range(erased) == (21, 37)
    _brush(target, [(5, 10, 30)], mode='erase')
    assert np.mean(target.data[cell(1)] == 0) > 0.98
    assert np.all(target.data[cell(0)] == 7)
    # nothing left to erase there
    assert not editor.outline_mask().any() and not editor.preview_layer.visible


def test_drag(setup):
    """Dragging paints along the way (one undo step, one paint event)."""

    viewer, editor = setup
    target = editor.target_layer
    target.brush_size = 4
    target.selected_label = 9
    events = []
    target.events.paint.connect(events.append)
    _brush(target, [(5, 10, 62), (5, 10, 70), (5, 10, 76)])
    painted = target.data == 9
    assert painted[5, 10, 62:77].all()
    assert _x_range(painted)[0] >= 60 and _x_range(painted)[1] == 77
    assert painted.sum() > 30  # (not just the line)
    assert len(events) == 1
    target.undo()
    assert not np.any(target.data == 9)


def test_brush_follows_settings(setup):
    """The outline follows the brush size, the selected label, preserve labels and
    the tolerance."""

    viewer, editor = setup
    target = editor.target_layer
    target.mode = 'paint'
    target.selected_label = 3
    _hover(editor, (5, 10, 52))  # (cell 2, next to label 3)
    size = editor.outline_mask().sum()
    target.brush_size = 6
    assert editor.outline_mask().sum() < size
    target.brush_size = BRUSH
    assert editor.outline_mask().sum() == size

    # another label: not over label 3 (preserve labels)
    target.selected_label = 9
    assert not editor.outline_mask()[5, 10, 44]
    assert np.allclose(editor._colors[0][:3], target.get_color(9)[:3])
    target.preserve_labels = False
    assert editor.outline_mask()[5, 10, 44]
    target.preserve_labels = True
    assert not editor.outline_mask()[5, 10, 44]

    # tolerance
    editor.set_tolerance(1)  # (the plain brush: crosses the membranes)
    assert _x_range(editor.outline_mask())[1] > 60
    editor.set_tolerance(0.05)
    assert _x_range(editor.outline_mask())[1] < 58


def test_boundaries(setup):
    """For membranes, the outline reaches the middle of the bright membranes (into
    them, not up to them as for nuclei), and it follows the setting."""

    viewer, editor = setup
    target = editor.target_layer
    target.mode = 'paint'
    target.selected_label = 9
    _hover(editor, (5, 10, 69))  # (cell 3: x 60 to 77, membranes at 58 and 78)
    assert _x_range(editor.outline_mask()) == (60, 77)
    editor.set_boundary('membranes')
    low, high = _x_range(editor.outline_mask())
    assert low in (58, 59) and high in (78, 79)
    editor.set_boundary('nuclei')
    assert _x_range(editor.outline_mask()) == (60, 77)
    with pytest.raises(ValueError, match='boundary'):
        editor.set_boundary('dark lines')


def test_preserve_labels(setup):
    """Without preserve labels, the brush paints over other labels and the eraser
    erases all labels. With preserve labels, other labels are left alone."""

    viewer, editor = setup
    target = editor.target_layer
    target.data[1:9, 2:18, 60:78] = 9  # a label covering cell 3
    target.selected_label = 3

    _brush(target, [(5, 10, 66)])
    assert target.data[5, 10, 66] == 9
    target.preserve_labels = False
    _brush(target, [(5, 10, 66)])
    assert target.data[5, 10, 66] == 3
    target.undo()

    # the eraser erases label 9 too, but not with preserve labels
    _brush(target, [(5, 10, 66)], mode='erase')
    assert target.data[5, 10, 66] == 0
    target.undo()
    target.preserve_labels = True
    _brush(target, [(5, 10, 66)], mode='erase')
    assert target.data[5, 10, 66] == 9


def test_brush_snapped_while_editing(setup):
    """napari's paint brush and eraser are snapped while editing, the fill bucket
    stays napari's, and all are napari's again after. (The buttons: see
    test_controls.)"""

    viewer, editor = setup
    target = editor.target_layer
    assert '_draw' in target.__dict__

    target.selected_label = 9
    target.mode = 'fill'
    _brush(target, [(5, 10, 69)], mode='fill')
    # (napari's: all of the background, in the plane)
    assert np.all(target.data[5, :, 60:78] == 9)
    target.undo()

    editor.set_target(None)
    assert '_draw' not in target.__dict__
    target.n_edit_dimensions = 2
    _brush(target, [(5, 10, 69)])  # napari's own brush: a disk in the plane
    assert target.data[5, 10, 69] == 9 and target.data[4, 10, 69] == 0


def test_opacity(setup):
    """An opaque edited layer becomes translucent (0.7) while editing, a lower
    opacity is kept, and it is not set back afterwards. The overlay is
    opaque."""

    viewer, editor = setup
    target = editor.target_layer
    assert target.opacity == 0.7 and editor.preview_layer.opacity == 1
    editor.set_target(None)
    target.opacity = 1
    editor.set_target(target)
    assert target.opacity == 0.7
    editor.set_target(None)
    assert target.opacity == 0.7
    target.opacity = 0.3
    editor.set_target(target)
    assert target.opacity == 0.3


def test_outside_of_the_image(setup):
    """The mouse outside of the image (or a drag out of it) does nothing."""

    viewer, editor = setup
    target = editor.target_layer
    target.selected_label = 9
    before = target.data.copy()
    for mode in ('paint', 'erase', 'fill', 'pan_zoom'):
        for position in (
            (5, 10, -20),
            (5, -30, 40),
            (5, 25, 85),
            (5, 19.6, 40),
        ):
            target.mode = mode
            _hover(editor, position)
            if mode == 'pan_zoom':
                _click(editor.on_mouse_drag, target, position)
            else:
                _brush(target, [position], mode=mode)
    assert np.array_equal(target.data, before)
    assert target.selected_label == 9  # (not deselected by a click outside)
    _brush(target, [(5, 10, 70), (5, 10, 200)])  # (painted inside only)
    assert target.data[5, 10, 70] == 9
    assert editor.last_position is None and not editor.outline_mask().any()


def test_pen(setup):
    """A pen (without hover) only moves the outline while it touches, the outline
    stays where it is lifted, and touching with Shift / Command paints it, wherever
    the pen touches. The mouse does nothing with Shift / Command."""

    viewer, editor = setup
    target = editor.target_layer
    target.selected_label = 9
    pen = editor.pen
    pen.stylus = True
    before = target.data.copy()
    _brush(target, [(5, 10, 52), (5, 10, 69)])  # (a drag, cell 2 to cell 3)
    _brush(target, [(5, 10, 69)])
    assert np.array_equal(target.data, before)  # nothing painted
    outline = editor.outline_mask()
    assert _x_range(outline) == (60, 77)
    # the cursor jumps to the pen before it touches: the outline stays
    pen.near = True
    _hover(editor, (5, 10, 30))
    assert np.array_equal(editor.outline_mask(), outline)

    events = []
    target.events.paint.connect(events.append)
    pen.confirm = True
    _brush(target, [(5, 10, 30), (5, 10, 35)])  # (touches somewhere else)
    assert np.array_equal(target.data == 9, outline)
    assert np.all(target.data[cell(1)] == 7)
    assert len(events) == 1
    target.undo()

    # the mouse with Shift / Command does nothing, without paints (and the outline
    # follows the mouse again)
    pen.stylus = pen.near = False
    _brush(target, [(5, 10, 69)])
    assert np.array_equal(target.data, before)
    pen.confirm = False
    _hover(editor, (5, 10, 52))
    assert _x_range(editor.outline_mask())[1] < 58
    _brush(target, [(5, 10, 52)])
    assert target.data[5, 10, 52] == 9


def _key(widget, key):
    from qtpy.QtCore import QEvent, Qt
    from qtpy.QtGui import QKeyEvent
    from qtpy.QtWidgets import QApplication

    for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
        QApplication.sendEvent(
            widget, QKeyEvent(kind, key, Qt.KeyboardModifier.NoModifier)
        )


def test_pen_confirm_key(setup):
    """Command paints the outline of the pen, also while the pen touches
    the screen (one undo step for the touch), not the outline of the mouse."""

    from qtpy.QtCore import Qt

    viewer, editor = setup
    target = editor.target_layer
    canvas = viewer.window._qt_viewer.canvas.native
    target.selected_label = 9
    target.mode = 'paint'
    events = []
    target.events.paint.connect(events.append)
    announced = []  # (data events: the orthogonal views refresh on them)
    target.events.data.connect(announced.append)

    # the mouse: nothing
    _hover(editor, (5, 10, 69))
    _key(canvas, Qt.Key.Key_Control)
    assert not np.any(target.data == 9)

    # the pen, without lifting it: cell 3, Command, cell 2, Command
    editor.pen.stylus = True
    event = _event((5, 10, 69))
    gen = draw(target, event)
    next(gen)
    assert not np.any(target.data == 9)
    _key(canvas, Qt.Key.Key_Control)
    assert _x_range(target.data == 9) == (60, 77)
    assert len(announced) == 1 and events == []  # (before the pen is lifted)
    event.type = 'mouse_move'
    event.position = (5, 10, 52)
    next(gen)
    _key(canvas, Qt.Key.Key_Control)
    assert target.data[5, 10, 52] == 9
    event.type = 'mouse_release'
    with suppress(StopIteration):
        next(gen)
    assert len(events) == 1
    target.undo()
    assert not np.any(target.data == 9)

    # after lifting it
    _brush(target, [(5, 10, 69)])
    _key(canvas, Qt.Key.Key_Control)
    assert _x_range(target.data == 9) == (60, 77)


def test_pen_tracker(setup, qtbot):
    """Presses of a pen (with Control / Command) and of the mouse are told
    apart."""

    from qtpy.QtCore import QEvent, QPointF, Qt
    from qtpy.QtGui import QMouseEvent, QPointingDevice
    from qtpy.QtWidgets import QApplication

    viewer, editor = setup
    canvas = viewer.window._qt_viewer.canvas.native
    stylus = QPointingDevice(
        'pencil',
        1,
        QPointingDevice.DeviceType.Stylus,
        QPointingDevice.PointerType.Pen,
        QPointingDevice.Capability.Position,
        1,
        1,
    )

    def press(modifiers=Qt.KeyboardModifier.NoModifier, device=None):
        args = [
            QEvent.Type.MouseButtonPress,
            QPointF(5, 5),
            QPointF(5, 5),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            modifiers,
        ]
        if device is not None:
            args.append(device)
        QApplication.sendEvent(canvas, QMouseEvent(*args))

    press(Qt.KeyboardModifier.ControlModifier, stylus)
    assert editor.pen.stylus and editor.pen.confirm
    press(Qt.KeyboardModifier.ControlModifier)
    assert not editor.pen.stylus and editor.pen.confirm
    press(device=stylus)
    assert editor.pen.stylus and not editor.pen.confirm
    QApplication.sendEvent(
        QApplication.instance(), QEvent(QEvent.Type.TabletEnterProximity)
    )
    assert editor.pen.near
    editor.close()  # (stops following the events)
    press()
    assert editor.pen.stylus


def test_keys(setup):
    """The tolerance keys are bound while editing (in all modes, while the layer is
    visible): otherwise the bindings the layer had before work."""

    viewer, editor = setup
    target = editor.target_layer

    def bound(key):
        return target.keymap.get(coerce_keybinding(key))

    editor.set_target(None)
    # (another plugin)
    target.bind_key('.', lambda layer: None, overwrite=True)
    previous = bound('.')
    editor.set_target(target)
    assert editor._previous_keys['.'] is previous
    for mode in ('paint', 'erase', 'pan_zoom'):
        target.mode = mode
        assert bound(',') and bound('.') is not previous
    assert bound('d') is None and bound('[') is None  # (napari's own)
    target.visible = False
    assert bound(',') is None and bound('.') is previous
    target.visible = True
    editor.set_target(None)
    assert bound(',') is None and bound('.') is previous


def test_tolerance_keys(setup):
    """, and . change the relative tolerance by a step, from 0 to 1. A higher
    tolerance crosses weaker edges, at 1 the brush is plain."""

    viewer, editor = setup
    target = editor.target_layer
    target.mode = 'paint'  # (with the fragment tool: the stiffness)
    changes = []
    editor.on_tolerance_changed = changes.append
    assert editor.tolerance == 0.5
    editor.on_key('.', target)
    editor.on_key('.', target)
    editor.on_key(',', target)
    assert editor.tolerance == pytest.approx(0.5 + 0.05)
    assert len(changes) == 3
    for _ in range(30):
        editor.on_key(',', target)
    assert editor.tolerance == 0
    for _ in range(30):
        editor.on_key('.', target)
    assert editor.tolerance == 1

    editor.image[:, :, 68:70] = 500  # a dimmer wall through cell 3
    target.mode = 'paint'
    target.selected_label = 9
    editor.set_tolerance(0.5)
    _hover(editor, (5, 10, 66))
    assert _x_range(editor.outline_mask())[1] <= 69  # stops at the wall
    sizes = [editor.outline_mask().sum()]
    while editor.tolerance < 1:
        editor.on_key('.', target)
        sizes.append(editor.outline_mask().sum())
        assert sizes[-1] >= sizes[-2]
    assert _x_range(editor.outline_mask())[1] >= 70  # (crossed)
    # at 1, the plain brush (within the free pixels)
    assert editor.outline_mask().sum() == sizes[-1]
    radius = 13.5
    z, y, x = np.ogrid[: SHAPE[0], : SHAPE[1], : SHAPE[2]]
    ball = (z - 5) ** 2 + (y - 10) ** 2 + (x - 66) ** 2 <= radius**2
    free = (target.data == 0) | (target.data == 9)
    assert np.array_equal(editor.outline_mask(), ball & free)


def test_smoothing(make_napari_viewer):
    """The brush lightly smooths a label where it changes it: painting adds no thin
    spikes and fills a thin notch next to the change, erasing leaves no thin
    slivers and opens no thin slits. Round changes pass, and if nothing is left,
    the change is taken as it is (a click always does something)."""

    viewer = make_napari_viewer()
    shape = (60, 60)
    yy, xx = np.ogrid[:60, :60]
    distance = np.sqrt((yy - 30) ** 2 + (xx - 30) ** 2)
    disk = distance <= 12
    target = viewer.add_labels(np.zeros(shape, dtype=np.uint32))
    editor = LabelEditor(viewer, np.zeros(shape, dtype=np.uint16))
    editor.set_target(target)
    target.brush_size = 30  # (the full smoothing: see Brush._smooth_stroke)
    everywhere = (slice(0, 60), slice(0, 60))
    reach = np.ones(shape, dtype=bool)

    def smooth(label, take, grows):
        return editor._smooth_stroke(
            everywhere, take, lambda sl: label[sl], grows, reach
        )

    # painting a ring around the disk and a thin spike, next to a thin notch
    ring = (distance <= 13) & ~disk
    spike = np.zeros(shape, dtype=bool)
    spike[29, 42:56] = True
    notch = np.zeros(shape, dtype=bool)
    notch[30, 18:20] = True
    changed = smooth(disk & ~notch, ring | spike, True)
    assert changed[ring].mean() > 0.9
    assert not changed[29, 45:].any()
    assert changed[notch].all()
    assert not changed[distance > 14].any()

    # erasing its outer ring and a thin slit (it stays), or all but a thin sliver
    # (it goes too)
    inner_ring = disk & (distance > 11)
    slit = np.zeros(shape, dtype=bool)
    slit[30, 20:30] = True
    changed = smooth(disk, inner_ring | slit, False)
    assert changed[inner_ring].mean() > 0.9
    assert not changed[30, 22:30].any()
    assert not changed[distance < 10].any()
    assert np.array_equal(smooth(disk, disk & (xx != 30), False), disk)

    # a single pixel: taken as it is
    dot = np.zeros(shape, dtype=bool)
    dot[5, 5] = True
    assert np.array_equal(smooth(np.zeros(shape, dtype=bool), dot, True), dot)
    editor.close()


def test_smoothing_keeps_round_regions(setup, monkeypatch):
    """The smoothing does not shrink a region grown in a cell much."""

    viewer, editor = setup
    target = editor.target_layer
    target.mode = 'paint'
    target.selected_label = 9
    _hover(editor, (5, 10, 68))
    smoothed = editor.outline_mask().sum()
    _no_smoothing(monkeypatch)
    editor._update_hover(force=True)
    assert smoothed >= 0.9 * editor.outline_mask().sum()


def test_plain_brush(setup, monkeypatch):
    """At a tolerance of 1, the brush does not snap: napari's plain brush (a ball,
    within the free pixels), without region growing or smoothing."""

    viewer, editor = setup
    target = editor.target_layer
    target.mode = 'paint'
    target.selected_label = 9
    editor.set_tolerance(1)

    def fail(*args, **kwargs):
        raise AssertionError('not for the plain brush')

    monkeypatch.setattr(editor, '_smooth_stroke', fail)
    monkeypatch.setattr(brush_module, 'grow_to_edges', fail)
    _hover(editor, (5, 10, 44))  # (next to label 3, over the membrane at 39)
    z, y, x = np.ogrid[: SHAPE[0], : SHAPE[1], : SHAPE[2]]
    ball = (z - 5) ** 2 + (y - 10) ** 2 + (x - 44) ** 2 <= 13.5**2
    free = (target.data == 0) | (target.data == 9)  # (preserve labels)
    assert np.array_equal(editor.outline_mask(), ball & free)
    _brush(target, [(5, 10, 44)])
    assert np.array_equal(target.data == 9, ball & free)
    target.undo()
    # the eraser: the labels in the ball (with preserve labels: the selected one)
    target.mode = 'erase'
    target.selected_label = 3
    _hover(editor, (5, 10, 44))
    assert np.array_equal(editor.outline_mask(), ball & (target.data == 3))
    target.preserve_labels = False
    assert np.array_equal(editor.outline_mask(), ball & (target.data != 0))


def test_smooth_and_gradient():
    """The gradient magnitude in a box is that of the whole image (no edge
    effects), in intensity per pixel of the finest axis."""

    image = np.random.default_rng(1).normal(100, 30, SHAPE)
    whole = tuple(slice(0, n) for n in SHAPE)
    box = (slice(2, 9), slice(3, 17), slice(50, 75))
    spacing = (4.0, 1.0, 1.0)
    smooth, gradient = rg.smooth_and_gradient(image, box, spacing)
    all_smooth, all_gradient = rg.smooth_and_gradient(image, whole, spacing)
    assert np.allclose(smooth, all_smooth[box], atol=1e-3)
    assert np.allclose(gradient, all_gradient[box], atol=1e-3)
    # a ramp of 1 per pixel along z (4 world units): 1 / 4 per finest pixel
    ramp = np.broadcast_to(
        np.arange(SHAPE[0], dtype=float)[:, None, None], SHAPE
    )
    _, gradient = rg.smooth_and_gradient(ramp, box, spacing)
    assert np.allclose(gradient, 0.25, atol=1e-3)


def test_split_label(setup):
    viewer, editor = setup
    target = editor.target_layer

    # shift + click without a click in the same label first does nothing
    _click(editor.on_mouse_drag, target, (5, 10, 30), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies a split)
    assert np.all(target.data[1:9, 2:18, 1:38] == 7)

    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _click(editor.on_mouse_drag, target, (5, 10, 30), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies a split)
    assert np.all(target.data[cell(0)] == 7)
    assert np.all(target.data[cell(1)] == 8)
    assert set(np.unique(target.data)) == {0, 3, 7, 8}
    assert target.selected_label == 7

    # the second click may land on a bright spot: both parts grow equally before
    # snapping
    target.undo()
    editor.image[5, 10, 30] = 3000
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _click(editor.on_mouse_drag, target, (5, 10, 30), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies a split)
    assert np.all(target.data[cell(0)] == 7)
    assert np.all(target.data[cell(1)] == 8)

    # the larger part keeps the label, whichever is clicked first
    target.undo()
    target.data[1:9, 2:18, 30:38] = (
        0  # (the part in cell 1 is the smaller one)
    )
    _click(editor.on_mouse_drag, target, (5, 10, 25))
    _click(editor.on_mouse_drag, target, (5, 10, 10), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies a split)
    assert np.all(target.data[cell(0)] == 7)
    assert np.all(target.data[1:9, 2:18, 22:30] == 8)
    assert target.selected_label == 7

    # Shift + right click deletes the part of the second click (even the larger)
    target.undo()
    _click(editor.on_mouse_drag, target, (5, 10, 25))
    _click(
        editor.on_mouse_drag,
        target,
        (5, 10, 10),
        button=2,
        modifiers=('Shift',),
    )
    editor.on_key('Enter', target)  # (applies a split)
    assert not np.any(target.data[cell(0)])
    assert np.all(target.data[1:9, 2:18, 22:30] == 7)
    # (a right click without Shift does nothing)
    _click(editor.on_mouse_drag, target, (5, 10, 25))
    _click(editor.on_mouse_drag, target, (5, 10, 70), button=2)
    assert target.selected_label == 7


def test_split_nuclei():
    """Two bright nuclei in one label are split along the dark gap between them
    (not along the brightest line, as between cells with bright membranes)."""

    y, x = np.mgrid[:40, :60]
    image = np.full((40, 60), 100.0)
    image[(y - 20) ** 2 + (x - 18) ** 2 <= 12**2] = 1000
    image[(y - 20) ** 2 + (x - 42) ** 2 <= 10**2] = 1000
    image[20, 12:25] = 1500  # (a bright spot in a nucleus)
    image += np.random.default_rng(0).normal(0, 20, image.shape)
    mask = (image > 500) | ((x >= 28) & (x <= 34) & (abs(y - 20) <= 6))
    sl = (slice(0, 40), slice(0, 60))
    part_a, part_b = Splitter(
        image, sl, mask, [(20, 15)], [(20, 45)], (1, 1)
    ).split()
    assert np.all(part_a[:, :29][mask[:, :29]])
    assert np.all(part_b[:, 34:][mask[:, 34:]])
    assert np.all((part_a | part_b) == mask)


def test_merge_label(setup):
    """Click in a label, then Shift + click in another one: the fragment of the
    other label (its connected part) gets the first label. A (Shift +) drag does
    nothing."""

    viewer, editor = setup
    target = editor.target_layer
    events = []
    target.events.paint.connect(lambda event: events.append(_atoms(event)))
    target.data[1:9, 2:18, 50:55] = 3  # (a second fragment of label 3)
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _click(editor.on_mouse_drag, target, (5, 10, 44), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies a split)
    assert np.all(target.data[1:9, 2:18, 42:47] == 7)
    assert np.all(target.data[1:9, 2:18, 50:55] == 3)  # (another fragment)
    assert target.selected_label == 7
    assert len(events) == 1 and {value for _, value in events[0]} == {7}
    # more fragments: the first label stays clicked
    _click(editor.on_mouse_drag, target, (5, 10, 52), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies a split)
    assert not np.any(target.data == 3)
    target.undo()
    target.undo()
    assert np.all(target.data[1:9, 2:18, 42:47] == 3)

    # Shift + right click in another label does nothing
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _click(
        editor.on_mouse_drag,
        target,
        (5, 10, 44),
        button=2,
        modifiers=('Shift',),
    )
    editor.on_key('Enter', target)  # (applies a split)
    assert np.all(target.data[1:9, 2:18, 42:47] == 3)

    # a drag, with or without Shift, does nothing
    for modifiers in ((), ('Shift',)):
        _drag(
            editor.on_mouse_drag,
            target,
            (5, 10, 44),
            (5, 10, 10),
            modifiers=modifiers,
        )
        assert np.all(target.data[1:9, 2:18, 1:38] == 7)


def test_paint_events(setup):
    """Each write of a split is a paint event with one value, the selected label
    while it is written (as with napari's paint tools, e.g. for
    napari-track-edit)."""

    viewer, editor = setup
    target = editor.target_layer
    events = []

    def on_paint(event):
        values = {value for _, value in _atoms(event)}
        events.append((int(target.selected_label), values))

    target.events.paint.connect(on_paint)
    # split, split-delete
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _click(editor.on_mouse_drag, target, (5, 10, 30), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies a split)
    assert events == [(8, {8})]
    _click(editor.on_mouse_drag, target, (5, 10, 44))  # (label 3)
    _click(
        editor.on_mouse_drag,
        target,
        (5, 10, 46),
        button=2,
        modifiers=('Shift',),
    )
    editor.on_key('Enter', target)  # (applies a split)
    assert events[-1] == (0, {0})
    assert target.selected_label == 3


def test_scale_change(setup):
    """The editor follows a change of the pixel size of the edited layer."""

    viewer, editor = setup
    target = editor.target_layer
    target.scale = (4, 1, 1)
    assert tuple(editor.preview_layer.scale) == (4, 1, 1)
    # the brush is a flat ellipsoid in pixels
    target.mode = 'paint'
    target.selected_label = 9
    _hover(editor, (20, 10, 69))  # (world coordinates: z = 5)
    z = np.nonzero(editor.outline_mask())[0]
    assert z.min() >= 5 - 13.5 / 4 and z.max() <= 5 + 13.5 / 4


def test_anisotropic_brush():
    """With a coarser z resolution, regions are spheres in world units: flat
    ellipsoids in pixels, which reach the brush circle in the plane of the mouse."""

    rng = np.random.default_rng(0)
    image = rng.normal(0, 1, (30, 120, 120))
    # texture without edges: the region is only limited by the brush
    image = 100 + 800 * ndi.gaussian_filter(image, (0.7, 3, 3))
    image += rng.normal(0, 5, image.shape)
    center = (15, 60, 60)
    for spacing in ((1, 1, 1), (4, 1, 1)):
        sl, mask = rg.grow_to_edges(image, center, 20, spacing, 0.5)
        coords = np.nonzero(mask)
        z = coords[0] + sl[0].start - center[0]
        assert np.abs(z).max() <= 20 / spacing[0]
        # in the plane of the mouse, it fills (most of) the circle of the brush
        plane = mask[center[0] - sl[0].start]
        yy, xx = np.ogrid[sl[1], sl[2]]
        disk = (yy - 60) ** 2 + (xx - 60) ** 2 <= 20**2
        assert plane[disk].mean() > 0.85


def _blurred_disc(radius=12, blur=3.0):
    """A bright disc with a blurred edge (as in a microscope), with some noise."""

    yy, xx = np.ogrid[:80, :80]
    disc = ((yy - 40) ** 2 + (xx - 40) ** 2 <= radius**2).astype(float)
    image = 100 + 1000 * ndi.gaussian_filter(disc, blur)
    return image + np.random.default_rng(0).normal(0, 5, image.shape)


def _radius(sl, mask, center=(40, 40)):
    """The largest distance of the region from center."""

    yy, xx = np.nonzero(mask)
    return np.hypot(
        yy + sl[0].start - center[0], xx + sl[1].start - center[1]
    ).max()


def test_edge_position():
    """The region ends at the steepest point of a blurred edge (half-way: the
    radius of the disc), or further out, down the edge (and not into the
    background)."""

    image = _blurred_disc()
    radii = []
    for edge in (0, 0.3, 0.6, 0.9):
        sl, mask = rg.grow_to_edges(
            image, (40, 40), 30, (1, 1), 0.5, edge=edge
        )
        radii.append(_radius(sl, mask))
    assert abs(radii[0] - 12) <= 1
    assert radii == sorted(radii) and len(set(radii)) == 4
    assert radii[-1] < 12 + 3 * 3  # (the foot of the edge)

    # no step edge: a bright membrane between two dark regions stays the edge
    image = np.full((60, 60), 100.0)
    image[:, 29:31] = 1000
    image = ndi.gaussian_filter(image, 1.5)
    image += np.random.default_rng(0).normal(0, 5, image.shape)
    regions = [
        rg.grow_to_edges(image, (30, 15), 20, (1, 1), 0.5, edge=e)[1]
        for e in (0, 0.9)
    ]
    assert np.array_equal(*regions)


def _thick_membrane(width=3.0):
    """Two dark cells, with a thick, blurred bright membrane between them at x 30
    (a Gaussian profile: its crest at x 30)."""

    x = np.arange(60)
    image = 100 + 900 * np.exp(-((x - 30) ** 2) / (2 * width**2))
    image = np.tile(image, (60, 1))
    return image + np.random.default_rng(0).normal(0, 5, image.shape)


def _right_end(sl, mask, row=30):
    """The last x of the region in a row."""

    return int(np.nonzero(mask[row - sl[0].start])[0].max()) + sl[1].start


def test_membranes():
    """For nuclei, the region ends on the inner side of a thick bright membrane
    (at a ridge of the gradient magnitude: its steepest point), for membranes in
    its middle (the crest of the intensity), from either side."""

    image = _thick_membrane()
    sl, mask = rg.grow_to_edges(image, (30, 12), 25, (1, 1), 0.5, edge=0.4)
    assert _right_end(sl, mask) <= 27
    sl, mask = rg.grow_to_edges(
        image, (30, 12), 25, (1, 1), 0.5, edge=0.4, membranes=True
    )
    assert abs(_right_end(sl, mask) - 30) <= 1
    # from the other side
    sl, mask = rg.grow_to_edges(
        image[:, ::-1], (30, 12), 25, (1, 1), 0.5, membranes=True
    )
    assert abs(_right_end(sl, mask) - 29) <= 1


def test_seed_on_edge():
    """A click on texture or on an edge (not flat) grows from the flat part that
    the steepest descent leads to: not just the clicked pixel."""

    image = _blurred_disc()
    sl, mask = rg.grow_to_edges(image, (40, 52), 30, (1, 1), 0.2)
    assert mask.sum() > 100
    assert mask[40 - sl[0].start, 52 - sl[1].start]  # (the clicked pixel)


# --- time points / channels --------------------------------------------------------


def test_time_points(make_napari_viewer):
    """With a leading (time) axis, the brush and split only edit the current time
    point: the region does not grow along time."""

    image, labels = _data()
    viewer = make_napari_viewer()
    image4 = da.from_array(np.stack([image, image]))  # (lazy: per time point)
    viewer.add_image(image4, name='image')
    target = viewer.add_labels(np.stack([labels, labels]), name='target')
    target.brush_size = BRUSH
    viewer.dims.set_current_step(0, 1)
    target.n_edit_dimensions = 3
    editor = _synchronous(LabelEditor(viewer, image4))
    editor.set_target(target)
    assert editor.plane == (1,) and editor.image.shape == SHAPE
    assert editor.preview_layer.data.shape == SHAPE

    events = []
    target.events.paint.connect(events.append)
    target.mode = 'paint'
    target.selected_label = 9
    _hover(editor, (1, 5, 10, 69))
    assert _x_range(editor.outline_mask()) == (60, 77)
    _brush(target, [(1, 5, 10, 69)])
    assert _x_range(target.data[1] == 9) == (60, 77)
    assert not np.any(target.data[0] == 9)
    times = {t for t, _ in _atoms(events[0])}
    assert times == {1}  # (one time point per paint event)

    # another time point: the outline goes, the image follows
    editor.image[:, :, 68:70] = 500  # (a wall in time point 1 only)
    viewer.dims.set_current_step(0, 0)
    assert editor.plane == (0,) and editor.image[5, 10, 69] < 500
    _hover(editor, (0, 5, 10, 69))
    _brush(target, [(0, 5, 10, 69)])
    assert _x_range(target.data[0] == 9) == (60, 77)

    # split in the current time point
    target.mode = 'pan_zoom'
    _click(editor.on_mouse_drag, target, (0, 5, 10, 10))
    _click(editor.on_mouse_drag, target, (0, 5, 10, 30), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies a split)
    assert np.all(target.data[0][cell(1)] == 10)
    assert np.all(target.data[1][cell(1)] == 7)


# --- labels that are not numpy arrays ------------------------------------------------


def _edit_all(viewer, target, image):
    """Paint (label 9 in cell 3), erase (label 3) and split (label 7): returns the
    paint events."""

    events = []
    target.events.paint.connect(events.append)
    editor = _synchronous(LabelEditor(viewer, image))
    editor.set_target(target)
    target.preserve_labels = False
    target.brush_size = BRUSH
    target.n_edit_dimensions = 3
    target.selected_label = 9
    _hover(editor, (5, 10, 69))
    _brush(target, [(5, 10, 69)])
    _brush(target, [(5, 10, 44)], mode='erase')
    target.mode = 'pan_zoom'
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _click(editor.on_mouse_drag, target, (5, 10, 30), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies a split)
    editor.close()
    return events


def test_dask_labels(make_napari_viewer):
    """Labels in a dask array are edited too (written box by box), with the same
    paint events and undo."""

    image, labels = _data()
    viewer = make_napari_viewer()
    viewer.add_image(image)
    data = da.from_array(labels.copy(), chunks=(5, 10, 40))
    target = viewer.add_labels(data, name='target')
    events = _edit_all(viewer, target, image)
    result = np.asarray(target.data)
    assert isinstance(target.data, da.Array)
    assert _x_range(result[5] == 9) == (60, 77)
    assert not np.any(result == 3)
    assert np.all(result[cell(1)] == 10) and np.all(result[cell(0)] == 7)
    assert len(events) == 3  # paint, erase, split
    target.undo()  # (the split)
    assert np.all(np.asarray(target.data)[cell(1)] == 7)


class ReadOnlyArray:
    """A read-only array (no __setitem__), like napari-track-edit's
    LazyArrayWrapper."""

    def __init__(self, data):
        self._data = data

    shape = property(lambda self: self._data.shape)
    dtype = property(lambda self: self._data.dtype)
    ndim = property(lambda self: self._data.ndim)
    size = property(lambda self: self._data.size)

    def __len__(self):
        return len(self._data)

    def __getitem__(self, index):
        return self._data[index]

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self._data, dtype=dtype)

    def max(self):
        return self._data.max()


class PaintEventLabels(Labels):
    """Labels on read-only data that only follow the paint events, like
    napari-track-edit's ContourLabels: the paint is not written back (but applied
    by the 'backend', on the event)."""

    def _paint_region_with_mask(
        self,
        slice_key,
        mask,
        new_label,
        dims_to_paint,
        refresh=True,
        region_data=None,
    ):
        extra = tuple(d for d in range(self.ndim) if d not in dims_to_paint)
        if extra:
            mask = np.expand_dims(mask, extra)
        region = np.array(self.data[slice_key])
        self._apply_mask_to_data(region, mask, new_label, slice_key)


def test_read_only_labels(make_napari_viewer):
    """Labels whose layer only follows the paint events (e.g. napari-track-edit) get
    a paint event for every edit, with the selected label as the value written (and
    the layer's new label for a split)."""

    image, labels = _data()
    viewer = make_napari_viewer()
    viewer.add_image(image)
    backend = labels.copy()
    target = PaintEventLabels(ReadOnlyArray(backend), name='target')
    viewer.add_layer(target)
    values = []

    def apply(event):  # (the backend)
        # (napari-track-edit writes 0 with the eraser, else the selected label)
        value = 0 if target.mode == 'erase' else int(target.selected_label)
        values.append({value} | {a.new_value for a in event.value})
        for atom in event.value:
            region = backend[atom.slice_key]
            if atom.mask is None:
                region[:] = atom.new_value
            else:
                region[atom.mask] = atom.new_value
        target.events.data(value=target.data)  # (napari-track-edit: refresh)

    target.events.paint.connect(apply)
    events = _edit_all(viewer, target, image)
    assert len(events) == 3
    assert values == [{9}, {0}, {10}]
    assert _x_range(backend[5] == 9) == (60, 77)
    assert not np.any(backend == 3)
    assert np.all(backend[cell(1)] == 10) and np.all(backend[cell(0)] == 7)


# --- n edit dims, quick changes, navigate & edit -------------------------------------


def test_n_edit_dimensions(setup):
    """The brush spans napari's 'n edit dims': 2 is the displayed plane (of the view
    under the mouse), 3 a ball (never more than the edited image)."""

    viewer, editor = setup
    target = editor.target_layer
    target.mode = 'paint'
    target.selected_label = 9
    target.n_edit_dimensions = 2
    _hover(editor, (5, 10, 69))
    z, y, x = np.nonzero(editor.outline_mask())
    assert set(z) == {5} and _x_range(editor.outline_mask()) == (60, 77)
    _brush(target, [(5, 10, 69)])
    assert set(np.nonzero(target.data == 9)[0]) == {5}
    target.undo()

    # another plane displayed (as in an orthogonal view): z and x
    viewer.dims.order = (1, 0, 2)
    _hover(editor, (5, 10, 69))
    z, y, x = np.nonzero(editor.outline_mask())
    assert set(y) == {10} and len(set(z)) > 1

    target.n_edit_dimensions = 4  # (all of the edited image: a ball)
    z, y, x = np.nonzero(editor.outline_mask())
    assert len(set(y)) > 1 and len(set(z)) > 1


def test_split_merge_n_edit_dimensions(setup):
    """With 2D n edit dims, the fragment tool splits and merges in the plane of the
    (second) click only: the displayed plane of the view clicked in."""

    viewer, editor = setup
    target = editor.target_layer
    target.n_edit_dimensions = 2
    z, y, x = cell(1)
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _click(editor.on_mouse_drag, target, (5, 10, 30), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies a split)
    assert np.all(target.data[5, y, x] == 8)
    assert np.all(target.data[1:5, y, x] == 7)
    assert np.all(target.data[6:9, y, x] == 7)
    assert np.all(target.data[(z, y, *cell(0)[2:])] == 7)

    # merge: only the fragment in the plane
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _click(editor.on_mouse_drag, target, (5, 10, 44), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies a split)
    assert np.all(target.data[5, 2:18, 42:47] == 7)
    assert np.all(target.data[4, 2:18, 42:47] == 3)
    target.undo()
    target.undo()

    # another plane displayed (as in an orthogonal view): z and x, at y = 10 (the
    # first click is taken into the plane of the second)
    viewer.dims.order = (1, 0, 2)
    _click(editor.on_mouse_drag, target, (5, 4, 10))
    _click(editor.on_mouse_drag, target, (3, 10, 30), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies a split)
    assert np.all(target.data[z, 10, x] == 8)
    assert np.all(target.data[z, 9, x] == 7)
    assert np.all(target.data[z, 11, x] == 7)


def test_plane_gradient(make_napari_viewer):
    """A 2D brush finds the edges of the plane only: a moving object (in TYX data,
    or another object in the next z slice) does not make edges across planes."""

    image = np.zeros((3, 60, 60), dtype=np.float32)
    yy, xx = np.ogrid[:60, :60]
    for t, cy in enumerate((30, 30, 22)):  # (a disc, moving up after t = 1)
        image[t][(yy - cy) ** 2 + (xx - 30) ** 2 <= 10**2] = 100
    viewer = make_napari_viewer()
    target = viewer.add_labels(np.zeros(image.shape, dtype=np.uint32))
    editor = _synchronous(LabelEditor(viewer, image))
    editor.set_target(target)
    target.mode = 'paint'
    target.selected_label = 1
    target.brush_size = 40
    target.n_edit_dimensions = 2
    viewer.dims.current_step = (1, 30, 30)
    _hover(editor, (1, 30, 30))
    t, y, x = np.nonzero(editor.outline_mask())
    assert set(t) == {1}
    # the disc of time point 1 (rows and columns 20 to 40; with the changes in time
    # as edges, it was shifted up, from row 17)
    assert (y.min(), y.max()) == (20, 40)
    assert (x.min(), x.max()) == (20, 40)
    editor.close()


def test_quick_changes(make_napari_viewer, qtbot, monkeypatch):
    """Quick changes of the brush size (or tolerance) update the outline right away
    once, then once they stop."""

    image, labels = _data()
    viewer = make_napari_viewer()
    target = viewer.add_labels(labels)
    editor = LabelEditor(viewer, image)
    editor.set_target(target)
    target.mode = 'paint'
    target.selected_label = 9
    _hover(editor, (5, 10, 69))
    qtbot.wait(150)
    regions = []
    brush_region = editor._brush_region
    monkeypatch.setattr(
        editor,
        '_brush_region',
        lambda *args: regions.append(args) or brush_region(*args),
    )
    for size in range(12, 32, 2):
        target.brush_size = size
    editor.on_key('.', target)
    assert len(regions) == 1  # (the first change)
    qtbot.waitUntil(lambda: len(regions) == 2, timeout=1000)
    qtbot.wait(150)
    assert len(regions) == 2
    assert editor._hover[0] == editor._brush_key((5, 10, 69), 9)
    editor.close()


def test_claims_shortcut(setup, qtbot):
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
    assert not override(Qt.Key.Key_D)  # (not the editor's)
    target.mode = 'pan_zoom'
    assert override(Qt.Key.Key_Comma)
    assert not override(Qt.Key.Key_Comma, Qt.KeyboardModifier.ShiftModifier)
    # not in other widgets, nor for another layer
    assert not editor._claims_shortcut(viewer.window._qt_window, None)
    viewer.layers.selection.active = viewer.layers['image']
    assert not override(Qt.Key.Key_Comma)


def test_claim_press(setup, qtbot):
    """Clicks of the fragment tool are not passed on to the later drag callbacks of
    the layer (e.g. of napari-track-edit, which would center on the clicked label),
    clicks with Ctrl/Cmd or Alt are, and they leave the editor alone."""

    from napari.utils.interactions import (
        mouse_press_callbacks,
        mouse_release_callbacks,
    )

    viewer, editor = setup
    target = editor.target_layer
    target.mode = 'pan_zoom'
    others = []
    target.mouse_drag_callbacks.append(lambda layer, event: others.append(1))

    def click(position, **kwargs):
        event = _event(position, **kwargs)
        event.handled = False
        mouse_press_callbacks(target, event)
        event.type = 'mouse_release'
        mouse_release_callbacks(target, event)
        qtbot.wait(5)

    click((5, 10, 10))
    assert others == [] and target.selected_label == 7  # (claimed)
    click((5, 10, 30), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies the split)
    assert others == []  # (claimed)
    assert np.all(target.data[cell(1)] == 8)
    before = target.data.copy()
    for modifier in ('Control', 'Alt'):
        click((5, 10, 30), modifiers=(modifier,))
    assert others == [1, 1]  # (passed on)
    assert target.selected_label == 7 and np.array_equal(target.data, before)
