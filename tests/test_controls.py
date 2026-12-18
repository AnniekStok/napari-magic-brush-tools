import sys
from types import SimpleNamespace

import numpy as np
import pytest
from napari._qt.layer_controls.qt_labels_controls import QtLabelsControls
from napari.layers import Labels
from napari.utils.key_bindings import coerce_keybinding
from napari_orthogonal_views.ortho_view_manager import (
    _get_manager,
    delete_and_cleanup,
    show_orthogonal_views,
)
from qtpy.QtCore import QEvent, Qt
from qtpy.QtGui import QKeyEvent
from qtpy.QtWidgets import QApplication, QLabel

from napari_magic_brush_tools import get_tools, install, uninstall
from napari_magic_brush_tools.controls import TOOL_BUTTONS
from napari_magic_brush_tools.keybindings import (
    FRAGMENT_TOOL,
    MORPH_TOOL,
    PAINT_TOOL,
    shift_digit,
)
from tests.test_editor import (
    BRUSH,
    SHAPE,
    _brush,
    _click,
    _data,
    _event,
    _x_range,
)

ORTHO_HOOK = (
    'magic_brush_tools'  # (the name of the hook of the orthogonal views)
)
SHIFT = Qt.KeyboardModifier.ShiftModifier


@pytest.fixture
def viewer(make_napari_viewer, qtbot):
    image, labels = _data()
    viewer = make_napari_viewer(show=True)  # (lays out the docks)
    viewer.add_image(image, name='image')
    viewer.add_image(np.zeros((5, 20, 80)), name='other shape')
    target = viewer.add_labels(labels, name='target')
    target.brush_size = BRUSH
    target.n_edit_dimensions = 3
    yield viewer
    uninstall(viewer)
    delete_and_cleanup(viewer)
    qtbot.wait(50)  # (the orthogonal views clean up later)


def _controls(viewer, name='target'):
    """napari's controls of a layer."""

    return viewer.window._qt_viewer.controls.widgets[viewer.layers[name]]


def _link(viewer, name='target', image='image'):
    """Choose the image of a labels layer (it links right away)."""

    viewer.layers.selection.active = viewer.layers[name]
    panel = get_tools(viewer).panel
    panel.image_combo.setCurrentText(image)
    panel._link_chosen()  # (also if it was the current choice already)
    return panel, get_tools(viewer).editors[viewer.layers[name]]


def _unlink(viewer):
    """Remove the image (the panel links the active labels layer to an image of its
    shape right away): returns a function that adds it back."""

    image = viewer.layers['image']
    viewer.layers.remove(image)
    return lambda: viewer.add_image(image.data, name='image')


def _press(viewer, key, text='', modifiers=SHIFT):
    """Press a key in the canvas."""

    canvas = viewer.window._qt_viewer.canvas.native
    for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
        QApplication.sendEvent(canvas, QKeyEvent(kind, key, modifiers, text))


def test_install(viewer, qtbot):
    """The panel is a dock widget of its own, docked right above napari's dock of
    the layer controls (which stay napari's).
    It links the active labels layer to the first image of its shape right away,
    and keeps its size for other layers (empty). uninstall removes it."""

    qt_viewer = viewer.window._qt_viewer
    dock = qt_viewer.dockLayerControls
    install(viewer)
    tools = get_tools(viewer)
    panel = tools.panel
    qtbot.waitUntil(
        lambda: panel.dock is not None
        and panel.dock.geometry().bottom() < dock.geometry().top(),
        timeout=2000,
    )
    assert type(_controls(viewer)) is QtLabelsControls
    assert dock.widget() is qt_viewer.controls
    own = panel.dock
    assert own.widget() is panel
    window = viewer.window._qt_window
    assert window.dockWidgetArea(own) == window.dockWidgetArea(dock)
    assert own.geometry().bottom() < dock.geometry().top()
    assert panel._controls is _controls(viewer)
    items = [
        panel.image_combo.itemText(i) for i in range(panel.image_combo.count())
    ]
    assert items == ['image']
    target = viewer.layers['target']
    assert tools.editors[target].image_layer is viewer.layers['image']
    assert not panel.tool_row.isHidden()

    # empty for other layers, but as large
    height = own.height()
    viewer.layers.selection.active = viewer.layers['image']
    assert panel.box.isHidden() and panel.layer is None
    assert not own.isHidden() and own.height() == height
    viewer.layers.selection.active = target
    assert not panel.box.isHidden()

    uninstall(viewer)
    assert get_tools(viewer) is None and tools.editors == {}
    assert panel.dock is None
    assert '_draw' not in target.__dict__
    assert dock.widget() is qt_viewer.controls


def test_link(viewer):
    """Linked, the tolerance slider and the magic brush tools appear (with their
    icons); napari's paint brush stays plain, the snapped one snaps. Choosing
    another image links that one. Unlinked, only the dropdown is left."""

    install(viewer)
    target = viewer.layers['target']
    controls = _controls(viewer)
    panel, editor = _link(viewer)
    assert '_draw' in target.__dict__
    assert not panel.tool_row.isHidden()
    assert not panel.slider.isHidden()
    for tool, (icon, _) in TOOL_BUTTONS.items():
        style = panel.tool_buttons[tool].styleSheet()
        assert icon in style  # (only the icon: napari's style)
    assert controls.paint_button.styleSheet() == ''  # (napari's, unchanged)

    # napari's paint brush: plain (it crosses the membrane at x 58, 59)
    target.selected_label = 9
    editor.on_mouse_move(target, _event((5, 10, 69), 'mouse_move'))
    _brush(target, [(5, 10, 69)])
    assert _x_range(target.data == 9)[0] < 58
    assert editor.preview is None  # (no outline)
    target.undo()
    # the snapped one
    panel.tool_buttons['paint'].click()
    editor.on_mouse_move(target, _event((5, 10, 69), 'mouse_move'))
    assert editor.preview is not None
    _brush(target, [(5, 10, 69)])
    assert _x_range(target.data == 9) == (60, 77)
    target.undo()

    # another image
    viewer.add_image(viewer.layers['image'].data.copy(), name='copy')
    viewer.layers.selection.active = target
    panel, editor = _link(viewer, image='copy')
    assert editor.image_layer is viewer.layers['copy']
    assert list(get_tools(viewer).editors) == [target]

    # removing it links the other one, removing that one too unlinks
    viewer.layers.remove('copy')
    assert (
        get_tools(viewer).editors[target].image_layer is viewer.layers['image']
    )
    _unlink(viewer)
    assert get_tools(viewer).editors == {}
    assert editor.preview_layer not in viewer.layers
    assert '_draw' not in target.__dict__
    assert controls.paint_button.isChecked()  # (napari's tool of the mode)
    assert not panel.tool_buttons['paint'].isChecked()
    assert panel.tool_row.isHidden() and panel.slider.isHidden()
    assert not panel.image_combo.isHidden()


def test_tools(viewer):
    """The tool buttons join napari's button group: one tool is checked. napari's
    buttons pick napari's tools, also in the same mode."""

    install(viewer)
    target = viewer.layers['target']
    controls = _controls(viewer)
    panel, editor = _link(viewer)
    buttons = panel.tool_buttons
    assert all(b.group() is controls.button_group for b in buttons.values())

    buttons['erase'].click()
    assert target.mode == 'erase' and editor.tool == 'erase'
    assert buttons['erase'].isChecked()
    assert not controls.erase_button.isChecked()
    # napari's eraser (the same mode): plain
    controls.erase_button.click()
    assert target.mode == 'erase' and editor.tool is None
    assert controls.erase_button.isChecked()
    assert not buttons['erase'].isChecked()
    # another mode (napari's shortcuts, other plugins) leaves the magic tools
    buttons['paint'].click()
    assert buttons['paint'].isChecked() and editor.tool == 'paint'
    target.mode = 'fill'
    assert editor.tool is None and controls.fill_button.isChecked()
    assert not any(b.isChecked() for b in buttons.values())

    # another labels layer: its own controls (and linked too)
    other = viewer.add_labels(np.zeros(SHAPE, dtype=np.uint8), name='other')
    viewer.layers.selection.active = other
    assert panel.layer is other
    group = _controls(viewer, 'other').button_group
    assert all(b.group() is group for b in buttons.values())
    assert other in get_tools(viewer).editors
    assert not any(b.isChecked() for b in buttons.values())
    viewer.layers.selection.active = target
    assert all(b.group() is controls.button_group for b in buttons.values())


def test_tool_keys(viewer):
    """Shift + 1, 2, 3, 4 pick the snapped eraser, the snapped paint brush, the
    fragment tool and the dilate / erode / smooth tool; napari's shortcuts pick
    napari's tools (also in the same mode)."""

    install(viewer)
    target = viewer.layers['target']
    panel, editor = _link(viewer)
    _press(viewer, Qt.Key.Key_Exclam, '!')
    assert editor.tool == 'erase' and target.mode == 'erase'
    assert panel.tool_buttons['erase'].isChecked()
    _press(viewer, Qt.Key.Key_At, '@')
    assert editor.tool == 'paint' and target.mode == 'paint'
    _press(viewer, Qt.Key.Key_NumberSign, '#')
    assert editor.tool == 'fragment' and target.mode == 'pan_zoom'
    assert panel.tool_buttons['fragment'].isChecked()
    _press(viewer, Qt.Key.Key_Dollar, '$')
    assert editor.tool == MORPH_TOOL and target.mode == 'pan_zoom'
    assert panel.tool_buttons[MORPH_TOOL].isChecked()
    # napari's pan / zoom (6): the same mode, napari's tool
    _press(viewer, Qt.Key.Key_6, '6', Qt.KeyboardModifier.NoModifier)
    assert editor.tool is None and target.mode == 'pan_zoom'
    assert not panel.tool_buttons[MORPH_TOOL].isChecked()
    # only for the active layer
    viewer.layers.selection.active = viewer.layers['image']
    _press(viewer, Qt.Key.Key_Exclam, '!')
    assert editor.tool is None


def test_shift_digit():
    """Shift + digit, from the physical key (macOS, Windows) or the character."""

    def event(key, native=0, modifiers=SHIFT):
        return SimpleNamespace(
            modifiers=lambda: modifiers,
            key=lambda: key,
            nativeVirtualKey=lambda: native,
        )

    assert shift_digit(event(Qt.Key.Key_Exclam)) == 1
    assert shift_digit(event(Qt.Key.Key_QuoteDbl)) == 2  # (e.g. German)
    assert shift_digit(event(Qt.Key.Key_3)) == 3  # (e.g. French)
    plain = Qt.KeyboardModifier.NoModifier
    assert shift_digit(event(Qt.Key.Key_Exclam, modifiers=plain)) is None
    assert shift_digit(event(Qt.Key.Key_A)) is None
    if sys.platform == 'darwin':
        assert shift_digit(event(Qt.Key.Key_Exclam, native=0x13)) == 2
        assert shift_digit(event(Qt.Key.Key_Exclam, native=0x00)) == 1


def test_settings(viewer):
    """The slider sets the tolerance, follows its keys, and is kept when the layer
    is unlinked and linked again (its image removed and added back)."""

    install(viewer)
    panel, editor = _link(viewer)
    assert panel.slider.value() == pytest.approx(0.5)
    panel.slider.setValue(0.7)
    assert editor.tolerance == pytest.approx(0.7)
    editor.on_key('.', editor.target_layer)
    assert panel.slider.value() == pytest.approx(0.75)

    _unlink(viewer)()
    panel, editor = _link(viewer)
    assert editor.tolerance == pytest.approx(0.75)
    assert panel.slider.value() == pytest.approx(0.75)


def test_morph_tool(viewer):
    """With the dilate / erode / smooth tool, the slider sets the smoothness (also
    with its keys), and a 'preserve interfaces' checkbox replaces the mode switch;
    both are kept when the layer is linked again."""

    install(viewer)
    panel, editor = _link(viewer)
    checkbox = panel.interfaces_checkbox
    assert panel.mode_switch.isVisibleTo(panel)
    assert not checkbox.isVisibleTo(panel)
    panel.tool_buttons[MORPH_TOOL].click()
    assert editor.active_tool() == MORPH_TOOL
    assert panel.slider_label.text() == 'smoothness:'
    assert checkbox.isVisibleTo(panel) and checkbox.isChecked()
    assert not panel.mode_switch.isVisibleTo(panel)
    panel.slider.setValue(0.8)
    assert editor.smoothness == pytest.approx(0.8)
    assert editor.tolerance == pytest.approx(0.5)
    editor.on_key(',', editor.target_layer)
    assert panel.slider.value() == pytest.approx(0.75)
    checkbox.click()
    assert not editor.preserve_interfaces

    panel.tool_buttons[PAINT_TOOL].click()
    assert panel.slider_label.text() == 'tolerance:'
    assert panel.slider.value() == pytest.approx(0.5)
    assert panel.mode_switch.isVisibleTo(panel)
    assert not checkbox.isVisibleTo(panel)

    _unlink(viewer)()
    panel, editor = _link(viewer)
    assert editor.smoothness == pytest.approx(0.75)
    assert not editor.preserve_interfaces and not checkbox.isChecked()


def test_split_slider(viewer, qtbot):
    """With the fragment tool, a slider from 1 (green) to 2 (magenta) replaces the
    tolerance slider (and the mode switch is hidden): while a split is previewed, it
    moves the cut (also with , and .), starting where the image and the shape put
    it."""

    install(viewer)
    target = viewer.layers['target']
    panel, editor = _link(viewer)
    panel.tool_buttons[FRAGMENT_TOOL].click()
    assert not panel.slider.isVisibleTo(panel)
    assert panel.split_widget.isVisibleTo(panel)
    assert not panel.split_widget.isEnabled()  # (no split yet)
    assert not panel.mode_switch.isVisibleTo(panel)
    assert not panel.interfaces_checkbox.isVisibleTo(panel)
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _click(editor.on_mouse_drag, target, (5, 10, 30), modifiers=('Shift',))
    assert panel.split_widget.isEnabled()
    assert panel.split_slider.value() == round(100 * editor.split_position)
    assert 'rgb(0, 255, 0)' in panel.split_labels[0].styleSheet()
    assert 'rgb(255, 0, 255)' in panel.split_labels[1].styleSheet()
    green = editor.outline_mask().sum()
    panel.split_slider.setValue(90)
    assert editor.split_position == pytest.approx(0.9)
    qtbot.waitUntil(lambda: editor.outline_mask().sum() > green, timeout=2000)
    editor.on_key(',', target)
    assert panel.split_slider.value() == 88
    assert editor.tolerance == pytest.approx(0.5)
    editor.on_key('Escape', target)
    assert not panel.split_widget.isEnabled()

    panel.tool_buttons[PAINT_TOOL].click()
    assert panel.slider.isVisibleTo(panel)
    assert not panel.split_widget.isVisibleTo(panel)


def test_boundaries(viewer):
    """The boundary buttons (one checked, in the row of the tools, at its right) set
    what the boundaries are (nuclei or membranes), kept when the layer is unlinked
    and linked again; they only show while linked. They leave the tool as is."""

    install(viewer)
    panel, editor = _link(viewer)
    nuclei = panel.boundary_buttons['nuclei']
    membranes = panel.boundary_buttons['membranes']
    assert nuclei.isVisibleTo(panel)
    assert nuclei.isChecked() and not membranes.isChecked()
    assert editor.boundary == 'nuclei'
    panel.tool_buttons[PAINT_TOOL].click()
    membranes.click()
    assert editor.boundary == 'membranes'
    assert membranes.isChecked() and not nuclei.isChecked()
    assert editor.active_tool() == PAINT_TOOL
    assert panel.tool_buttons[PAINT_TOOL].isChecked()
    membranes.click()  # (stays checked)
    assert membranes.isChecked() and editor.boundary == 'membranes'

    # the switch: 'mode:', then the two joined buttons, at the right of the row
    switch = panel.mode_switch
    assert switch.parent() is panel.tool_row
    assert switch.findChild(QLabel).text() == 'mode:'
    QApplication.processEvents()
    assert nuclei.geometry().right() + 1 == membranes.x()  # (joined)
    assert switch.geometry().right() + 1 == panel.tool_row.width()
    tools_right = max(
        b.geometry().right() for b in panel.tool_buttons.values()
    )
    assert tools_right < switch.x()
    assert 'color' not in membranes.styleSheet()  # (napari's colors)
    assert not membranes.icon().isNull()

    add_back = _unlink(viewer)
    assert not membranes.isVisibleTo(panel)
    add_back()
    panel, editor = _link(viewer)
    assert editor.boundary == 'membranes'
    assert membranes.isChecked()


def test_fragment_tool(viewer):
    """The fragment tool is pan / zoom with editing clicks: its button is checked
    (not pan / zoom's), until another tool is picked."""

    install(viewer)
    target = viewer.layers['target']
    controls = _controls(viewer)
    panel, editor = _link(viewer)
    fragment = panel.tool_buttons['fragment']
    target.mode = 'paint'
    fragment.click()
    assert target.mode == 'pan_zoom' and editor.tool == 'fragment'
    assert fragment.isChecked() and not controls.panzoom_button.isChecked()
    # a click selects a label
    _click(editor.on_mouse_drag, target, (5, 10, 44))
    assert target.selected_label == 3

    # napari's pan / zoom: plain clicks
    controls.panzoom_button.click()
    assert controls.panzoom_button.isChecked() and editor.tool is None
    target.selected_label = 1
    _click(editor.on_mouse_drag, target, (5, 10, 44))
    assert target.selected_label == 1
    # unlinking leaves it
    fragment.click()
    _unlink(viewer)
    assert controls.panzoom_button.isChecked() and not fragment.isChecked()
    assert panel.tool_row.isHidden()


def test_fragment_split_merge(viewer):
    """With the fragment tool, a click and a Shift + click in a label split it, in
    another label merge its fragment into the first."""

    install(viewer)
    target = viewer.layers['target']
    panel, editor = _link(viewer)
    panel.tool_buttons['fragment'].click()
    # split: two clicks in a label (cells 0 and 1 of label 7)
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _click(editor.on_mouse_drag, target, (5, 10, 30), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies a split)
    assert target.data[5, 10, 10] != target.data[5, 10, 30]
    assert target.data[5, 10, 30] != 0
    new = int(target.data[5, 10, 30])

    # merge: a click in a label, then in a fragment of another one
    _click(editor.on_mouse_drag, target, (5, 10, 10))
    _click(editor.on_mouse_drag, target, (5, 10, 30), modifiers=('Shift',))
    editor.on_key('Enter', target)  # (applies a split)
    assert not np.any(target.data == new)
    assert target.data[5, 10, 30] == 7


def test_layer_removed(viewer):
    """Removing the linked image unlinks the layer."""

    install(viewer)
    panel, editor = _link(viewer)
    viewer.layers.remove('image')
    assert get_tools(viewer).editors == {}
    assert panel.tool_row.isHidden()


def test_orthogonal_views(viewer, qtbot):
    """The copies in the orthogonal views forward the mouse, the snapped brush and
    the keys to the editor of the linked layer."""

    target = viewer.layers['target']
    install(viewer)
    manager = _get_manager(viewer)
    assert manager.layer_hooks[ORTHO_HOOK][0] is Labels
    panel, editor = _link(viewer)
    panel.tool_buttons['fragment'].click()
    show_orthogonal_views(viewer)
    qtbot.waitUntil(manager.is_shown, timeout=2000)
    copied = manager.right_widget.vm_container.viewer_model.layers['target']
    qtbot.wait(10)  # (the editor's keys are bound after the other hooks)

    def forwarded(callbacks):
        return next(
            cb
            for cb in callbacks
            if 'connect_ortho_layer' in getattr(cb, '__qualname__', '')
        )

    def press(key):
        copied.keymap[coerce_keybinding(key)](copied)

    _click(forwarded(copied.mouse_drag_callbacks), copied, (5, 10, 44))
    assert target.selected_label == 3
    forwarded(copied.mouse_move_callbacks)(
        copied, _event((5, 10, 44), 'mouse_move')
    )
    # (a split of label 3 in the orthogonal view: , and . move the cut, Escape
    # discards it)
    _click(
        forwarded(copied.mouse_drag_callbacks),
        copied,
        (5, 10, 46),
        modifiers=('Shift',),
    )
    assert editor.splitting()
    share = editor.split_position
    press('.')
    assert editor.split_position == pytest.approx(share + 0.02)
    press('Escape')
    assert not editor.splitting()

    # the snapped brush in the orthogonal view
    panel.tool_buttons['paint'].click()
    copied.mode = 'paint'
    target.selected_label = 9
    forwarded(copied.mouse_move_callbacks)(
        copied, _event((5, 10, 69), 'mouse_move')
    )
    _brush(copied, [(5, 10, 69)])
    assert _x_range(target.data == 9) == (60, 77)

    # a label picked in the orthogonal view: the outline takes its color in all
    # views, also in that one (whose syncing is blocked while it syncs the label)
    def colors():
        outlines = [editor.preview_layer] + [
            widget.vm_container.viewer_model.layers[editor.preview_layer.name]
            for widget in (manager.right_widget, manager.bottom_widget)
        ]
        return [o.colormap.map(np.array([1]))[0][:3] for o in outlines]

    # (after the hover delay: updated right away, in the sync)
    qtbot.wait(150)
    copied.selected_label = 4
    color = target.get_color(4)[:3]
    assert np.allclose(colors()[0], color)
    qtbot.wait(10)
    assert all(np.allclose(c, color) for c in colors())

    # the dilate / erode / smooth tool: a click in the orthogonal view picks the
    # label, a 2D step there changes the plane shown there
    panel.tool_buttons[MORPH_TOOL].click()
    target.n_edit_dimensions = 2
    viewer.dims.set_point(2, 44)  # (x: in label 3)
    qtbot.wait(10)
    _click(forwarded(copied.mouse_drag_callbacks), copied, (5, 10, 44))
    assert target.selected_label == 3
    qtbot.wait(150)
    forwarded(copied.mouse_move_callbacks)(
        copied, _event((5, 10, 44), 'mouse_move')
    )
    assert np.array_equal(editor.outline_mask(), target.data == 3)
    press(']')
    changed = editor.outline_mask() != (target.data == 3)
    (axis,) = editor._flat_axes()
    assert axis != 0  # (not the plane of the main view)
    assert np.any(changed.take(44, axis=axis))
    assert not np.any(np.delete(changed, 44, axis=axis))

    # unlinked: napari's brush on the copy
    _unlink(viewer)
    assert '_draw' not in copied.__dict__


def test_relink_orthogonal_views(viewer, qtbot):
    """Removing the linked image links another one (while the removal is announced):
    the outline layer of the new link, with the name of the previous one, has its
    copy in the orthogonal views, so the outline shows there too."""

    target = viewer.layers['target']
    install(viewer)
    manager = _get_manager(viewer)
    viewer.add_image(viewer.layers['image'].data.copy(), name='copy')
    viewer.layers.selection.active = target
    panel, editor = _link(viewer)
    panel.tool_buttons['fragment'].click()
    show_orthogonal_views(viewer)
    qtbot.waitUntil(manager.is_shown, timeout=2000)

    viewer.layers.remove('image')
    editor = get_tools(viewer).editors[target]
    assert editor.image_layer is viewer.layers['copy']
    panel.tool_buttons['fragment'].click()
    target.selected_label = 3
    qtbot.waitUntil(lambda: editor.preview_layer.visible, timeout=1000)
    qtbot.wait(10)  # (the copies follow)
    for widget in (manager.right_widget, manager.bottom_widget):
        layers = widget.vm_container.viewer_model.layers
        copied = widget.vm_container.copies[id(editor.preview_layer)]
        assert copied in layers and len(layers) == len(viewer.layers)
        assert copied.data is editor.preview_layer.data
        assert copied.visible and np.any(copied.data == 1)


def test_shape(viewer):
    """(SHAPE is the shape of the test data.)"""

    assert viewer.layers['target'].data.shape == SHAPE
