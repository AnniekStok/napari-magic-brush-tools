"""The dilate / erode / smooth tool (see napari_magic_brush_tools.dilate_erode_smooth).
The editor fixtures are those of test_editor."""

import time

import numpy as np
import pytest
from napari.utils.key_bindings import coerce_keybinding
from scipy import ndimage as ndi

from napari_magic_brush_tools.editor import LabelEditor
from napari_magic_brush_tools.keybindings import MORPH_TOOL
from tests.test_editor import (  # noqa: F401  (fixtures)
    _atoms,
    _click,
    _magic_tools,
    setup,
)


def _synchronous(editor):
    """Update the outline right away after every change (as test_editor's, but
    without forcing a new start: the outline is kept)."""

    editor._schedule_hover = lambda force=False, defer=False: (
        editor._update_hover(force=force)
    )
    return editor


@pytest.fixture
def morph(setup):  # noqa: F811  (the fixture of test_editor)
    viewer, editor = setup
    return viewer, _synchronous(editor)


def _two_labels(target):
    """Label 3 and label 7 side by side (touching at x = 39 / 40)."""

    target.data[:] = 0
    target.data[:, 5:15, 30:40] = 3
    target.data[:, 5:15, 40:50] = 7
    target.selected_label = 3


def _outline(editor):
    return editor.outline_mask().copy()


def test_morph_keys(morph):
    """[ ] \\ and Enter are bound only with the tool (otherwise the bindings the
    layer had before work), , and . change the smoothness there."""

    viewer, editor = morph
    target = editor.target_layer

    def bound(key):
        return target.keymap.get(coerce_keybinding(key))

    editor.set_target(None)
    target.bind_key(
        '\\', lambda layer: None, overwrite=True
    )  # (another plugin)
    previous = bound('\\')
    editor.set_target(target)
    target.mode = 'pan_zoom'  # (the fragment tool)
    assert bound('[') is None and bound('\\') is previous
    editor.set_tool(MORPH_TOOL)
    assert all(bound(key) for key in ('[', ']', 'Enter'))
    assert bound('\\') is not previous
    tolerance, smoothness = editor.tolerance, editor.smoothness
    editor.on_key('.', target)
    assert editor.smoothness > smoothness and editor.tolerance == tolerance
    editor.set_tool(None)
    target.mode = 'paint'
    assert bound('[') is None and bound('\\') is previous
    editor.on_key('.', target)
    assert editor.tolerance > tolerance


def test_outline_and_click(morph):
    """The tool outlines the current label in green right away; a click on another
    label takes that one instead (forgetting the changes, without editing)."""

    viewer, editor = morph
    target = editor.target_layer
    _two_labels(target)
    before = target.data.copy()
    editor.set_tool(MORPH_TOOL)
    assert np.array_equal(editor.preview_layer.colormap.color_dict[1], [0.0, 1.0, 0.0, 1.0])
    assert np.array_equal(editor.outline_mask(), target.data == 3)
    editor.on_key(']', target)
    assert editor.outline_mask().sum() > (target.data == 3).sum()
    others = []
    target.mouse_drag_callbacks.append(lambda layer, event: others.append(1))
    _click(editor.on_mouse_drag, target, (5, 10, 45))
    assert target.selected_label == 7
    assert np.array_equal(editor.outline_mask(), target.data == 7)
    assert np.array_equal(target.data, before)
    # (a click on the background keeps the label)
    _click(editor.on_mouse_drag, target, (5, 2, 10))
    assert target.selected_label == 7
    # another tool: no outline
    editor.set_tool(None)
    target.mode = 'paint'
    editor.set_tool(MORPH_TOOL)
    target.selected_label = 0
    assert not editor.outline_mask().any()
    editor.on_key(']', target)  # (no label: nothing)
    assert np.array_equal(target.data, before)


def test_dilate_erode_smooth(morph):
    """] / [ dilate the label into the background / erode it where it faces the
    background by a pixel, \\ smooths it: other labels and the interfaces with them
    stay. Enter applies, as one undo step of two paint events (one per value),
    Escape discards."""

    viewer, editor = morph
    target = editor.target_layer
    _two_labels(target)
    before = target.data.copy()
    editor.set_tool(MORPH_TOOL)

    # ] dilates into the background only
    editor.on_key(']', target)
    grown = _outline(editor)
    assert grown[5, 10, 29] and grown[5, 4, 35]
    assert not np.any(grown & (before == 7))
    _click(
        editor.on_mouse_drag, target, (5, 10, 35)
    )  # (same label: no change)
    assert np.array_equal(editor.outline_mask(), grown)

    # Escape discards the changes
    editor.on_key('Escape', target)
    assert np.array_equal(editor.outline_mask(), before == 3)
    editor.on_key(']', target)

    # (start over: another label and back)
    _click(editor.on_mouse_drag, target, (5, 10, 45))
    _click(editor.on_mouse_drag, target, (5, 10, 35))
    assert np.array_equal(editor.outline_mask(), before == 3)

    # [ erodes where the label faces the background (not along z: the image
    # border), the interface with label 7 stays
    for _ in range(3):
        editor.on_key('[', target)
    shrunk = _outline(editor)
    assert not shrunk[5, 10, 32] and not shrunk[5, 7, 35]
    assert shrunk[5, 10, 33] and shrunk[0, 10, 35]
    assert np.all(shrunk[:, 8:12, 39])  # (the interface)
    events = []
    target.events.paint.connect(
        lambda event: events.append(
            (int(target.selected_label), {v for _, v in _atoms(event)})
        )
    )
    editor.on_key('Enter', target)
    assert np.array_equal(target.data == 3, shrunk)
    assert np.array_equal(target.data == 7, before == 7)
    assert events == [(0, {0})]  # (only erased)
    assert np.array_equal(editor.outline_mask(), shrunk)  # (goes on)
    target.undo()
    assert np.array_equal(target.data, before)

    # \\ smooths: a thin protrusion goes, the interface stays
    target.data[:, 9, 20:30] = 3
    target.events.data(value=target.data)
    editor.set_smoothness(1)
    editor.on_key('\\', target)
    smooth = _outline(editor)
    assert not smooth[5, 9, 22]
    assert np.all(smooth[:, 7:13, 33:40])
    assert not np.any(smooth & (target.data == 7))
    # another tool discards
    target.mode = 'paint'
    assert not np.any(editor.outline_mask() & (target.data == 3))


def test_preserve_labels_and_interfaces(morph):
    """Without the layer's preserve labels, ] dilates into other labels; without
    preserve interfaces, [ erodes where the label faces them. Changing a setting
    redoes the last step right away (from the outline before it)."""

    viewer, editor = morph
    target = editor.target_layer
    _two_labels(target)
    editor.set_tool(MORPH_TOOL)
    editor.on_key(']', target)
    assert not editor.outline_mask()[5, 10, 40]
    target.preserve_labels = False  # (redoes the ])
    assert editor.outline_mask()[5, 10, 40]
    assert not editor.outline_mask()[5, 10, 41]  # (one pixel only)
    editor.on_key(']', target)
    assert editor.outline_mask()[5, 10, 41]
    # turning preserve labels on takes all other labels out of the outline
    target.preserve_labels = True
    assert not np.any(editor.outline_mask() & (target.data == 7))
    assert editor.outline_mask()[5, 10, 28]  # (the background stays)
    target.preserve_labels = False  # (redoes the last ])
    editor.on_key('Enter', target)
    assert target.data[5, 10, 40] == 3 and target.data[5, 10, 41] == 7

    _two_labels(target)
    target.events.data(value=target.data)
    editor.on_key('[', target)
    assert editor.outline_mask()[5, 10, 39]
    assert not editor.outline_mask()[5, 10, 30]  # (faces the background)
    eroded = _outline(editor)
    editor.set_preserve_interfaces(False)  # (redoes the [)
    assert not editor.outline_mask()[5, 10, 39]
    assert editor.outline_mask()[5, 10, 38]  # (one pixel only)
    editor.set_preserve_interfaces(True)
    assert np.array_equal(editor.outline_mask(), eroded)


def test_erode_after_dilating_into_labels(morph):
    """With preserve interfaces, [ gives back what ] took from other labels (they
    keep their label, so that leaves no gap), also where the label is surrounded
    by other labels."""

    viewer, editor = morph
    target = editor.target_layer
    _two_labels(target)
    target.data[:, 5:15, 20:30] = 8
    target.data[:, 15:19, 20:50] = 9
    target.data[:, 1:5, 20:50] = 10
    target.preserve_labels = False
    editor.preserve_interfaces = True
    editor.set_tool(MORPH_TOOL)
    editor.on_key(']', target)
    assert editor.outline_mask()[5, 10, 40] and editor.outline_mask()[5, 4, 35]
    editor.on_key('[', target)
    outline = editor.outline_mask()
    assert not outline[5, 10, 40] and not outline[5, 4, 35]
    assert np.all(outline[5, 6:14, 31:39])  # (the label itself stays)
    assert not np.any(outline & ~(target.data == 3))


def test_n_edit_dimensions(morph):
    """With n edit dims 2, the steps change the displayed plane only (changing it
    redoes the last step)."""

    viewer, editor = morph
    target = editor.target_layer
    _two_labels(target)
    viewer.dims.set_point(0, 4)
    editor.set_tool(MORPH_TOOL)
    editor.on_key(']', target)
    changed = editor.outline_mask() != (target.data == 3)
    assert np.any(np.delete(changed, 4, axis=0))
    target.n_edit_dimensions = 2  # (redoes the ])
    changed = editor.outline_mask() != (target.data == 3)
    assert np.any(changed[4]) and not np.any(np.delete(changed, 4, axis=0))
    editor.on_key('Enter', target)
    assert target.data[4, 10, 29] == 3 and target.data[3, 10, 29] == 0


def test_anisotropic(morph):
    """With a lower resolution along z, z takes a step only every few steps."""

    viewer, editor = morph
    target = editor.target_layer
    target.scale = (4, 1, 1)
    target.data[:] = 0
    target.data[5, 9:11, 68:70] = 3
    target.selected_label = 3
    editor.set_tool(MORPH_TOOL)
    for _ in range(4):
        editor.on_key(']', target)
    z, _, x = np.nonzero(editor.outline_mask())
    assert z.max() - z.min() == 2  # (one step along z)
    assert x.max() - x.min() >= 1 + 2 * 3


def test_smoothness(make_napari_viewer):
    """A higher smoothness smooths more (a square gets rounder corners); changing
    it redoes the last smoothing right away (from the outline before it), but
    not after another step."""

    viewer = make_napari_viewer()
    labels = np.zeros((60, 60), dtype=np.uint32)
    labels[15:45, 15:45] = 1
    target = viewer.add_labels(labels)
    editor = _synchronous(LabelEditor(viewer, np.zeros((60, 60))))
    editor.set_target(target)
    target.selected_label = 1
    editor.set_tool(MORPH_TOOL)
    editor.set_smoothness(0.6)
    editor.on_key('\\', target)
    little = _outline(editor)
    assert little.sum() < (labels == 1).sum()
    assert not little[15, 15] and little[15, 30]  # (rounder corners)
    editor.set_smoothness(1)
    more = _outline(editor)
    assert more.sum() < little.sum()
    editor.set_smoothness(0.6)
    assert np.array_equal(editor.outline_mask(), little)
    # after another step, the smoothness is for the next \\ only
    editor.on_key(']', target)
    grown = _outline(editor)
    editor.set_smoothness(1)
    assert np.array_equal(editor.outline_mask(), grown)


def test_smooth_large_radius(morph):
    """\\ with a large radius in 3D is fast (an FFT convolution)."""

    viewer, editor = morph
    target = editor.target_layer
    target.data[:] = 0
    target.data[:, 2:18, 10:70] = 3
    target.data[:, 9, 0:10] = 3
    target.selected_label = 3
    editor.set_tool(MORPH_TOOL)
    editor.set_smoothness(1)
    start = time.perf_counter()
    editor.on_key('\\', target)
    assert time.perf_counter() - start < 1
    assert not editor.outline_mask()[5, 9, 3]
    assert ndi.label(editor.outline_mask())[1] == 1


def test_steps_while_hidden(morph):
    """Hiding the layer keeps the changes (their outline shows again)."""

    viewer, editor = morph
    target = editor.target_layer
    _two_labels(target)
    editor.set_tool(MORPH_TOOL)
    editor.on_key(']', target)
    grown = _outline(editor)
    target.visible = False
    editor._update_hover(force=True)
    target.visible = True
    assert np.array_equal(editor.outline_mask(), grown)
