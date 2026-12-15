"""The keys of the magic brush tools: Shift + 1, 2, 3 pick a tool, , and . change
the tolerance, and Control paints the outline of a pen. EditorKeys is mixed into
editor.LabelEditor."""

import sys
from collections.abc import Callable
from contextlib import suppress

from napari.layers import Labels
from napari.utils.key_bindings import coerce_keybinding
from qtpy.QtCore import QEvent, QObject, Qt
from qtpy.QtGui import QInputDevice

# the tools, picked with Shift + digit
ERASE_TOOL, PAINT_TOOL, FRAGMENT_TOOL = 'erase', 'paint', 'fragment'
TOOL_KEYS = {1: ERASE_TOOL, 2: PAINT_TOOL, 3: FRAGMENT_TOOL}

# keys with precedence while editing: stricter / looser tolerance
DEC_TOL_KEY = ','
INC_TOL_KEY = '.'
KEYS = (DEC_TOL_KEY, INC_TOL_KEY)
QT_KEYS = {
    DEC_TOL_KEY: (Qt.Key.Key_Comma,),
    INC_TOL_KEY: (Qt.Key.Key_Period,),
}

# confirm with Control: painting with a pen (e.g. an Apple Pencil), which does not
# hover
CONFIRM_MODIFIERS = Qt.KeyboardModifier.ControlModifier

# Shift + digit gives a symbol that depends on the keyboard layout: the digit is
# read from the native key (macOS, Windows), or from the symbols of common layouts
_NATIVE_DIGITS = {
    'darwin': {0x12: 1, 0x13: 2, 0x14: 3},
    'win32': {0x31: 1, 0x32: 2, 0x33: 3},
}
_SHIFTED_DIGITS = {
    Qt.Key.Key_1: 1,
    Qt.Key.Key_Exclam: 1,
    Qt.Key.Key_2: 2,
    Qt.Key.Key_At: 2,
    Qt.Key.Key_QuoteDbl: 2,
    Qt.Key.Key_3: 3,
    Qt.Key.Key_NumberSign: 3,
    Qt.Key.Key_section: 3,
    Qt.Key.Key_sterling: 3,
}

# napari's shortcuts of its own tools (e.g. 2: its paint brush) leave the magic
# brush tools
NAPARI_TOOL_ACTIONS = 'napari:activate_labels_'
# marks the editor's key handlers and mouse callbacks (also on the copies of the
# layer in the orthogonal views)
EDITOR_CALLBACK = '_label_editor_callback'


def key_bindings(layer: Labels) -> dict:
    """The current bindings of the editor's keys on a layer (None if unbound)."""

    return {key: layer.keymap.get(coerce_keybinding(key)) for key in KEYS}


def set_key_bindings(layer: Labels, bindings: dict) -> None:
    """Bind (or unbind, for None) the editor's keys on a layer."""

    for key in KEYS:
        if bindings.get(key) is None:
            with suppress(KeyError, ValueError):
                layer.bind_key(key, None)
        else:
            layer.bind_key(key, bindings[key], overwrite=True)


def shift_digit(event) -> int | None:
    """The digit of a Shift + digit key press, None for other keys."""

    modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
    if modifiers != Qt.KeyboardModifier.ShiftModifier:
        return None
    native = _NATIVE_DIGITS.get(sys.platform)
    if native is not None and event.nativeVirtualKey():
        return native.get(event.nativeVirtualKey())
    return _SHIFTED_DIGITS.get(event.key())


def napari_tool_key(event) -> bool:
    """Whether a key press is a shortcut of one of napari's labels tools."""

    modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
    if modifiers or not 0 < event.key() < 128:
        return False
    key = chr(event.key()).upper()
    try:
        from napari.settings import get_settings

        shortcuts = get_settings().shortcuts.shortcuts
    except (ImportError, AttributeError):
        return False
    return any(
        str(binding) == key
        for action, bindings in shortcuts.items()
        if action.startswith(NAPARI_TOOL_ACTIONS)
        for binding in bindings
    )


class PenTracker(QObject):
    """Event filter of the application: passes key presses to the editor, and
    tracks whether presses come from a pen or a mouse, and with which modifiers."""

    def __init__(self):
        super().__init__()
        self.stylus = False  # the last press came from a pen
        self.confirm = False  # with confirm modifier held
        self.near = False  # pen is near the screen
        self.on_confirm: Callable | None = None
        # called with (receiver, event) for a shortcut: True keeps the shortcut from
        # firing, the key goes to the receiver (see EditorKeys._claims_shortcut)
        self.on_shortcut: Callable | None = None
        # called with (receiver, event) for a key press: True takes the key (it does
        # not reach the receiver; see EditorKeys._on_key_press)
        self.on_key_press: Callable | None = None
        self._last_key = None

    def eventFilter(self, obj, event) -> bool:
        kind = event.type()
        if kind == QEvent.Type.ShortcutOverride:
            if self.on_shortcut is not None and self.on_shortcut(obj, event):
                event.accept()
                return True
        elif kind == QEvent.Type.KeyPress:
            if self.on_key_press is not None and self.on_key_press(obj, event):
                return True
            key = (event.key(), event.timestamp())
            if (
                key != self._last_key
                and event.key() == Qt.Key.Key_Control
                and not event.isAutoRepeat()
                and self.on_confirm is not None
            ):
                self._last_key = key
                self.on_confirm()
        elif kind == QEvent.Type.KeyRelease:
            self._last_key = None
        elif kind == QEvent.Type.MouseButtonPress:
            device = event.pointingDevice().type()
            self.stylus = device == QInputDevice.DeviceType.Stylus
            self.confirm = bool(event.modifiers() & CONFIRM_MODIFIERS)
        elif kind == QEvent.Type.TabletEnterProximity:
            self.near = True
        elif kind == QEvent.Type.TabletLeaveProximity:
            self.near = False
        return False


class EditorKeys:
    """The key handling of editor.LabelEditor (mixed into it): the keys are bound
    on the edited layer while it is visible, with the bindings from before kept to
    restore them; Shift + digit and napari's tool shortcuts are taken from the
    application's key events (see PenTracker)."""

    def active_keys(self) -> tuple[str, ...]:
        """The editor's keys that are bound now (see KEYS)."""

        target = self.target_layer
        if target is None or not target.visible:
            return ()
        return KEYS

    def _update_keys(self) -> None:
        """Bind the editor's active keys, and the previous bindings of the others."""

        target = self.target_layer
        if target is None:
            return
        active = self.active_keys()
        for key, binding in key_bindings(target).items():
            if not getattr(binding, EDITOR_CALLBACK, False):
                self._previous_keys[key] = binding  # (also if bound since)
        set_key_bindings(
            target,
            {
                key: self.key_handler(key)
                if key in active
                else self._previous_keys.get(key)
                for key in KEYS
            },
        )
        if self.on_keys_changed is not None:
            self.on_keys_changed()

    def _canvas_key(self, receiver) -> bool:
        """Whether a key is pressed in a canvas (main or orthogonal view) while
        editing the active layer."""

        if getattr(receiver, '_vispy_canvas', None) is None:
            return False
        target = self.target_layer
        return (
            target is not None
            and self.viewer.layers.selection.active is target
        )

    def _claims_shortcut(self, receiver, event) -> bool:
        """Whether a key goes to the editor rather than to a shortcut (e.g. of
        another plugin): Shift + 1, 2, 3, and its other keys that are bound now
        (without modifiers), pressed in a canvas while editing (see _canvas_key)."""

        if not self._canvas_key(receiver):
            return False
        if shift_digit(event) in TOOL_KEYS:
            return True
        if event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier:
            return False
        return any(event.key() in QT_KEYS[key] for key in self.active_keys())

    def _on_key_press(self, receiver, event) -> bool:
        """Shift + 1, 2, 3 (see TOOL_KEYS) pick a magic brush tool, napari's
        shortcuts of its own tools (e.g. 2: its paint brush) leave it, in a canvas
        while editing (see _canvas_key). Returns whether the editor took the key."""

        if not self._canvas_key(receiver):
            return False
        if (digit := shift_digit(event)) in TOOL_KEYS:
            if not event.isAutoRepeat():
                self.set_tool(TOOL_KEYS[digit])
            return True
        if self.tool is not None and napari_tool_key(event):
            self._set_tool(None)  # (then napari sets the mode)
        return False

    def key_handler(self, key: str):
        """Key binding callback for key, on the edited layer or one of its copies."""

        def handler(layer: Labels | None = None) -> None:
            self.on_key(key, layer)

        setattr(handler, EDITOR_CALLBACK, True)
        return handler

    def on_key(self, key: str, layer: Labels | None = None) -> None:
        """Handle a key press (layer: the edited layer, or its copy in an orthogonal
        view)."""

        if key in (DEC_TOL_KEY, INC_TOL_KEY):
            self.change_tolerance(looser=key == INC_TOL_KEY)
