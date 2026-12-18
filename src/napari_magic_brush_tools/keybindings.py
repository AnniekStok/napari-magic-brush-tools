"""The keys of the magic brush tools.

- Shift + 1, 2, 3, 4 pick a tool.
- , and . change the tolerance of the brushes, the cut of the split, and the smoothness
- [ ] \\ erode, dilate and smooth with the dilate / erode / smooth tool.
- Enter applies and Escape discards (a split, or the changes of the dilate / erode /
  smooth tool).
- Control paints the outline of a pen.

The keys are bound on the edited layer while it is visible, and the bindings from
before are restored afterwards. EditorKeys is mixed into editor.LabelEditor.
"""

import sys
from collections.abc import Callable
from contextlib import suppress

from napari.layers import Labels
from napari.utils.key_bindings import coerce_keybinding
from qtpy.QtCore import QEvent, QObject, Qt
from qtpy.QtGui import QInputDevice, QKeyEvent

# the tools, picked with Shift + digit
ERASE_TOOL, PAINT_TOOL, FRAGMENT_TOOL = 'erase', 'paint', 'fragment'
MORPH_TOOL = 'dilate / erode / smooth'
TOOL_KEYS = {1: ERASE_TOOL, 2: PAINT_TOOL, 3: FRAGMENT_TOOL, 4: MORPH_TOOL}

# the keys that the editor binds on the edited layer
KEYS = (',', '.', '[', ']', '\\', 'Enter', 'Escape')

# marks the editor's key handlers and mouse callbacks, also on the ortho view copies 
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


def shift_digit(event: QKeyEvent) -> int | None:
    """The digit of a Shift + digit key press, None for other keys. Shift + digit
    gives a symbol that depends on the keyboard layout: the digit is read from the
    native key (macOS, Windows), or from the symbols of common layouts."""

    modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
    if modifiers != Qt.KeyboardModifier.ShiftModifier:
        return None
    native = {
        'darwin': {0x12: 1, 0x13: 2, 0x14: 3, 0x15: 4},
        'win32': {0x31: 1, 0x32: 2, 0x33: 3, 0x34: 4},
    }.get(sys.platform)
    if native is not None and event.nativeVirtualKey():
        return native.get(event.nativeVirtualKey())
    return {
        Qt.Key.Key_1: 1,
        Qt.Key.Key_Exclam: 1,
        Qt.Key.Key_2: 2,
        Qt.Key.Key_At: 2,
        Qt.Key.Key_QuoteDbl: 2,
        Qt.Key.Key_3: 3,
        Qt.Key.Key_NumberSign: 3,
        Qt.Key.Key_section: 3,
        Qt.Key.Key_sterling: 3,
        Qt.Key.Key_4: 4,
        Qt.Key.Key_Dollar: 4,
    }.get(event.key())


def napari_tool_key(event: QKeyEvent) -> bool:
    """Whether a key press is a shortcut of one of napari's labels tools (e.g. 2: its
    paint brush)."""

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
        if action.startswith('napari:activate_labels_')
        for binding in bindings
    )


class PenTracker(QObject):
    """Event filter of the application: passes key presses to the editor, and tracks
    whether presses come from a pen or a mouse, and with which modifiers."""

    def __init__(self) -> None:
        super().__init__()
        self.stylus = False  # the last press came from a pen
        self.confirm = False  # the last press was with Control held
        self.near = False  # a pen is near the screen
        # called when Control is pressed
        self.on_confirm: Callable | None = None

        self.on_shortcut: Callable | None = None
 
        self.on_key_press: Callable | None = None
        self._last_key = None

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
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
            self.confirm = bool(
                event.modifiers() & Qt.KeyboardModifier.ControlModifier
            )
        elif kind == QEvent.Type.TabletEnterProximity:
            self.near = True
        elif kind == QEvent.Type.TabletLeaveProximity:
            self.near = False
        return False


class EditorKeys:
    """The key handling of a LabelEditor (mixed into it). Shift + digit and napari's
    tool shortcuts are taken from the application's key events (see PenTracker)."""

    def active_keys(self) -> tuple[str, ...]:
        """The editor's keys that are bound now (see KEYS)."""

        target = self.target_layer
        if target is None or not target.visible:
            return ()
        tool = self.active_tool()
        if tool == MORPH_TOOL:
            return KEYS
        if tool == FRAGMENT_TOOL and self._split is not None:
            return (',', '.', 'Enter', 'Escape')
        return (',', '.')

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

    def _canvas_key(self, receiver: QObject) -> bool:
        """Whether a key is pressed in a canvas (main or orthogonal view) while
        editing the active layer."""

        if getattr(receiver, '_vispy_canvas', None) is None:
            return False
        target = self.target_layer
        return (
            target is not None
            and self.viewer.layers.selection.active is target
        )

    def _claims_shortcut(self, receiver: QObject, event: QEvent) -> bool:
        """Whether a key goes to the editor or somewhere else (another boudn shortcut). """
        if not self._canvas_key(receiver):
            return False
        if shift_digit(event) in TOOL_KEYS:
            return True
        if event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier:
            return False
        qt_keys = {
            ',': (Qt.Key.Key_Comma,),
            '.': (Qt.Key.Key_Period,),
            '[': (Qt.Key.Key_BracketLeft,),
            ']': (Qt.Key.Key_BracketRight,),
            '\\': (Qt.Key.Key_Backslash,),
            'Enter': (Qt.Key.Key_Return, Qt.Key.Key_Enter),
            'Escape': (Qt.Key.Key_Escape,),
        }
        return any(event.key() in qt_keys[key] for key in self.active_keys())

    def _on_key_press(self, receiver: QObject, event: QEvent) -> bool:
        """Shift + 1, 2, 3, 4 pick a magic brush tool. A single '2' just goes to napari's 
         brush as before. Returns whether the editor took the key."""

        if not self._canvas_key(receiver):
            return False
        if (digit := shift_digit(event)) in TOOL_KEYS:
            if not event.isAutoRepeat():
                self.set_tool(TOOL_KEYS[digit])
            return True
        if self.tool is not None and napari_tool_key(event):
            self._set_tool(None)  
        return False

    def key_handler(self, key: str) -> Callable:
        """Key binding callback for key, on the edited layer or one of its copies."""

        def handler(layer: Labels | None = None) -> None:
            self.on_key(key, layer)

        setattr(handler, EDITOR_CALLBACK, True)
        return handler

    def on_key(self, key: str, layer: Labels | None = None) -> None:
        """Handle a key press (layer: the edited layer, or its copy in an orthogonal
        view)."""

        if layer is not None:
            self._brush_layer = layer  # (the plane of a 2D step)
        tool = self.active_tool()
        if key in (',', '.'):
            if tool == MORPH_TOOL:
                self.change_smoothness(more=key == '.')
            elif tool == FRAGMENT_TOOL:
                self.change_split_position(larger=key == '.')
            else:
                self.change_tolerance(looser=key == '.')
        elif key in ('[', ']', '\\'):
            self.morph({'[': 'erode', ']': 'dilate', '\\': 'smooth'}[key])
        elif key == 'Enter':
            if tool == MORPH_TOOL:
                self.apply_morph()
            else:
                self.apply_split()
        elif key == 'Escape':
            if tool == MORPH_TOOL:
                self.discard_morph()
            else:
                self.discard_split()
