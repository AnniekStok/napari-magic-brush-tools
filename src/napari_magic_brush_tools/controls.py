"""The plugin's dock widget, above napari's layer controls, with additional painting
and label editing controls:
- dropdown menu to select a matching image layer to link to (linked when chosen).
- tolerance slider for the brushes.
- three buttons: snappy eraser, snappy brush, and 'fragmentation' tool for splitting and merging labels.
- the type of boundaries, as a switch: light to dark edges for objects like nuclei and dark-light-dark transitions for membranes.
"""

from __future__ import annotations

import tempfile
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from napari._qt.widgets.qt_mode_buttons import QtModeRadioButton
from napari.layers import Labels
from qtpy.QtCore import QEvent, QPoint, Qt, QTimer, QSize
from qtpy.QtGui import QIcon
from qtpy.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDockWidget,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from superqt import QLabeledDoubleSlider

from napari_magic_brush_tools.editor import MEMBRANES, NUCLEI
from napari_magic_brush_tools.keybindings import (
    ERASE_TOOL,
    FRAGMENT_TOOL,
    PAINT_TOOL,
)

if TYPE_CHECKING:
    from napari_magic_brush_tools.magic_brush_tools import MagicBrushTools

ICONS = Path(__file__).parent / 'icons'

# boundary button icons and explanation
BOUNDARY_BUTTONS = {
    NUCLEI: (
        'nuclei-edges.svg',
        (
            'Nuclei-like boundaries: an edge from bright to dark. The snapped '
            'brush stops at the edge.'
        ),
    ),
    MEMBRANES: (
        'membrane-edges.svg',
        (
            'Membrane-like boundaries: a bright line between touching cells (dark '
            '- bright - dark). The snapped brush stops in the middle of the line.'
        ),
    ),
}

# special tool button icons and explanation
TOOL_BUTTONS = {
    ERASE_TOOL: (
        'erase-snap.svg',
        'erase_button',
        (
            'Snapped eraser (Shift+1): erases the region grown from the mouse up to '
            'the edges of the linked image, within the brush.'
        ),
    ),
    PAINT_TOOL: (
        'paint-snap.svg',
        'paint_button',
        (
            'Snapped paint brush (Shift+2): paints the region grown from the mouse up '
            'to the edges of the linked image, within the brush.'
        ),
    ),
    FRAGMENT_TOOL: (
        'fragment.svg',
        'polygon_button',
        (
            'Fragment tool (Shift+3) for splitting and merging labels. \n To split a '
            'label in two, click on one side of the label, and then shift+click '
            'elsewhere on the label to set two seeds. The split will happen somewhere '
            'between these two points depending on the gradients of the linked '
            'intensity image.'
        ),
    ),
}


def icon_path(name: str, theme: str) -> str | None:
    """An icon of ICONS in the icon color of a napari theme, None if it is not there."""

    path = ICONS / name
    if not path.exists():
        return None
    try:
        from napari.resources._icons import get_colorized_svg
        from napari.utils.theme import get_theme

        svg = get_colorized_svg(str(path), get_theme(theme).icon.as_hex())
        out = Path(tempfile.gettempdir()) / 'napari-magic-brush-tools'
        out.mkdir(exist_ok=True)
        out = out / f'{theme}-{name}'
        out.write_text(svg)
    except (ImportError, AttributeError, KeyError, OSError, ValueError):
        return None
    return out.as_posix()


class _NoLayer:
    """(napari's mode buttons hold a layer: the panel's set the tools themselves)"""


_NO_LAYER = _NoLayer()


def _tool_button(tooltip: str) -> QtModeRadioButton:
    """A button styled as napari's mode buttons, that does not set a mode itself."""

    button = QtModeRadioButton(
        _NO_LAYER, 'magic_brush_tool', None, tooltip=tooltip
    )
    button.setAutoExclusive(False)
    return button


def _set_quietly(slider, value: float) -> None:
    """Show a value on a slider without calling back."""

    blocked = slider.blockSignals(True)
    slider.setValue(value)
    slider.blockSignals(blocked)


class MagicPanel(QWidget):
    """The plugin's dock widget, of the active labels layer. Once docked, it moves above
      napari's layer controls and closing the dock removes the tools."""

    def __init__(self, tools: MagicBrushTools) -> None:
        super().__init__()
        self.tools = tools
        self.layer: Labels | None = None
        self.dock = None 
        self._controls = None  
        self._linking = False

        # mimic layer controls layout
        QVBoxLayout(self).setContentsMargins(0, 0, 0, 0)
        self.box = QFrame()
        self.box.setObjectName('magicBrushPanel')
        self.box.setProperty('foreground', True) 
        self.box.setStyleSheet('#magicBrushPanel { border-radius: 2px; }')
        self.layout().addWidget(self.box)
        grid = QGridLayout(self.box)
        grid.setSpacing(4)
        grid.setColumnStretch(1, 1) 

        # the image dropdown to link a layer
        self.image_combo = QComboBox()
        self.image_combo.setToolTip(
            'The intensity image to which the paint brush and eraser can snap.'
        )
        self.image_combo.currentIndexChanged.connect(self._link_chosen)
        grid.addWidget(QLabel('image:'), 0, 0)
        grid.addWidget(self.image_combo, 0, 1)

        # tolerance slider 
        self.tolerance_slider = QLabeledDoubleSlider(Qt.Orientation.Horizontal)
        self.tolerance_slider.setRange(0.0, 1.0)
        self.tolerance_slider.setSingleStep(0.05)
        self.tolerance_slider.setDecimals(2)
        self.tolerance_slider.setToolTip(
            'Change with . and , buttons. The snapped paint brush and eraser grow from the pixel under the mouse '
            'up to edges in the image. Changing the tolerance impacts what is '
            'perceived as flat, so an increased tolerance crosses weaker edges. '
            "At 1, the brush does not snap at all and behaves like the normal brush. "
        )
        self.tolerance_slider.valueChanged.connect(self._on_tolerance_changed)
        self.tolerance_label = QLabel('tolerance:')
        grid.addWidget(self.tolerance_label, 2, 0)
        grid.addWidget(self.tolerance_slider, 2, 1)

        # the tool buttons and the boundary buttons (placed with the _align function)
        self.tool_row = QWidget()
        self.tool_row.setFixedHeight(28)
        self.tool_buttons: dict[str, QtModeRadioButton] = {}
        for tool, (_, _, tooltip) in TOOL_BUTTONS.items():
            button = _tool_button(tooltip)
            button.setParent(self.tool_row)
            button.clicked.connect(partial(self._on_tool_clicked, tool))
            self.tool_buttons[tool] = button
        self.mode_switch = QWidget(self.tool_row)
        switch_layout = QHBoxLayout(self.mode_switch)
        switch_layout.setContentsMargins(0, 0, 0, 0)
        switch_layout.setSpacing(0)
        switch_layout.addWidget(QLabel('mode:'))
        switch_layout.addSpacing(4)
        self.boundary_buttons: dict[str, QPushButton] = {}
        self._boundary_group = QButtonGroup(self)  # make exclusive
        for (boundary, (_, tooltip)), side in zip(
            BOUNDARY_BUTTONS.items(), ('right', 'left'), strict=True
        ):
            button = QPushButton()
            button.setCheckable(True)
            button.setToolTip(tooltip)
            button.setFixedSize(30, 28)
            button.setIconSize(QSize(24, 24))
            button.setStyleSheet(
                f'padding: 2px; border-top-{side}-radius: 0px; '
                f'border-bottom-{side}-radius: 0px;'
            )
            button.clicked.connect(partial(self._on_boundary_clicked, boundary))
            self._boundary_group.addButton(button)
            self.boundary_buttons[boundary] = button
            switch_layout.addWidget(button)
        self.boundary_buttons[NUCLEI].setChecked(True)
        grid.addWidget(self.tool_row, 3, 0, 1, 2)
        for widget in (self.tool_row, self.mode_switch):
            widget.setProperty('foreground', True)  
        for widget in (
            self.box,
            self.tolerance_label,
            self.tolerance_slider,
            self.tool_row,
        ):
            policy = widget.sizePolicy()
            policy.setRetainSizeWhenHidden(True) # keep size otherwise the layers list jumps up and down when switching between labels and non-labels layers.
            widget.setSizePolicy(policy)

        viewer = tools.viewer
        viewer.layers.selection.events.active.connect(self._update)
        viewer.layers.events.inserted.connect(self._update)
        viewer.layers.events.removed.connect(self._update)
        with suppress(AttributeError):
            viewer.events.theme.connect(self._set_icons)
        self._update()

    @property
    def editor(self):
        return self.tools.editors.get(self.layer) if self.layer else None

    # dock

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ParentChange:
            parent = self.parentWidget()
            if isinstance(parent, QDockWidget):
                self.dock = parent
                parent.dockLocationChanged.connect(self._schedule_align)
                parent.topLevelChanged.connect(self._schedule_align)
                QTimer.singleShot(0, self._place)
            elif self.dock is not None:  
                self.dock = None
                self.tools.close()
        return super().event(event)

    def _place(self) -> None:
        """Match the dock widget to the layer controls."""

        with suppress(AttributeError, RuntimeError):
            qt_viewer = self.tools.viewer.window._qt_viewer
            self.layout().setContentsMargins(qt_viewer.controls.contentsMargins())
            self.box.layout().setContentsMargins(
                qt_viewer.controls.currentWidget().contentsMargins()
            )
        # minimal size
        self.setFixedHeight(self.sizeHint().height())
        with suppress(AttributeError, RuntimeError):
            window = self.tools.viewer.window._qt_window
            controls = qt_viewer.dockLayerControls
            area = window.dockWidgetArea(controls)
            if not controls.isFloating() and area != Qt.DockWidgetArea.NoDockWidgetArea:
                window.addDockWidget(area, self.dock)
                window.splitDockWidget(controls, self.dock, Qt.Orientation.Vertical)
                window.splitDockWidget(self.dock, controls, Qt.Orientation.Vertical)
        self._update()
        self._schedule_align()

    # active layer

    def _update(self, event=None) -> None:
        """Show the panel of the active labels layer."""

        layer = self.tools.viewer.layers.selection.active
        layer = layer if isinstance(layer, Labels) else None
        if layer is not self.layer:
            self.layer = layer
            self._join_controls()
        self.box.setVisible(layer is not None) 
        if layer is not None:
            self._refresh_images()
            self._link_chosen()

    def _join_controls(self) -> None:
        """Put the tool buttons in the button group of napari's controls of the
        layer to ensure only one button is active at the time."""

        if (old := self._controls) is not None:
            with suppress(RuntimeError, TypeError):  # (deleted with its layer)
                old.button_group.buttonClicked.disconnect(self._on_napari_button)
            for button in self.tool_buttons.values():
                with suppress(RuntimeError):
                    old.button_group.removeButton(button)
        self._controls = None
        if self.layer is None:
            return
        with suppress(AttributeError, RuntimeError):
            container = self.tools.viewer.window._qt_viewer.controls
            self._controls = container.widgets.get(self.layer)
        if self._controls is None:
            QTimer.singleShot(0, self._join_later)
            return
        for button in self.tool_buttons.values():
            self._controls.button_group.addButton(button)
        self._controls.button_group.buttonClicked.connect(self._on_napari_button)
        self.sync_tool()
        self._schedule_align()

    def _join_later(self) -> None:
        if self._controls is None and self.layer is not None:
            self._join_controls()

    # link image to labels layer

    def _refresh_images(self) -> None:
        """List the images that can be linked (keeping the linked or chosen one)."""

        images = self.tools.images_for(self.layer)
        editor = self.editor
        current = editor.image_layer if editor else self.image_combo.currentData()
        blocked = self.image_combo.blockSignals(True)
        self.image_combo.clear()
        for image in images:
            self.image_combo.addItem(image.name, image)
            if image is current:
                self.image_combo.setCurrentIndex(self.image_combo.count() - 1)
        self.image_combo.blockSignals(blocked)

    def _link_chosen(self, index=None) -> None:
        """Link the chosen image."""

        image = self.image_combo.currentData()
        editor = self.editor
        if self._linking or self.layer is None:
            return
        if image is None or (editor is not None and editor.image_layer is image):
            self.show_tools()
            return
        self._linking = True 
        try:
            self.tools.link(self.layer, image)  
        finally:
            self._linking = False

    def show_tools(self) -> None:
        """Show the tolerance and the tool buttons while an image is linked."""

        editor = self.editor
        linked = editor is not None
        if linked:
            _set_quietly(self.tolerance_slider, editor.tolerance)
            self.boundary_buttons[editor.boundary].setChecked(True)
        for widget in (
            self.tolerance_label,
            self.tolerance_slider,
            self.tool_row,
        ):
            widget.setVisible(linked)
        self.sync_tool()
        self._set_icons()
        self._schedule_align()

    def set_tolerance_slider(self) -> None:
        """Show the editor's tolerance (e.g. changed with keys)."""

        if (editor := self.editor) is not None:
            _set_quietly(self.tolerance_slider, editor.tolerance)

    def _on_tolerance_changed(self, value: float) -> None:
        if (editor := self.editor) is not None:
            editor.set_tolerance(value)

    def _on_boundary_clicked(self, boundary: str) -> None:
        if (editor := self.editor) is not None:
            editor.set_boundary(boundary)
            self.tools.settings(self.layer)['boundary'] = boundary

    # tools

    def _on_tool_clicked(self, tool: str) -> None:
        if (editor := self.editor) is not None:
            editor.set_tool(tool)
        self.sync_tool()

    def _on_napari_button(self, button) -> None:
        """Deactivate the special tool."""

        if button in self.tool_buttons.values():
            return
        if (editor := self.editor) is not None and editor.tool is not None:
            editor.set_tool(None)

    def sync_tool(self) -> None:
        """Check the button of the editor's tool, or napari's."""

        editor = self.editor
        tool = editor.active_tool() if editor is not None else None
        if tool is not None:
            self.tool_buttons[tool].setChecked(True)  # uncheck napari's tool
            return
        if not any(button.isChecked() for button in self.tool_buttons.values()):
            return
        mode = self.layer.mode if self.layer is not None else None
        with suppress(AttributeError, RuntimeError):
            for button in self._controls.button_group.buttons():
                if (
                    button not in self.tool_buttons.values()
                    and getattr(button, 'mode', None) == mode
                ):
                    button.setChecked(True)  # unchecks magic tool
                    return
        for button in self.tool_buttons.values():  
            if button.group() is None:
                button.setChecked(False)

    # align tools with napari's

    def _schedule_align(self) -> None:
        QTimer.singleShot(0, self._align) 

    def _controls_below(self):
        """napari's controls of the layer if the dock is right above napari's dock
        of the layer controls."""

        with suppress(AttributeError, RuntimeError):
            qt_viewer = self.tools.viewer.window._qt_viewer
            controls = qt_viewer.dockLayerControls
            dock = self.dock
            if dock.isFloating() or controls.isFloating() or controls.isHidden():
                return None
            ours, theirs = dock.geometry(), controls.geometry()
            if (ours.left(), ours.width()) == (theirs.left(), theirs.width()) and (
                0 <= theirs.top() - ours.bottom() <= 12  # (the dock separator)
            ):
                return self._controls
        return None

    def _align(self) -> None:
        """Place the tool buttons above napari's buttons (see TOOL_BUTTONS) if the
        dock is right above napari's layer controls, else next to each other, and
        the switch at the right of the row (after the tool buttons if the row is
        too narrow)."""

        with suppress(RuntimeError):  # (deleted)
            x = 0
            below = self._controls_below()
            for tool, (_, name, _) in TOOL_BUTTONS.items():
                button = self.tool_buttons[tool]
                napari_button = getattr(below, name, None)
                with suppress(RuntimeError):
                    if napari_button is not None and napari_button.isVisible():
                        x = self.tool_row.mapFromGlobal(
                            napari_button.mapToGlobal(QPoint(0, 0))
                        ).x()
                button.move(x, 0)
                x += button.width() + 4
            switch = self.mode_switch
            switch.adjustSize()
            self.tool_row.setMinimumWidth(x + switch.width())  # (not cut off)
            switch.move(max(x, self.tool_row.width() - switch.width()), 0)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._schedule_align()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._schedule_align()

    # icons in the theme's color

    def _set_icons(self, event=None) -> None:
        """Give the buttons their icons in the theme's icon color. The tool buttons are napari's mode buttons, which draw their icon as
        the indicator's image."""

        theme = self.tools.viewer.theme
        for tool, (icon, _, _) in TOOL_BUTTONS.items():
            path = icon_path(icon, theme)
            self.tool_buttons[tool].setStyleSheet(
                f'QtModeRadioButton::indicator {{ image: url("{path}"); }}'
                if path
                else ''
            )
        for boundary, (icon, _) in BOUNDARY_BUTTONS.items():
            button = self.boundary_buttons[boundary]
            path = icon_path(icon, theme)
            button.setIcon(QIcon(path))

    # clean up

    def disconnect_viewer(self) -> None:
        """Stop following the viewer, and leave napari's button group."""

        viewer = self.tools.viewer
        for signal, slot in (
            (viewer.layers.selection.events.active, self._update),
            (viewer.layers.events.inserted, self._update),
            (viewer.layers.events.removed, self._update),
            (viewer.events.theme, self._set_icons),
        ):
            with suppress(AttributeError, TypeError, ValueError):
                signal.disconnect(slot)
        self.layer = None
        self._join_controls()

