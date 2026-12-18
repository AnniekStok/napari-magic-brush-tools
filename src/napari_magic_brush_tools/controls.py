"""The plugin's dock widget, above napari's layer controls, with additional painting
and label editing controls:
- dropdown menu to select a matching image layer to link to (linked when chosen).
- controls: tolerance slider for the brushes, smoothness slider for dilate/erode/smooth, a slider for label 1 <-> label 2 to control the cut position.
- four buttons: snappy eraser, snappy brush, 'fragmentation' tool for splitting and merging labels, and a dilate / erode / smooth tool.
- for the brushes only: the type of boundaries, as a switch: light to dark edges for objects like nuclei and dark-light-dark transitions for membranes.
"""

from __future__ import annotations

import tempfile
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from napari._qt.widgets.qt_mode_buttons import QtModeRadioButton
from napari.layers import Labels
from napari.utils.events import Event
from qtpy.QtCore import QEvent, QSize, Qt, QTimer
from qtpy.QtGui import QIcon
from qtpy.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from superqt import QLabeledDoubleSlider

from napari_magic_brush_tools.keybindings import (
    ERASE_TOOL,
    FRAGMENT_TOOL,
    MORPH_TOOL,
    PAINT_TOOL,
)

if TYPE_CHECKING:
    from napari_magic_brush_tools.editor import LabelEditor
    from napari_magic_brush_tools.magic_brush_tools import MagicBrushTools

# boundary button icons and explanation
BOUNDARY_BUTTONS = {
    'nuclei': (
        'nuclei-edges.svg',
        (
            'Nuclei-like boundaries: an edge from bright to dark. The snapped '
            'brush stops at the edge.'
        ),
    ),
    'membranes': (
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
        (
            'Snapped eraser (Shift+1): erases the region grown from the mouse up to '
            'the edges of the linked image, within the brush.'
        ),
    ),
    PAINT_TOOL: (
        'paint-snap.svg',
        (
            'Snapped paint brush (Shift+2): paints the region grown from the mouse up '
            'to the edges of the linked image, within the brush.'
        ),
    ),
    FRAGMENT_TOOL: (
        'fragment.svg',
        (
            'Fragment tool (Shift+3) for splitting and merging labels. \n To split a '
            'label in two, click on one side of the label, and then shift+click '
            'elsewhere on the label to set two seeds. The split will happen somewhere '
            'between these two points depending on the linked intensity image and '
            'the shape of the label. The split is previewed with outlines, you can move the '
            'cut position with the slider (or . and ,). Confirm with ENTER and discard with'
            'ESCAPE. Shift+right click deletes the second part instead of assigning a new label. '
            'Shift+click in another label merges the two clicked labels. Follows n edit dims'
        ),
    ),
    MORPH_TOOL: (
        'erode-dilate-smooth.svg',
        (
            'Dilate / erode / smooth tool (Shift+4): the current (clicked) label is outlined '
            'in green. [ erodes it, ] dilates it and \\ smooths it. Confirm with ENTER. Follows n edit dims and preserve labels.'
        ),
    ),
}

# the setting of the slider with each tool (None: the others), and its tooltip
SLIDERS = {
    None: (
        'tolerance',
        (
            'Change with . and , buttons. The snapped paint brush and eraser grow '
            'from the pixel under the mouse up to edges in the image. Changing the '
            'tolerance impacts what is perceived as flat, so an increased tolerance '
            'crosses weaker edges.'
        ),
    ),
    MORPH_TOOL: (
        'smoothness',
        (
            'Change with . and , buttons. How much \\ smooths the label of the '
            'dilate / erode / smooth tool.'
        ),
    ),
}


def icon_path(name: str, theme: str) -> str | None:
    """An icon of the icons folder in the icon color of a napari theme, None if it
    is not there."""

    path = Path(__file__).parent / 'icons' / name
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

        # tolerance and smoothness slider
        self.slider = QLabeledDoubleSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0.0, 1.0)
        self.slider.setSingleStep(0.05)
        self.slider.setDecimals(2)
        self.slider.valueChanged.connect(self._on_slider_changed)
        self.slider_label = QLabel()
        grid.addWidget(self.slider_label, 2, 0)
        grid.addWidget(self.slider, 2, 1)

        # split slider for fragment tool
        self.split_labels = (QLabel('1'), QLabel('2'))
        self.split_labels[0].setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.split_slider = QSlider(Qt.Orientation.Horizontal)
        self.split_slider.setRange(0, 100)
        self.split_slider.valueChanged.connect(self._on_split_slider_changed)
        self.split_widget = QWidget()
        split_layout = QHBoxLayout(self.split_widget)
        split_layout.setContentsMargins(0, 0, 0, 0)
        split_layout.addWidget(self.split_slider)
        split_layout.addWidget(self.split_labels[1])
        for widget in (*self.split_labels, self.split_slider):
            widget.setToolTip(
                'Change with . and , buttons. Where the cut of the previewed split '
                'lies: the handle divides the label into part 1 and part 2 '
                '(magenta: new label, red: deleted), by size.'
            )
        grid.addWidget(self.split_labels[0], 2, 0)
        grid.addWidget(self.split_widget, 2, 1)
        self.split_labels[0].hide()
        self.split_widget.hide()

        # tool buttons
        self.tool_row = QWidget()
        self.tool_row.setFixedHeight(28)
        row_layout = QHBoxLayout(self.tool_row)
        row_layout.setContentsMargins(34, 0, 0, 0) # add margin to the left to line up with napari's eraser
        row_layout.setSpacing(2)
        self.tool_buttons: dict[str, QtModeRadioButton] = {}
        for tool, (_, tooltip) in TOOL_BUTTONS.items():
            button = QtModeRadioButton(
                self, 'magic_brush_tool', None, tooltip=tooltip
            )
            button.setAutoExclusive(False)
            button.clicked.connect(partial(self._on_tool_clicked, tool))
            self.tool_buttons[tool] = button
            row_layout.addWidget(button)
        row_layout.addStretch(1)

        # buttons to switch modes
        self.mode_switch = QWidget()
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
        self.boundary_buttons['nuclei'].setChecked(True)

        # preserve interfaces checkbox for the morph tool
        self.interfaces_checkbox = QCheckBox('preserve interfaces')
        self.interfaces_checkbox.setToolTip(
            'Eroding and smoothing keep the borders with touching labels.'
        )
        self.interfaces_checkbox.setFixedHeight(28)
        self.interfaces_checkbox.setChecked(True)
        self.interfaces_checkbox.toggled.connect(self._on_interfaces_toggled)
        self.interfaces_checkbox.hide()

        row_layout.addWidget(self.mode_switch)
        row_layout.addWidget(self.interfaces_checkbox)
        grid.addWidget(self.tool_row, 3, 0, 1, 2)

        # keep size otherwise the layers list jumps up and down when switching between labels and non-labels layers.
        for widget in (self.tool_row, self.mode_switch):
            widget.setProperty('foreground', True)
        for widget in (
            self.box,
            self.slider_label,
            self.slider,
            self.tool_row,
        ):
            policy = widget.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            widget.setSizePolicy(policy)

        # connect to layer updates
        viewer = tools.viewer
        viewer.layers.selection.events.active.connect(self._update)
        viewer.layers.events.inserted.connect(self._update)
        viewer.layers.events.removed.connect(self._update)
        with suppress(AttributeError):
            viewer.events.theme.connect(self._set_icons)
        self._update()

    @property
    def editor(self) -> LabelEditor | None:
        return self.tools.editors.get(self.layer) if self.layer else None

    # dock

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ParentChange:
            parent = self.parentWidget()
            if isinstance(parent, QDockWidget):
                self.dock = parent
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

    # active layer

    def _update(self, event: Event | None = None) -> None:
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

            def join_later() -> None:
                if self._controls is None and self.layer is not None:
                    self._join_controls()

            QTimer.singleShot(0, join_later)
            return
        for button in self.tool_buttons.values():
            self._controls.button_group.addButton(button)
        self._controls.button_group.buttonClicked.connect(self._on_napari_button)
        self.sync_tool()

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

    def _link_chosen(self, index: int | None = None) -> None:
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
            self.boundary_buttons[editor.boundary].setChecked(True)
            self.interfaces_checkbox.setChecked(editor.preserve_interfaces)
        for widget in (
            self.slider_label,
            self.slider,
            self.tool_row,
        ):
            widget.setVisible(linked)
        self.sync_tool()
        self._set_icons()

    def update_slider(self) -> None:
        """Show the editor's tolerance, smoothness, or split slider, and the switch or the
        checkbox, depending on the active tool."""

        editor = self.editor
        tool = None if editor is None else editor.active_tool()
        setting, tooltip = SLIDERS.get(tool, SLIDERS[None])
        self.slider_label.setText(f'{setting}:')
        self.slider.setToolTip(tooltip)
        fragment = tool == FRAGMENT_TOOL
        splitting = fragment and editor.splitting()
        if editor is not None:  # (else show_tools hides the rows)
            self.slider_label.setVisible(not fragment)
            self.slider.setVisible(not fragment)
            blocked = self.slider.blockSignals(True)
            self.slider.setValue(getattr(editor, setting))
            self.slider.blockSignals(blocked)
        self.split_labels[0].setVisible(fragment)
        self.split_widget.setVisible(fragment)
        self.split_widget.setEnabled(splitting)
        self.split_labels[0].setEnabled(splitting)
        self.mode_switch.setVisible(tool not in (FRAGMENT_TOOL, MORPH_TOOL))
        self.interfaces_checkbox.setVisible(tool == MORPH_TOOL)
        deleting = splitting and editor._split['delete']
        # the colors of the outlines: green, and magenta (new label) or red (deleted)
        for label, color in zip(
            self.split_labels,
            ('rgb(0, 255, 0)', 'rgb(255, 0, 0)' if deleting else 'rgb(255, 0, 255)'),
            strict=True,
        ):
            label.setStyleSheet(f'color: {color}; font-weight: bold;')
        self.split_slider.blockSignals(True)
        self.split_slider.setValue(
            round(editor.split_position * 100) if splitting else 100 // 2
        )
        self.split_slider.blockSignals(False)

    def _on_slider_changed(self, value: float) -> None:
        if (editor := self.editor) is not None:
            setting = SLIDERS.get(editor.active_tool(), SLIDERS[None])[0]
            getattr(editor, f'set_{setting}')(value)

    def _on_split_slider_changed(self, value: int) -> None:
        if (editor := self.editor) is not None:
            editor.set_split_position(value / 100)

    def _on_interfaces_toggled(self, checked: bool) -> None:
        if (editor := self.editor) is not None:
            editor.set_preserve_interfaces(checked)
            self.tools.settings(self.layer)['preserve_interfaces'] = checked

    def _on_boundary_clicked(self, boundary: str) -> None:
        if (editor := self.editor) is not None:
            editor.set_boundary(boundary)
            self.tools.settings(self.layer)['boundary'] = boundary

    # tools

    def _on_tool_clicked(self, tool: str) -> None:
        if (editor := self.editor) is not None:
            editor.set_tool(tool)
        self.sync_tool()

    def _on_napari_button(self, button: QAbstractButton) -> None:
        """Deactivate the special tool."""

        if button in self.tool_buttons.values():
            return
        if (editor := self.editor) is not None and editor.tool is not None:
            editor.set_tool(None)

    def sync_tool(self) -> None:
        """Check the button of the editor's tool, or napari's."""

        editor = self.editor
        tool = editor.active_tool() if editor is not None else None
        self.update_slider()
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

    # icons in the theme's color

    def _set_icons(self, event: Event | None = None) -> None:
        """Give the buttons their icons in the theme's icon color. The tool buttons are napari's mode buttons, which draw their icon as
        the indicator's image."""

        theme = self.tools.viewer.theme
        for tool, (icon, _) in TOOL_BUTTONS.items():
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

