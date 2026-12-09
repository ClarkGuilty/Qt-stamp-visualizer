# This Python file uses the following encoding: utf-8
"""Shared, generic Qt widgets used by both mosaic.py and single_viewer.py.
"""

import copy
import glob
import json
import os
import re
from functools import partial
from os.path import basename, join, splitext

from PySide6 import QtWidgets
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QIntValidator, QPalette

from . import paths


class AlignDelegate(QtWidgets.QStyledItemDelegate):
    "https://stackoverflow.com/a/54262963/10555034"
    def initStyleOption(self, option, index):
        super(AlignDelegate, self).initStyleOption(option, index)
        option.displayAlignment = Qt.AlignCenter


class ClickableComboBox(QtWidgets.QComboBox):
    "QComboBox that opens its dropdown on a click anywhere in its body, not just the arrow."
    def mousePressEvent(self, event):
        self.showPopup()
        super().mousePressEvent(event)


class LabelledIntField(QtWidgets.QWidget):
    "Widget for the page number."
    "https://www.fundza.com/pyqt_pyside2/pyqt5_int_lineedit/index.html"
    def __init__(self, title, initial_value,  total_pages):
        QtWidgets.QWidget.__init__(self)
        layout = QtWidgets.QHBoxLayout()
        self.setLayout(layout)
        self.fontsize = 18
        self.label = QtWidgets.QLabel()
        self.label.setText(title)
        self.label.setFont(QFont("Arial",self.fontsize,weight=QFont.Bold))
        layout.addWidget(self.label)

        self.lineEdit = QtWidgets.QLineEdit(self)
        self.lineEdit.setFocusPolicy(Qt.ClickFocus)
        self.lineEdit.setFixedWidth(50)
        self.lineEdit.setValidator(QIntValidator(1,total_pages))
        self.lineEdit.setText(str(initial_value+1))
        self.lineEdit.setFont(QFont("Arial",self.fontsize))
        self.lineEdit.setStyleSheet('background-color: black; color: gray')
        self.lineEdit.setAlignment(Qt.AlignRight)
        layout.addWidget(self.lineEdit)

        self.total_pages = QtWidgets.QLabel()
        self.total_pages.setText("/ "+str(total_pages))
        self.total_pages.setFont(QFont("Arial",self.fontsize))
        layout.addWidget(self.total_pages)

    def setInputText(self, input):
        self.lineEdit.setText(str(input+1))

    def getValue(self):
        return int(self.lineEdit.text())-1


class NamedLabel(QtWidgets.QWidget):
    "Widget to show unclickable label."
    "https://www.fundza.com/pyqt_pyside2/pyqt5_int_lineedit/index.html"
    def __init__(self, title, initial_value):
        QtWidgets.QWidget.__init__(self)
        layout = QtWidgets.QHBoxLayout()
        self.setLayout(layout)
        self.fontsize = 18

        self.name = QtWidgets.QLabel()
        self.name.setText(title)
        self.name.setFont(QFont("Arial",self.fontsize,weight=QFont.Bold))
        layout.addWidget(self.name)

        self.label = QtWidgets.QLineEdit(self)
        self.label.setFixedWidth(50)
        self.label.setEnabled(False)
        self.label.setText(str(initial_value))
        self.label.setFont(QFont("Arial",self.fontsize))
        self.label.setStyleSheet('background-color: black; color: gray')
        self.label.setAlignment(Qt.AlignRight)
        layout.addWidget(self.label)

    def setText(self, input):
        self.label.setText(str(input))


def add_checkable_menu_action(menu, label, checked=False):
    "Adds a plain checkable item (QWidgetAction-wrapped QCheckBox) to a QMenu, returns the checkbox."
    widget = QtWidgets.QWidget()
    layout = QtWidgets.QHBoxLayout(widget)
    layout.setContentsMargins(6,2,6,2)
    checkbox = QtWidgets.QCheckBox(label)
    checkbox.setChecked(checked)
    layout.addWidget(checkbox)
    action = QtWidgets.QWidgetAction(menu)
    action.setDefaultWidget(widget)
    menu.addAction(action)
    return checkbox


class CheckableSubMenu(QtWidgets.QMenu):
    "One checkable-item list inside a dropdown menu (or submenu)."
    def __init__(self, title, parent=None):
        super().__init__(title, parent)
        self._checkboxes = {}

    def add_check_item(self, key, label, checked=False):
        checkbox = add_checkable_menu_action(self, label, checked)
        self._checkboxes[key] = checkbox
        return checkbox

    def checked_keys(self):
        return [key for key, checkbox in self._checkboxes.items() if checkbox.isChecked()]

    def set_checked(self, key, checked):
        checkbox = self._checkboxes[key]
        checkbox.blockSignals(True)
        checkbox.setChecked(checked)
        checkbox.blockSignals(False)


class PanelRowPicker(QtWidgets.QWidget):
    """Dropdown letting the user assign fixed panels to display rows, one row per menu.
    With one row, its checklist is the dropdown itself, with no "Row 1" submenu.
    Every panel starts unchecked: set_row_panels sets them, without emitting rowChanged."""
    rowChanged = Signal(str, str, bool) #row_key, panel_key, checked

    def __init__(self, panel_keys, panel_labels, n_rows, parent=None):
        super().__init__(parent)
        self.panel_keys = panel_keys
        self.row_keys = [f"row_{i+1}" for i in range(n_rows)]
        self.button = QtWidgets.QToolButton()
        self.button.setText("Panels")
        self.button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        if n_rows == 1:
            self.menu = CheckableSubMenu("Panels", self.button)
        else:
            self.menu = QtWidgets.QMenu(self.button)
        self.button.setMenu(self.menu)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.addWidget(self.button)

        self.rows = {}
        for row_key in self.row_keys:
            if n_rows == 1:
                submenu = self.menu
            else:
                submenu = CheckableSubMenu(row_key.replace('_',' ').title(), self.menu)
                self.menu.addMenu(submenu)
            for panel_key in panel_keys:
                checkbox = submenu.add_check_item(panel_key, panel_labels[panel_key])
                checkbox.toggled.connect(partial(self._on_toggled, row_key, panel_key))
            self.rows[row_key] = submenu

    def _on_toggled(self, row_key, panel_key, checked):
        if checked:
            for other_row_key, submenu in self.rows.items():
                if other_row_key != row_key:
                    submenu.set_checked(panel_key, False)
        self.rowChanged.emit(row_key, panel_key, checked)

    def row_panels(self, row_key):
        return self.rows[row_key].checked_keys()

    def set_row_panels(self, row_key, panel_keys):
        submenu = self.rows[row_key]
        for panel_key in self.panel_keys:
            submenu.set_checked(panel_key, panel_key in panel_keys)


class SettingsMenu(QtWidgets.QWidget):
    "Dropdown of independent checkable settings that aren't mutually exclusive (no rows)."
    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.button = QtWidgets.QToolButton()
        self.button.setText(title)
        self.button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.menu = QtWidgets.QMenu(self.button)
        self.button.setMenu(self.menu)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.addWidget(self.button)

    def add_toggle(self, label, checked=False):
        return add_checkable_menu_action(self.menu, label, checked)


def join_nested(lines, sep=' | ', line_sep='\n'):
    return line_sep.join(sep.join(map(str, sub)) for sub in lines)


class BandNamesLabel(QtWidgets.QLabel):
    def updateText(self, status_plot_rows):
        self.setText(join_nested(status_plot_rows))


class MissingBandsNote(QtWidgets.QLabel):
    """Status-bar note naming the bands the shown object(s) have no data for (BUGS 36).

    Added with `statusBar().addWidget`, so it sits where the page messages go: a
    message covers it, and it comes back when the message ends. It is never shown or
    hidden by hand, which would override the status bar doing that; an empty note is
    simply invisible. Coloured with the palette, not a stylesheet: with a stylesheet
    the label re-shows itself on top of the message. The explicit minimum width lets
    long text clip (the tooltip has all of it) instead of widening the window."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(1)
        self.setContentsMargins(6, 2, 6, 2)
        palette = self.palette()
        palette.setColor(QPalette.Window, QColor('#a04000'))
        palette.setColor(QPalette.WindowText, Qt.white)
        self.setPalette(palette)

    def set_note(self, text):
        self.setText(text)
        self.setToolTip(text)
        self.setAutoFillBackground(bool(text))


def _sanitize_preset_name(name):
    "Strips path separators so a preset name can't escape its directory."
    return re.sub(r'[\\/]+', '_', name.strip())


class SavePresetDialog(QtWidgets.QDialog):
    """Asks for a preset name, plus one checkbox per optional group of keys.

    `options` is `[(key, label), ...]`; every box starts unchecked, so a preset
    holds only the portable part of the config unless the user asks for more.
    """

    def __init__(self, options=(), parent=None):
        super().__init__(parent)
        self.setWindowTitle("Save preset")
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel("Preset name:"))
        self.name_edit = QtWidgets.QLineEdit()
        layout.addWidget(self.name_edit)
        self.option_boxes = {}
        for key, label in options:
            box = QtWidgets.QCheckBox(label)
            layout.addWidget(box)
            self.option_boxes[key] = box
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def chosen(self):
        "`(name, frozenset of checked option keys)`."
        return (self.name_edit.text(),
                frozenset(k for k, box in self.option_boxes.items() if box.isChecked()))


class PredefinedConfigBar(QtWidgets.QWidget):
    """Row of controls for saving/loading named presets of a tool's config dict.

    Presets are plain JSON files, one per name. `directories` is a search path,
    most specific first -- the workspace's own state dir, then the presets
    shipped with the tool -- so a brand-new workspace is not an empty dropdown.
    A name found early shadows the same name found later,
    which is what lets a user override a shipped preset by saving their own
    under its name. Saving always goes to `write_dir` (the first entry),
    never back up the path: the later entries ship with the tool, read-only
    inside site-packages.

    "Save as..." offers one checkbox per `save_options` entry (`(key, label)`),
    all unchecked, and saves `get_config(include=<checked keys>)`.

    Picking one from the dropdown immediately applies it via `apply_config`; the
    config active right before that (`snapshot_config()`, by default
    `get_config` with every option included) is kept in memory so "Restore
    previous" can undo the swap without needing its own saved file -- including
    the optional keys, since the preset may have changed them. Restoring goes
    through `restore_config` when given, else `apply_config` -- the lobby uses
    it to skip the warnings it raises for a preset.
    """

    PLACEHOLDER = "(current, unsaved)"

    def __init__(self, directories, write_dir, get_config, apply_config, parent=None,
                 restore_config=None, save_options=(), snapshot_config=None):
        super().__init__(parent)
        self.directories = list(directories)
        self.write_dir = write_dir
        self.get_config = get_config
        self.apply_config = apply_config
        self.restore_config = restore_config or apply_config
        self.save_options = tuple(save_options)
        every_option = frozenset(k for k, _ in self.save_options)
        self.snapshot_config = snapshot_config or (lambda: get_config(include=every_option))
        self._pre_snapshot = None

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QtWidgets.QLabel("Preset:"))

        self.combo = QtWidgets.QComboBox()
        self.combo.setMinimumWidth(160)
        self.combo.setMaxVisibleItems(12)
        self.combo.activated.connect(self._on_activated)
        layout.addWidget(self.combo, 1)

        self.save_btn = QtWidgets.QPushButton("Save as...")
        self.save_btn.clicked.connect(self._on_save_clicked)
        layout.addWidget(self.save_btn)

        self.restore_btn = QtWidgets.QPushButton("Restore previous")
        self.restore_btn.setEnabled(False)
        self.restore_btn.setToolTip("Go back to the configuration held before a preset was loaded.")
        self.restore_btn.clicked.connect(self._on_restore_clicked)
        layout.addWidget(self.restore_btn)

        self.refresh()

    def refresh(self):
        "Rescans the search path for *.json presets, preserving the selection if still valid."
        current_name = self.combo.currentText() if self.combo.count() else None
        names = sorted(self._resolved().keys())
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem(self.PLACEHOLDER)
        self.combo.addItems(names)
        self.combo.setCurrentText(current_name if current_name in names else self.PLACEHOLDER)
        self.combo.blockSignals(False)

    def _resolved(self):
        """{preset name: path}, earlier directories on the search path winning.

        Built fresh on every refresh rather than cached: the state dir can gain
        presets while the lobby is open (the user saving one, or a sibling
        process), and a stale map would offer a name whose file is gone.
        """
        found = {}
        for directory in self.directories:
            if not os.path.isdir(directory):
                continue
            for f in glob.glob(join(directory, "*.json")):
                found.setdefault(splitext(basename(f))[0], f)
        return found

    def _on_activated(self, index):
        if index <= 0:
            return
        name = self.combo.itemText(index)
        path = self._resolved().get(name)
        if path is None:
            self.refresh()
            return
        try:
            with open(path) as f:
                preset = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            QtWidgets.QMessageBox.warning(self, "Load preset failed", f"Could not load '{name}':\n{exc}")
            self.refresh()
            return
        self._pre_snapshot = copy.deepcopy(self.snapshot_config())
        self.restore_btn.setEnabled(True)
        self.apply_config(preset)

    def _on_restore_clicked(self):
        if self._pre_snapshot is None:
            return
        self.restore_config(self._pre_snapshot)
        self._pre_snapshot = None
        self.restore_btn.setEnabled(False)
        self.combo.blockSignals(True)
        self.combo.setCurrentText(self.PLACEHOLDER)
        self.combo.blockSignals(False)

    def _ask_preset_name(self):
        "`(name, included option keys)`, or None if cancelled. A seam for tests."
        dialog = SavePresetDialog(self.save_options, parent=self)
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return None
        return dialog.chosen()

    def _on_save_clicked(self):
        answer = self._ask_preset_name()
        if answer is None:
            return
        name, include = answer
        name = _sanitize_preset_name(name)
        if not name:
            QtWidgets.QMessageBox.warning(self, "Save preset failed", "Preset name can't be empty.")
            return
        path = join(self.write_dir, f"{name}.json")
        existing = self._resolved().get(name)
        if existing is not None:
            # Shadowing a preset from further along the search path is not an
            # overwrite -- the shipped file stays where it is -- so
            # say which of the two is about to happen.
            question = (f"A preset named '{name}' already exists. Overwrite it?"
                        if paths.absolute(existing) == paths.absolute(path) else
                        f"'{name}' is provided by {os.path.dirname(existing)}.\n"
                        f"Save a local copy that takes precedence over it?")
            reply = QtWidgets.QMessageBox.question(
                self, "Overwrite preset?", question,
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No)
            if reply != QtWidgets.QMessageBox.Yes:
                return
        try:
            if not paths.ensure_dir(self.write_dir):
                raise OSError(f"{self.write_dir} is not writable")
            with open(path, 'w') as f:
                json.dump(self.get_config(include=include), f, ensure_ascii=False, indent=4)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "Save preset failed",
                                          f"Could not save '{name}':\n{exc}")
            return
        self.refresh()
        self.combo.blockSignals(True)
        self.combo.setCurrentText(name)
        self.combo.blockSignals(False)
