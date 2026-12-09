"""Widget-level tests for lobby presets (BUGS.md item 16).

Kept apart from test_lobby.py, which touches no widget at all: these build a
real LobbyWindow, on Qt's offscreen platform so they still need no display.
A preset must never move the data path, the output paths or the session, and
applying one must show only the bands found under the current path, alerting
when its band setup and those bands differ. Written as plain pytest
functions, but also runnable directly (`python3 tests/test_lobby_presets.py`).
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Same isolation as test_lobby.py, plus a platform that needs no display.
os.environ['QTSTAMP_CONFIG_DIR'] = os.path.join(
    tempfile.gettempdir(), 'qtstamp-test-no-such-user-dir')
os.environ.pop('QTSTAMP_STATE_DIR', None)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6 import QtWidgets

from qtstamp import lobby
from qtstamp import state

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _dataset(root, name, bands):
    "A directory-per-band dataset; one (empty) PNG per band is enough for discovery."
    path = os.path.join(root, name)
    for band in bands:
        os.makedirs(os.path.join(path, band))
        open(os.path.join(path, band, 'obj.png'), 'wb').close()
    return path


def _lobby(tmpdir, data_path):
    w = lobby.LobbyWindow(state_dir_override=os.path.join(tmpdir, 'state'))
    w.classifications_edit.setText(os.path.join(tmpdir, 'Classifications'))
    w.path_edit.setText(data_path)
    w._on_identity_changed()
    return w


class _Alerts:
    "Records QMessageBox.warning calls instead of opening a modal dialog."

    def __enter__(self):
        self.calls = []
        self._original = QtWidgets.QMessageBox.warning
        QtWidgets.QMessageBox.warning = (
            lambda parent, title, text, *args, **kwargs: self.calls.append((title, text)))
        return self

    def __exit__(self, *exc):
        QtWidgets.QMessageBox.warning = self._original


def _pick_preset(w, name, preset):
    "Saves `preset` where the bar looks and picks it, as a user would from the dropdown."
    os.makedirs(w.preset_write_dir, exist_ok=True)
    with open(os.path.join(w.preset_write_dir, f'{name}.json'), 'w') as f:
        json.dump(preset, f)
    w.preset_bar.refresh()
    w.preset_bar._on_activated(w.preset_bar.combo.findText(name))


def test_preset_never_changes_paths_or_session(tmpdir):
    a = _dataset(tmpdir, 'A', ['I', 'J'])
    b = _dataset(tmpdir, 'B', ['J', 'Y'])
    w = _lobby(tmpdir, a)
    w.output_path_edit.setText(os.path.join(tmpdir, 'out'))
    before = (w._identity_tuple(), w.output_path_edit.text(), w.seed_enabled_cb.isChecked())

    with _Alerts():
        w._apply_preset({'data_path': b, 'output_path': os.path.join(tmpdir, 'elsewhere'),
                         'classifications_path': os.path.join(tmpdir, 'other_cls'),
                         'session_name': 'other', 'seed_enabled': True, 'seed_value': 7,
                         'mosaic_ncols': 3})

    assert (w._identity_tuple(), w.output_path_edit.text(),
            w.seed_enabled_cb.isChecked()) == before
    assert w._applied_identity == w._identity_tuple()
    assert w.ncols_spin.value() == 3  # the portable part still applies
    assert 'Preset keys ignored' in w.log_view.toPlainText()


def test_preset_snapshot_holds_no_local_keys(tmpdir):
    w = _lobby(tmpdir, _dataset(tmpdir, 'A', ['I']))
    snapshot = w._preset_snapshot()
    assert not (lobby.PRESET_LOCAL_KEYS & set(snapshot))
    assert 'scheme_rows' in snapshot and 'color_bands' in snapshot


def test_preset_shows_only_found_bands_and_alerts_on_mismatch(tmpdir):
    w = _lobby(tmpdir, _dataset(tmpdir, 'A', ['I', 'J', 'Y']))
    with _Alerts() as alerts:
        _pick_preset(w, 'mine', {'main_band': 'J', 'color_bands': ['J', 'Y', 'H'],
                                 'rgb_composites': []})
    assert w._checked_color_bands() == ['J', 'Y']
    assert len(alerts.calls) == 1
    text = alerts.calls[0][1]
    assert 'not shown: H' in text
    assert 'not used by the preset: I' in text


def test_matching_preset_raises_no_alert(tmpdir):
    w = _lobby(tmpdir, _dataset(tmpdir, 'A', ['I', 'J', 'Y']))
    with _Alerts() as alerts:
        _pick_preset(w, 'mine', {'main_band': 'J', 'color_bands': ['I', 'Y'],
                                 'rgb_composites': []})
    assert w._checked_color_bands() == ['I', 'Y']
    assert alerts.calls == []


def test_preset_rescans_before_ticking(tmpdir):
    a = _dataset(tmpdir, 'A', ['I', 'J'])
    w = _lobby(tmpdir, a)
    _dataset(tmpdir, 'A', ['Y'])  # appears after the lobby's last scan
    with _Alerts() as alerts:
        _pick_preset(w, 'mine', {'main_band': 'I', 'color_bands': ['J', 'Y'],
                                 'rgb_composites': []})
    assert w._checked_color_bands() == ['J', 'Y']
    assert alerts.calls == []


def test_restore_previous_puts_back_bands_without_alerting(tmpdir):
    w = _lobby(tmpdir, _dataset(tmpdir, 'A', ['I', 'J', 'Y']))
    w._populate_color_bands_list(w.available_bands, {'I'})
    with _Alerts() as alerts:
        _pick_preset(w, 'mine', {'main_band': 'I', 'color_bands': ['J', 'Y'],
                                 'rgb_composites': []})
        w.preset_bar._on_restore_clicked()
    assert w._checked_color_bands() == ['I']
    assert alerts.calls == []  # the restored setup leaves J and Y unused, and says nothing


def test_old_preset_with_data_path_leaves_the_sessions_record_alone(tmpdir):
    # Item 16's second symptom: a preset used to move the path without moving
    # the applied identity, so the next focus-out saved it as A's record.
    a = _dataset(tmpdir, 'A', ['I', 'J'])
    b = _dataset(tmpdir, 'B', ['J', 'Y'])
    w = _lobby(tmpdir, a)
    w._populate_color_bands_list(w.available_bands, {'I'})
    a_id = w._session_id()
    w._save_session_record()

    with _Alerts():
        _pick_preset(w, 'old', {'data_path': b, 'main_band': 'J',
                                'color_bands': ['J', 'Y'], 'rgb_composites': []})
    w._on_identity_changed()

    record = state.load_session_config(a_id, w._classifications_dir())
    assert record['color_bands'] == ['I']
    assert w.path_edit.text() == a


def test_lens_type_preset_resumes_its_csv_without_unknown_labels(tmpdir):
    # A major button writes its own name into subclassification too, so a
    # bare 'A' there is known, not an unknown subclass to prompt about.
    shipped = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           'qtstamp', 'defaults', 'presets', 'Lens_type_AGN.json')
    with open(shipped) as f:
        preset = json.load(f)
    w = _lobby(tmpdir, _dataset(tmpdir, 'pngs', ['png']))
    w._apply_preset(preset, warn=False)
    csv_path = os.path.join(tmpdir, 'c.csv')
    with open(csv_path, 'w') as f:
        f.write(',file_name,classification,subclassification\n'
                '0,a.png,A,A\n1,b.png,C,Lensing AGN\n2,c.png,B,Group/cluster\n'
                '3,d.png,"Lens, but wrong AGN","Lens, but wrong AGN"\n'
                '4,e.png,Not a lens,Not a lens\n5,f.png,A,Lensed type 2\n')
    assert w._unknown_classification_labels(csv_path) == ([], [])


def test_lobby_and_viewer_report_the_same_unknown_labels(tmpdir):
    "REFACTOR step 6: both go through cli.unknown_labels, given the scheme the viewer is launched with."
    w = _lobby(tmpdir, _dataset(tmpdir, 'pngs', ['png']))
    w._populate_scheme_table([
        {'type': 'major', 'major': 'A', 'sub': '', 'key': '1'},
        {'type': 'major', 'major': 'B', 'sub': '', 'key': ''},          # no key: no button made
        {'type': 'subclass', 'major': 'A', 'sub': 'Ring', 'key': 'r'}])
    csv_path = os.path.join(tmpdir, 'c.csv')
    with open(csv_path, 'w') as f:
        f.write(',file_name,classification,subclassification\n'
                '0,a.png,A,Ring\n1,b.png,B,B\n2,c.png,Q,Spiral\n3,d.png,Empty,None\n')
    assert w._unknown_classification_labels(csv_path) == (['B', 'Q'], ['B', 'Spiral'])
    classifications, _ = w.build_classifications_string()
    from qtstamp import cli
    import pandas as pd
    viewer_view = cli.unknown_labels(pd.read_csv(csv_path, index_col=0),
                                     cli.parse_classifications(classifications))
    assert (sorted(viewer_view['classification']), sorted(viewer_view['subclassification'])) == \
        (['B', 'Q'], ['B', 'Spiral'])


def test_chained_run_without_output_path_refuses_before_the_mosaic(tmpdir):
    "BUGS 52: the out-of-the-box mode is chained and the output path empty."
    w = _lobby(tmpdir, _dataset(tmpdir, 'pngs', ['png']))
    assert w.mode_combo.currentIndex() == lobby.MODE_CHAINED
    launched, logged = [], []
    w._launch_stage1_chained = lambda *args: launched.append(args)
    w.log = logged.append
    w.output_path_edit.setText('  ')
    w.on_run_clicked()
    assert launched == []
    assert any('output path' in line for line in logged)
    w.output_path_edit.setText(os.path.join(tmpdir, 'out'))
    w.on_run_clicked()
    assert len(launched) == 1


def test_starting_without_a_data_path_keeps_the_composites(tmpdir):
    """BUGS 50: with nothing scanned, every composite band counted as "not found under the
    data path" and the table was emptied -- and stayed empty once a path was set."""
    w = lobby.LobbyWindow(state_dir_override=os.path.join(tmpdir, 'state'))
    assert w._composite_rows() == [('H', 'Y', 'I'), ('H', 'J', 'Y')]
    assert 'cleared' not in w.log_view.toPlainText()
    w.close()


def test_starting_from_a_seeded_config_raises_nothing(tmpdir):
    "BUGS 51: applying the saved seed fired the identity slot before there was an identity."
    state_dir = os.path.join(tmpdir, 'state')
    os.makedirs(state_dir)
    with open(os.path.join(state_dir, lobby.LOBBY_CONFIG_NAME), 'w') as f:
        json.dump({'seed_enabled': True, 'seed_value': 7}, f)
    raised = []
    real_hook, sys.excepthook = sys.excepthook, lambda *exc: raised.append(exc)
    try:
        w = lobby.LobbyWindow(state_dir_override=state_dir)
    finally:
        sys.excepthook = real_hook
    assert raised == []
    assert w._current_seed() == 7 and w._applied_identity[2] == 7
    w.close()


def test_bands_are_found_for_a_path_typed_with_a_tilde(tmpdir):
    data = _dataset(os.path.join(tmpdir, 'home'), 'stamps', ['g', 'r'])
    os.makedirs(os.path.join(data, 'Classifications'))      # in the data, but not a band
    os.makedirs(os.path.join(data, '.qtstamp'))
    real_home = os.environ.get('HOME')
    os.environ['HOME'] = os.path.join(tmpdir, 'home')
    try:
        w = _lobby(tmpdir, '~/stamps')
        assert w.available_bands == ['g', 'r']
        w.close()
    finally:
        if real_home is None:
            del os.environ['HOME']
        else:
            os.environ['HOME'] = real_home


def test_a_flat_directory_of_images_is_one_band(tmpdir):
    data = os.path.join(tmpdir, 'flat')
    os.makedirs(data)
    for name in ('a.JPG', 'b.png'):
        open(os.path.join(data, name), 'wb').close()
    w = _lobby(tmpdir, data)
    assert w.available_bands == [lobby.fits_io.FLAT_BAND] and not w.mef
    w.main_band_combo.setCurrentText(lobby.fits_io.FLAT_BAND)
    assert w._band_argv() == ['-b', '.', '-B', '', '--rgb-composites', '']
    assert lobby.count_band_images(data, w._viewer_bands(data)) == 2
    w.close()


def _save_preset(w, name, include=()):
    "Clicks Save as... with `name` typed and the `include` boxes ticked; returns the file."
    w.preset_bar._ask_preset_name = lambda: (name, frozenset(include))
    w.preset_bar._on_save_clicked()
    with open(os.path.join(w.preset_write_dir, f'{name}.json')) as f:
        return json.load(f)


def test_save_as_leaves_out_seed_and_paths_by_default(tmpdir):
    w = _lobby(tmpdir, _dataset(tmpdir, 'A', ['I']))
    w.seed_enabled_cb.setChecked(True)
    w.seed_spin.setValue(42)
    w.output_path_edit.setText(os.path.join(tmpdir, 'out'))
    saved = _save_preset(w, 'plain')
    assert not (lobby.PRESET_LOCAL_KEYS & set(saved))
    assert lobby.PRESET_INCLUDES_KEY not in saved
    assert 'scheme_rows' in saved
    w.close()


def test_save_as_can_include_seed_and_paths_and_stores_paths_absolute(tmpdir):
    a = _dataset(tmpdir, 'A', ['I'])
    w = _lobby(tmpdir, a)
    w.seed_enabled_cb.setChecked(True)
    w.seed_spin.setValue(42)
    cwd = os.getcwd()
    os.chdir(tmpdir)
    try:
        w.output_path_edit.setText('out')          # relative: stored absolute
        seed_only = _save_preset(w, 'seed', include={'seed'})
        both = _save_preset(w, 'both', include={'seed', 'paths'})
    finally:
        os.chdir(cwd)
    assert seed_only[lobby.PRESET_INCLUDES_KEY] == ['seed']
    assert (seed_only['seed_enabled'], seed_only['seed_value']) == (True, 42)
    assert 'data_path' not in seed_only
    assert both[lobby.PRESET_INCLUDES_KEY] == ['paths', 'seed']
    assert both['data_path'] == os.path.abspath(a)
    assert both['output_path'] == os.path.join(os.path.abspath(tmpdir), 'out')
    assert 'session_name' not in both and 'dock_state' not in both
    w.close()


def test_preset_with_included_paths_switches_dataset_without_item_16(tmpdir):
    """An opted-in data path goes through the identity change: A keeps its own
    record, B's bands are ticked against B's scan, and Restore goes back to A."""
    a = _dataset(tmpdir, 'A', ['I', 'J'])
    b = _dataset(tmpdir, 'B', ['J', 'Y', 'H'])
    w = _lobby(tmpdir, a)
    w._populate_color_bands_list(w.available_bands, {'I'})
    a_id = w._session_id()
    w._save_session_record()

    with _Alerts() as alerts:
        _pick_preset(w, 'to_b', {lobby.PRESET_INCLUDES_KEY: ['paths', 'seed'],
                                 'data_path': b, 'output_path': os.path.join(tmpdir, 'out'),
                                 'classifications_path': os.path.join(tmpdir, 'Classifications'),
                                 'seed_enabled': True, 'seed_value': 7,
                                 'main_band': 'J', 'color_bands': ['Y', 'H'],
                                 'rgb_composites': []})
    assert w.path_edit.text() == b
    assert w.output_path_edit.text() == os.path.join(tmpdir, 'out')
    assert w._current_seed() == 7
    assert w._applied_identity == w._identity_tuple()
    assert w.available_bands == ['H', 'J', 'Y']
    assert w._checked_color_bands() == ['H', 'Y']
    assert alerts.calls == []
    assert 'Preset keys ignored' not in w.log_view.toPlainText()
    w._on_identity_changed()       # a focus-out must not write B's setup into A's record
    assert state.load_session_config(a_id, w._classifications_dir())['color_bands'] == ['I']

    with _Alerts():
        w.preset_bar._on_restore_clicked()
    assert w.path_edit.text() == a
    assert w._current_seed() is None
    assert w._checked_color_bands() == ['I']
    w.close()


def test_old_preset_with_seed_keys_but_no_includes_leaves_the_seed_alone(tmpdir):
    "Presets saved before item 16 carry seed_enabled/seed_value; they stay ignored."
    w = _lobby(tmpdir, _dataset(tmpdir, 'A', ['I']))
    w.seed_enabled_cb.setChecked(True)
    w.seed_spin.setValue(5)
    with _Alerts():
        _pick_preset(w, 'old', {'seed_enabled': False, 'seed_value': 0, 'mosaic_ncols': 3})
    assert w._current_seed() == 5
    assert w.ncols_spin.value() == 3
    w.close()


# --- "Use a temporary folder" -------------------------------------------------

def _with_temp_root(tmpdir, body):
    "Run `body()` with the system temp dir pointed at `tmpdir`."
    saved = tempfile.tempdir
    tempfile.tempdir = os.path.join(str(tmpdir), 'systemp')
    os.makedirs(tempfile.tempdir)
    try:
        return body()
    finally:
        tempfile.tempdir = saved


class _FakeProc:
    "What `_launch_fire_and_forget` returns, with a `finished` the test fires."

    def __init__(self):
        self.slots = []
        self.finished = self

    def connect(self, slot):
        self.slots.append(slot)

    def exit(self):
        for slot in self.slots:
            slot(0, None)


def test_chained_run_with_a_temporary_folder_needs_no_output_path(tmpdir):
    w = _lobby(tmpdir, _dataset(tmpdir, 'pngs', ['png']))
    launched = []
    w._launch_stage1_chained = lambda *args: launched.append(args)
    w.log = lambda *_: None
    w.output_path_edit.setText('')
    w.output_temp_cb.setChecked(True)
    assert not w.output_path_edit.isEnabled() and not w.output_browse_btn.isEnabled()
    w.on_run_clicked()
    assert len(launched) == 1
    w.close()


def test_stage_two_temp_folder_lives_as_long_as_its_viewers(tmpdir):
    from qtstamp import paths
    from qtstamp.imaging import MOSAIC_CSV_PREFIX, classification_csv_base

    def body():
        data = _dataset(tmpdir, 'A', ['I'])
        w = _lobby(tmpdir, data)
        cdir = os.path.join(tmpdir, 'Classifications')
        os.makedirs(cdir, exist_ok=True)
        with open(os.path.join(cdir, classification_csv_base(MOSAIC_CSV_PREFIX, '', 1)
                               + '.csv'), 'w') as f:
            f.write('file_name,classification\nobj.png,1\n')
        w.output_temp_cb.setChecked(True)
        w.log = lambda *_: None
        procs, argvs = [], []

        def launch(argv):
            argvs.append(argv)
            procs.append(_FakeProc())
            return procs[-1]
        w._launch_fire_and_forget = launch
        out = paths.temp_output_dir(data, '', None)

        def stage_two():
            w._stage1_extraction_context = {
                'source_path': data, 'name': '', 'seed': None, 'bands': ['I'],
                'mef': False, 'classifications_dir': cdir}
            w.on_stage1_finished(0, None)

        stage_two()
        assert out in argvs[-1]
        assert os.listdir(os.path.join(out, 'I')) == ['obj.png']
        stage_two()                             # a second viewer on the same session
        procs[0].exit()
        assert os.path.exists(os.path.join(out, 'I', 'obj.png'))
        procs[1].exit()
        assert not os.path.exists(out)
        assert os.listdir(os.path.join(data, 'I')) == ['obj.png']

        stage_two()                             # closing the lobby kills the viewer
        assert os.path.isdir(out)
        w.close()
        assert not os.path.exists(out)
    _with_temp_root(tmpdir, body)


def test_temporary_folder_choice_is_remembered_and_travels_with_paths(tmpdir):
    w = _lobby(tmpdir, _dataset(tmpdir, 'A', ['I']))
    w.output_temp_cb.setChecked(True)
    assert 'output_temp' not in _save_preset(w, 'plain')
    with_paths = _save_preset(w, 'paths', include={'paths'})
    assert with_paths['output_temp'] is True
    w.close()                                   # saves the config
    w = lobby.LobbyWindow(state_dir_override=os.path.join(tmpdir, 'state'))
    assert w.output_temp_cb.isChecked() and not w.output_path_edit.isEnabled()
    w.output_temp_cb.setChecked(False)
    with _Alerts():
        _pick_preset(w, 'paths', with_paths)
    assert w.output_temp_cb.isChecked()
    w.close()


if __name__ == '__main__':
    import inspect
    import traceback

    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith('test_') and callable(f)]
    failures = 0
    for name, func in tests:
        try:
            if 'tmpdir' in inspect.signature(func).parameters:
                with tempfile.TemporaryDirectory() as d:
                    func(d)
            else:
                func()
        except Exception:
            failures += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
