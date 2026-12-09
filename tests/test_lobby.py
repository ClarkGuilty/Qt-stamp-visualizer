"""Tests for lobby.py's Qt-free pieces: the headless CLI's config precedence
(BUGS.md item 14) and the scheme-rows -> --classifications string translation.

Deliberately does not touch any widget -- LobbyWindow needs a QApplication,
and this suite has to run without a display. Written as plain pytest
functions, but also runnable directly (`python3 tests/test_lobby.py`).
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Same reasoning as test_state.py: pin the per-user config dir somewhere that
# cannot exist and make sure no state-dir env override is inherited, so a
# developer's own config_lobby.json/sessions.json can never leak into these
# tests through the default search path.
os.environ['QTSTAMP_CONFIG_DIR'] = os.path.join(
    tempfile.gettempdir(), 'qtstamp-test-no-such-user-dir')
os.environ.pop('QTSTAMP_STATE_DIR', None)

from qtstamp import lobby
from qtstamp import state


def _parse(argv):
    return lobby._build_arg_parser().parse_args(argv)


def _write_config(path, **fields):
    with open(path, 'w') as f:
        json.dump(fields, f)


FILE_SCHEME = [{'type': 'major', 'major': 'FROM_FILE', 'sub': '', 'key': '1', 'positive': False}]
RECORD_SCHEME = [{'type': 'major', 'major': 'FROM_RECORD', 'sub': '', 'key': '1', 'positive': False}]


def _save_record(data_path, name, seed, classifications_dir, **fields):
    session_id = state.SessionId(lobby.SESSION_TOOL, os.path.abspath(data_path), name, seed)
    base = {
        'scheme_rows': RECORD_SCHEME,
        'main_band': 'VIS',
        'color_bands': [],
        'rgb_composites': [],
        'mosaic_ncols': 5,
        'mosaic_nrows': 8,
    }
    base.update(fields)
    return state.save_session_config(session_id, classifications_dir, base)


# --- config_from_cli precedence -------------------------------------------

def test_session_record_beats_config_file_scheme_rows(tmpdir):
    config_path = os.path.join(tmpdir, 'config_lobby.json')
    _write_config(config_path, scheme_rows=FILE_SCHEME)
    data_path = os.path.join(tmpdir, 'data')
    os.makedirs(data_path)
    classifications_dir = os.path.join(tmpdir, 'Classifications')

    _save_record(data_path, '', None, classifications_dir)

    args = _parse(['--config', config_path, '--path', data_path,
                   '--classifications-dir', classifications_dir])
    c = lobby.config_from_cli(args)
    assert c['scheme_rows'] == RECORD_SCHEME


def test_explicit_main_band_beats_session_record(tmpdir):
    config_path = os.path.join(tmpdir, 'config_lobby.json')
    _write_config(config_path, main_band='VIS')
    data_path = os.path.join(tmpdir, 'data')
    os.makedirs(data_path)
    classifications_dir = os.path.join(tmpdir, 'Classifications')

    _save_record(data_path, '', None, classifications_dir, main_band='VIS')

    args = _parse(['--config', config_path, '--path', data_path,
                   '--classifications-dir', classifications_dir, '--main-band', 'H'])
    c = lobby.config_from_cli(args)
    assert c['main_band'] == 'H'


def test_empty_main_band_on_cli_means_no_main_band(tmpdir):
    config_path = os.path.join(tmpdir, 'config_lobby.json')
    _write_config(config_path, main_band='VIS')
    args = _parse(['--config', config_path, '--main-band', ''])
    c = lobby.config_from_cli(args)
    assert c['main_band'] == lobby.NO_MAIN_BAND


# --- build_band_argv --------------------------------------------------------

def test_build_band_argv_no_main_band_passes_empty_b():
    argv = lobby.build_band_argv(lobby.NO_MAIN_BAND, ['I', 'J'], [])
    assert argv == ['-b', '', '-B', 'I,J', '--rgb-composites', '']


def test_build_band_argv_unset_main_band_is_omitted():
    argv = lobby.build_band_argv('', ['I'], [])
    assert '-b' not in argv


def test_different_name_does_not_pick_up_other_sessions_record(tmpdir):
    config_path = os.path.join(tmpdir, 'config_lobby.json')
    _write_config(config_path, scheme_rows=FILE_SCHEME)
    data_path = os.path.join(tmpdir, 'data')
    os.makedirs(data_path)
    classifications_dir = os.path.join(tmpdir, 'Classifications')

    _save_record(data_path, 'alice', None, classifications_dir)

    args = _parse(['--config', config_path, '--path', data_path,
                   '--classifications-dir', classifications_dir, '--name', 'bob'])
    c = lobby.config_from_cli(args)
    # No record for ('lobby', data_path, 'bob', None) -- falls back to the
    # config file's own copy of scheme_rows, not alice's session record.
    assert c['scheme_rows'] == FILE_SCHEME


def test_different_seed_does_not_pick_up_other_sessions_record(tmpdir):
    data_path = os.path.join(tmpdir, 'data')
    os.makedirs(data_path)
    classifications_dir = os.path.join(tmpdir, 'Classifications')

    _save_record(data_path, '', 1, classifications_dir)

    args = _parse(['--path', data_path, '--classifications-dir', classifications_dir,
                   '--seed', '2'])
    c = lobby.config_from_cli(args)
    assert c['scheme_rows'] != RECORD_SCHEME


def test_no_data_path_skips_record_lookup_entirely(tmpdir):
    classifications_dir = os.path.join(tmpdir, 'Classifications')
    args = _parse(['--classifications-dir', classifications_dir])
    # Must not raise even though no session identity can be formed.
    c = lobby.config_from_cli(args)
    assert c['data_path'] == ''


def test_record_is_applied_when_no_explicit_overrides_given(tmpdir):
    "A bare launch against a previously-run identity picks the record back up."
    config_path = os.path.join(tmpdir, 'config_lobby.json')
    _write_config(config_path, scheme_rows=FILE_SCHEME)
    data_path = os.path.join(tmpdir, 'data')
    os.makedirs(data_path)
    classifications_dir = os.path.join(tmpdir, 'Classifications')

    _save_record(data_path, 'carol', 7, classifications_dir)

    args = _parse(['--config', config_path, '--path', data_path,
                   '--classifications-dir', classifications_dir,
                   '--name', 'carol', '--seed', '7'])
    c = lobby.config_from_cli(args)
    assert c['scheme_rows'] == RECORD_SCHEME
    assert c['mosaic_ncols'] == 5 and c['mosaic_nrows'] == 8


# --- classifications_string_from_rows --------------------------------------

def test_classifications_string_from_rows_basic():
    rows = [
        {'type': 'major', 'major': 'A', 'sub': '', 'key': '1', 'positive': True},
        {'type': 'major', 'major': 'B', 'sub': '', 'key': '2', 'positive': False},
        {'type': 'subclass', 'major': 'A', 'sub': 'x', 'key': '3', 'positive': False},
    ]
    classifications_string, positive_majors = lobby.classifications_string_from_rows(rows)
    assert classifications_string == 'A=1;B=2;A:x=3'
    assert positive_majors == {'A'}


def test_classifications_string_from_rows_warns_on_unknown_major_and_duplicate_key():
    rows = [
        {'type': 'major', 'major': 'A', 'sub': '', 'key': '1', 'positive': False},
        {'type': 'subclass', 'major': 'Z', 'sub': 'x', 'key': '1', 'positive': False},
    ]
    warnings = []
    lobby.classifications_string_from_rows(rows, log=warnings.append)
    joined = ' '.join(warnings)
    assert 'unknown major' in joined
    assert 'keyboard shortcut' in joined


def test_classifications_string_from_rows_skips_rows_missing_major_or_key():
    rows = [
        {'type': 'major', 'major': '', 'sub': '', 'key': '1', 'positive': False},
        {'type': 'major', 'major': 'A', 'sub': '', 'key': '', 'positive': False},
        {'type': 'major', 'major': 'B', 'sub': '', 'key': '2', 'positive': False},
    ]
    classifications_string, _ = lobby.classifications_string_from_rows(rows)
    assert classifications_string == 'B=2'


def test_classifications_string_from_rows_shared_subclass():
    rows = [
        {'type': 'major', 'major': 'A', 'sub': '', 'key': '1', 'positive': False},
        {'type': 'major', 'major': 'B', 'sub': '', 'key': '2', 'positive': False},
        {'type': 'subclass', 'major': ' A , B ,', 'sub': 'Merger', 'key': 'm', 'positive': False},
    ]
    warnings = []
    classifications_string, _ = lobby.classifications_string_from_rows(rows, log=warnings.append)
    assert classifications_string == 'A=1;B=2;A,B:Merger=m'
    assert warnings == []


def test_classifications_string_from_rows_shared_subclass_keeps_order_drops_repeats():
    rows = [
        {'type': 'major', 'major': 'A', 'sub': '', 'key': '1', 'positive': False},
        {'type': 'major', 'major': 'B', 'sub': '', 'key': '2', 'positive': False},
        {'type': 'subclass', 'major': 'B,A,B', 'sub': 'Merger', 'key': 'm', 'positive': False},
    ]
    classifications_string, _ = lobby.classifications_string_from_rows(rows)
    assert classifications_string == 'A=1;B=2;B,A:Merger=m'


def test_classifications_string_from_rows_shared_subclass_warnings():
    rows = [
        {'type': 'major', 'major': 'A', 'sub': '', 'key': '1', 'positive': False},
        {'type': 'subclass', 'major': 'A,Z', 'sub': 'Merger', 'key': 'm', 'positive': False},
        {'type': 'subclass', 'major': 'A', 'sub': 'Merger', 'key': 'n', 'positive': False},
    ]
    warnings = []
    lobby.classifications_string_from_rows(rows, log=warnings.append)
    joined = ' '.join(warnings)
    assert "unknown major 'Z'" in joined
    assert "unknown major 'A'" not in joined
    assert "'Merger' is in 2 rows" in joined


# --- band_setup_mismatch (BUGS.md item 16) ----------------------------------

def test_band_setup_mismatch_counts_main_colour_and_composite_bands():
    config = {'main_band': 'VIS', 'color_bands': ['Y', ' J '],
              'rgb_composites': [['H', 'Y', '']]}
    assert lobby.band_setup_mismatch(config, ['I', 'J', 'Y']) == (['H', 'VIS'], ['I'])


def test_band_setup_mismatch_no_main_band_is_not_a_band():
    config = {'main_band': lobby.NO_MAIN_BAND, 'color_bands': ['J'], 'rgb_composites': []}
    assert lobby.band_setup_mismatch(config, ['J']) == ([], [])


# --- how the lobby starts a viewer (the qtstamp/ package move) ---------------

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_tool_argv_in_a_checkout_is_the_launcher_script():
    for tool in ('mosaic', 'single_viewer'):
        assert lobby.tool_argv(tool) == [os.path.join(REPO, f'{tool}.py')]
        assert os.path.isfile(lobby.tool_argv(tool)[0])


def test_tool_argv_installed_is_the_package_module(tmpdir):
    "site-packages has no pyproject.toml, and may hold someone else's mosaic.py."
    with open(os.path.join(tmpdir, 'mosaic.py'), 'w') as f:
        f.write('raise SystemExit("not ours")\n')
    saved, lobby.REPO_ROOT = lobby.REPO_ROOT, str(tmpdir)
    try:
        assert lobby.tool_argv('mosaic') == ['-m', 'qtstamp.mosaic']
        assert lobby.tool_argv('single_viewer') == ['-m', 'qtstamp.single_viewer']
    finally:
        lobby.REPO_ROOT = saved


def test_printed_command_runs_from_another_directory(tmpdir):
    """The launcher at the top of the checkout, from a CWD that is not the repo:
    --print-command, then the printed command itself (with --help, so no window)."""
    import shlex
    import subprocess
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen', MPLBACKEND='Agg')
    env.pop('PYTHONPATH', None)
    printed = subprocess.run([sys.executable, os.path.join(REPO, 'lobby.py'), '--print-command',
                              '-m', 'chained', '-p', str(tmpdir), '-N', 'x'],
                             cwd=tmpdir, env=env, capture_output=True, text=True, check=True).stdout
    commands = [shlex.split(line) for line in printed.splitlines() if line.startswith(sys.executable)]
    assert [c[1] for c in commands] == [os.path.join(REPO, 'mosaic.py'),
                                        os.path.join(REPO, 'single_viewer.py')]
    for command in commands:
        done = subprocess.run(command[:2] + ['--help'], cwd=tmpdir, env=env,
                              capture_output=True, text=True)
        assert done.returncode == 0 and '--path' in done.stdout, done.stderr


# --- --temp-output -----------------------------------------------------------

def _with_temp_root(tmpdir, body):
    "Run `body()` with the system temp dir pointed at `tmpdir`."
    saved = tempfile.tempdir
    tempfile.tempdir = str(tmpdir)
    try:
        return body()
    finally:
        tempfile.tempdir = saved


def test_temp_output_flag_and_output_flag(tmpdir):
    config_path = os.path.join(tmpdir, 'config_lobby.json')
    _write_config(config_path, output_path='/kept', output_temp=True)
    c = lobby.config_from_cli(_parse(['--config', config_path, '--no-gui']))
    assert c['output_temp'] is True
    # An explicit path wins over a saved "temporary".
    c = lobby.config_from_cli(_parse(['--config', config_path, '--no-gui', '-o', '/out']))
    assert (c['output_path'], c['output_temp']) == ('/out', False)
    _write_config(config_path, output_path='/kept')
    c = lobby.config_from_cli(_parse(['--config', config_path, '--no-gui', '--temp-output']))
    assert c['output_temp'] is True
    try:
        _parse(['--no-gui', '-o', '/out', '--temp-output'])
    except SystemExit:
        pass
    else:
        raise AssertionError('-o and --temp-output were both accepted')


def test_print_command_shows_the_sessions_temp_folder(tmpdir):
    from qtstamp import paths
    data = os.path.join(tmpdir, 'data')
    config = dict(lobby.DEFAULT_CONFIG, data_path=data, session_name='run',
                  run_mode_index=lobby.MODE_CHAINED, output_temp=True)
    lines = []
    assert lobby.run_headless(config, print_command_only=True, log=lines.append) == 0
    assert paths.temp_output_dir(data, 'run', None) in lines[-1]
    assert not os.path.exists(paths.temp_output_dir(data, 'run', None))


def test_headless_chained_run_extracts_into_the_temp_folder_then_removes_it(tmpdir):
    import types
    from qtstamp import paths
    from qtstamp.imaging import MOSAIC_CSV_PREFIX, classification_csv_base
    data = os.path.join(tmpdir, 'data')
    os.makedirs(os.path.join(data, 'I'))
    for stem in ('lens', 'dud'):
        open(os.path.join(data, 'I', stem + '.png'), 'wb').close()
    cdir = os.path.join(tmpdir, 'Classifications')
    os.makedirs(cdir)
    config = dict(lobby.DEFAULT_CONFIG, data_path=data, session_name='run',
                  classifications_path=cdir, run_mode_index=lobby.MODE_CHAINED,
                  output_temp=True, main_band='I', color_bands=[], rgb_composites=[])
    seen = []

    def body():
        out = paths.temp_output_dir(data, 'run', None)

        def fake_run(cmd):
            if 'mosaic' in cmd[1]:
                csv = os.path.join(cdir, classification_csv_base(MOSAIC_CSV_PREFIX, 'run', 2) + '.csv')
                with open(csv, 'w') as f:
                    f.write('file_name,classification\nlens.png,1\ndud.png,0\n')
            else:
                assert out in cmd
                seen.extend(sorted(os.listdir(os.path.join(out, 'I'))))
            return types.SimpleNamespace(returncode=0)

        saved = lobby.subprocess.run
        lobby.subprocess.run = fake_run
        try:
            assert lobby.run_headless(config, log=lambda *_: None) == 0
        finally:
            lobby.subprocess.run = saved
        assert seen == ['lens.png']
        assert not os.path.exists(out)
        assert sorted(os.listdir(os.path.join(data, 'I'))) == ['dud.png', 'lens.png']
    _with_temp_root(tmpdir, body)


if __name__ == '__main__':
    import inspect
    import tempfile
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


def test_fresh_workspace_takes_nothing_from_the_user_dir(tmpdir):
    """A clone opened in a new directory remembers no other session: the per-user
    dir's lobby config and presets are invisible without --global, and nothing
    is moved into it from the checkout."""
    from qtstamp import paths
    user = os.path.join(tmpdir, 'user')
    os.makedirs(os.path.join(user, '.predefined_configs'))
    with open(os.path.join(user, lobby.LEGACY_LOBBY_CONFIG_NAME), 'w') as f:
        json.dump({'data_path': '/somewhere/else', 'session_name': 'other'}, f)
    with open(os.path.join(user, '.predefined_configs', 'theirs.json'), 'w') as f:
        json.dump({'main_band': 'Y'}, f)
    repo = os.path.join(tmpdir, 'repo')
    os.makedirs(repo)
    with open(os.path.join(repo, lobby.LEGACY_LOBBY_CONFIG_NAME), 'w') as f:
        json.dump({'session_name': 'checkout'}, f)
    workspace = os.path.join(tmpdir, 'workspace')
    os.makedirs(workspace)
    saved = os.getcwd(), os.environ.get('QTSTAMP_CONFIG_DIR'), lobby.REPO_ROOT
    os.chdir(workspace)
    os.environ['QTSTAMP_CONFIG_DIR'] = user
    lobby.REPO_ROOT = repo
    try:
        before = sorted(os.listdir(user))
        config_path, preset_dirs, _ = lobby.lobby_state()
        assert lobby.load_config_dict() == lobby.DEFAULT_CONFIG
        assert not any(paths.absolute(d).startswith(paths.absolute(user))
                       for d in preset_dirs)
        assert config_path.startswith(paths.absolute(workspace))
        assert sorted(os.listdir(user)) == before
        assert os.path.exists(os.path.join(repo, lobby.LEGACY_LOBBY_CONFIG_NAME))

        # --global is the opt-in: then the per-user dir is the state dir.
        assert lobby.load_config_dict(
            state_dir_override=paths.user_config_dir())['session_name'] == 'other'
    finally:
        os.chdir(saved[0])
        os.environ['QTSTAMP_CONFIG_DIR'] = saved[1]
        lobby.REPO_ROOT = saved[2]
