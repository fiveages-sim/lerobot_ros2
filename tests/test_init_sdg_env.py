"""Exercise SDG environment setup in a temporary tree, with uv/python stubbed."""
import os
from pathlib import Path
import subprocess
import tempfile
import tomllib
import unittest

INIT = (Path(__file__).resolve().parents[1] / 'init.sh').read_text()
FUNCTIONS = INIT[INIT.index('setup_train_env() {'):INIT.index('install_lerobot_stack() {')]


class EnvSetupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='sdg env ')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.py = self.root / 'train env/bin/python'
        self.py.parent.mkdir(parents=True)
        self.py.write_text('#!/bin/sh\ncat >/dev/null\n')
        self.py.chmod(0o755)
        for name in ['submodules/ros2_robot_interface', 'submodules/robot_action_composer',
                     'lerobot_robot_ros2', 'lerobot_camera_ros2']:
            p = self.root / name / 'pyproject.toml'
            p.parent.mkdir(parents=True)
            p.write_text('[project]\n')

    def run_function(self, name, backend='uv'):
        # No real installation, ROS sourcing or writes outside TemporaryDirectory.
        prelude = '''set -euo pipefail
ROOT_DIR="$TEST_ROOT"
lr_env_load_config() { LR_ENV_BACKEND="$TEST_BACKEND"; LR_ENV_LEROBOT_VERSION=0.5.1; }
lr_env_uv_train_venv_path() { printf '%s/train env' "$ROOT_DIR"; }
lr_env_uv_venv_path() { printf '%s/motion env' "$ROOT_DIR"; }
lr_env_expand_path() { printf '%s' "$1"; }
uv() { printf 'UV'; printf ' <%s>' "$@"; printf '\\n'; }
'''
        return subprocess.run(['bash', '-c', prelude + FUNCTIONS + '\n' + name],
                              env=dict(os.environ, TEST_ROOT=str(self.root), TEST_BACKEND=backend),
                              text=True, capture_output=True)

    def test_training_reuses_existing_venv_and_pins_stack(self):
        result = self.run_function('setup_train_env')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('UV <venv>', result.stdout)
        self.assertIn('<torch==2.7.1>', result.stdout)
        self.assertIn('<lerobot==0.5.1>', result.stdout)
        self.assertIn(f'<{self.py}>', result.stdout)

    def test_inference_installs_local_packages_without_ros_dependency_resolution(self):
        result = self.run_function('setup_infer_env')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('<--no-deps>', result.stdout)
        self.assertEqual(result.stdout.count('<-e>'), 4)
        self.assertNotIn('motion env/bin/python', result.stdout)

    def test_missing_training_env_does_not_install(self):
        self.py.unlink()
        result = self.run_function('setup_infer_env')
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('UV <', result.stdout)

    def test_missing_project_does_not_partially_install(self):
        (self.root / 'lerobot_camera_ros2/pyproject.toml').unlink()
        result = self.run_function('setup_infer_env')
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('UV <', result.stdout)

    def test_symlinked_motion_env_cannot_be_used_for_training_or_inference(self):
        (self.root / 'motion env').symlink_to(self.py.parents[1], target_is_directory=True)
        for name in ['setup_train_env', 'setup_infer_env']:
            result = self.run_function(name)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn('UV <', result.stdout)

    def test_training_import_failure_is_not_reported_as_success(self):
        self.py.write_text('#!/bin/sh\nexit 1\n')
        result = self.run_function('setup_train_env')
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('>>> 完成', result.stdout)

    def test_fresh_env_defaults_to_uv_without_invoking_conda(self):
        repo = Path(__file__).resolve().parents[1]
        (self.root / 'scripts').mkdir()
        for name in ['init.sh', 'scripts/lr-env.sh', '.fa-env.toml.example']:
            (self.root / name).write_bytes((repo / name).read_bytes())
        for command in ['uv', 'conda']:
            stub = self.root / command
            stub.write_text(f'#!/bin/sh\necho "$@" >> "{command}.calls"\n')
            stub.chmod(0o755)
        result = subprocess.run(
            ['bash', 'init.sh', 'env', '3.12'], cwd=self.root,
            env={'HOME': str(self.root), 'PATH': f'{self.root}:/usr/bin:/bin'},
            capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.root / 'conda.calls').exists())
        self.assertIn('venv --python', (self.root / 'uv.calls').read_text())
        self.assertEqual(tomllib.loads((self.root / '.fa-env.toml').read_text())['backend'], 'uv')

    def test_cli_updates_effective_layer_and_correct_toml_section(self):
        shared = self.root / '.fa-env.toml'
        overlay = self.root / '.fa-env.local.toml'
        shared.write_text('backend = "conda"\n[lerobot]\nversion = "0.5.1"\n')
        original = shared.read_bytes()
        overlay.write_text('[ros2]\n# workspace omitted\n[uv]\nvenv = "local"\n')
        helper = Path(__file__).resolve().parents[1] / 'scripts/lr-env.sh'
        result = subprocess.run(['bash', '-euc', """
source "$1"
LR_ENV_ROOT_DIR="$2"
lr_env_set_backend uv
lr_env_set_ros2_workspace "/tmp/test ws"
lr_env_set_fasim_isaac_root "/tmp/fasim isaac"
lr_env_load_config "$2"
echo "$LR_ENV_BACKEND|$LR_ENV_ROS2_WORKSPACE|$LR_ENV_FASIM_ISAAC_ROOT|$LR_ENV_LEROBOT_VERSION"
""", '_', str(helper), str(self.root)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('uv|/tmp/test ws|/tmp/fasim isaac|0.5.1', result.stdout)
        self.assertEqual(shared.read_bytes(), original)
        self.assertEqual(tomllib.loads(overlay.read_text()),
                         {'backend': 'uv', 'ros2': {'workspace': '/tmp/test ws'},
                          'fasim': {'isaac_root': '/tmp/fasim isaac'},
                          'uv': {'venv': 'local'}})

    def test_existing_motion_env_refreshes_workspace_hook(self):
        helper = Path(__file__).resolve().parents[1] / 'scripts/lr-env.sh'
        activate = self.root / 'motion env/bin/activate'
        activate.parent.mkdir(parents=True)
        activate.write_text('export VIRTUAL_ENV="$ROOT_DIR/motion env"\n')
        for name in ('first', 'second'):
            ws = self.root / name / 'install'
            ws.mkdir(parents=True)
            (ws / 'setup.bash').write_text(f'export LOADED={name}\n')
            isaac = self.root / f'fasim {name}'
            (self.root / '.fa-env.toml').write_text(
                f'backend = "uv"\n[uv]\nvenv = "motion env"\n[ros2]\nworkspace = "{name}"\n'
                f'[fasim]\nisaac_root = "{isaac}"\n')
            result = subprocess.run(['bash', '-euc', """
ROOT_DIR="$2"
source "$1"
resolve_python_version() { echo 3.12; }
uv() { exit 99; }
""" + INIT[INIT.index('create_uv_env() {'):INIT.index('create_env_for_configured_backend() {')] +
                """
create_uv_env
source "$ROOT_DIR/motion env/bin/activate"
echo "loaded=$LOADED"
echo "isaac=$FASIM_ISAAC_ROOT"
echo "motrix=$MOTRIX_ROS2_SETUP"
""", '_', str(helper), str(self.root)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f'loaded={name}', result.stdout)
            self.assertIn(f'isaac={isaac}', result.stdout)
            self.assertIn(f'motrix={self.root / name / "install" / "setup.bash"}', result.stdout)
            self.assertEqual(activate.read_text().count('# >>> lerobot_ros2 ros2 >>>'), 1)

    def test_doctor_ros_imports_use_activation_in_a_subshell(self):
        hook = self.root / 'bin/activate'
        hook.parent.mkdir()
        hook.write_text('export MOCK_ROS_ACTIVE=yes\n')
        helper = INIT[INIT.index('doctor_ros_python() ('):INIT.index('doctor_modules() {')]
        result = subprocess.run(['bash', '-euc', helper + """
LR_ENV_BACKEND=uv
lr_env_uv_venv_path() { pwd; }
unset MOCK_ROS_ACTIVE
doctor_ros_python bash -c 'test "$MOCK_ROS_ACTIVE" = yes'
test -z "${MOCK_ROS_ACTIVE:-}"
"""], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_non_uv_backend_is_rejected_without_installing(self):
        for name in ['setup_train_env', 'setup_infer_env']:
            result = self.run_function(name, 'conda')
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn('UV <', result.stdout)


if __name__ == '__main__':
    unittest.main()
