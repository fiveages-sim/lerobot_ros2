"""Exercise SDG environment setup in a temporary tree, with uv/python stubbed."""
import os
from pathlib import Path
import subprocess
import tempfile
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

    def test_non_uv_backend_is_rejected_without_installing(self):
        for name in ['setup_train_env', 'setup_infer_env']:
            result = self.run_function(name, 'conda')
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn('UV <', result.stdout)


if __name__ == '__main__':
    unittest.main()
