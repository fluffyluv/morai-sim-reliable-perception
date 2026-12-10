"""No ROS dependency: the transport fix is exact, idempotent and fail-closed."""
import importlib.util
import os
from pathlib import Path
import subprocess

import pytest

path = Path(__file__).resolve().parents[1] / 'docker/rosbridge/bind_interface.py'
spec = importlib.util.spec_from_file_location('rp_bind_interface', path)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def test_configured_address_reaches_actual_listener():
    before = '# Original license stays here\nlistenWS(factory, context_factory)\n'
    after = helper.patch_text(before)
    assert after == '# Original license stays here\nlistenWS(factory, context_factory, interface=address)\n'
    assert helper.patch_text(after) == after


@pytest.mark.parametrize('source', ['', 'listenWS(other_factory)',
    'listenWS(factory, context_factory)\nlistenWS(factory, context_factory)'])
def test_unknown_layout_requires_review(source):
    with pytest.raises(ValueError):
        helper.patch_text(source)


def test_entrypoint_sources_ros_before_enabling_nounset(tmp_path):
    root = path.parents[2]
    entry = (root / 'docker/rosbridge/entrypoint.sh').read_text()
    ros = tmp_path / 'ros.sh'
    workspace = tmp_path / 'workspace.sh'
    ros.write_text('if [ -z "$ROS_MASTER_URI" ]; then export ROS_MASTER_URI=http://localhost:11311; fi\n')
    workspace.write_text('if [ -z "$ROS_PACKAGE_PATH" ]; then export ROS_PACKAGE_PATH=/ws/src; fi\n')
    entry = entry.replace('/opt/ros/noetic/setup.bash', str(ros)).replace('/ws/devel/setup.bash', str(workspace))
    candidate = tmp_path / 'entry.sh'
    candidate.write_text(entry)
    env = dict(os.environ)
    env.pop('ROS_MASTER_URI', None)
    env.pop('ROS_PACKAGE_PATH', None)
    result = subprocess.run(['bash', str(candidate), 'bash', '-c', 'printf "%s" "$ROS_MASTER_URI"'],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == 'http://localhost:11311'
