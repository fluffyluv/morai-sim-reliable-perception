import json
from pathlib import Path
from morai_reliable.cli import main


def test_offline_doctor_has_no_ros_dependency(tmp_path, capsys):
    config=tmp_path/'mrp.json'; config.write_text('{"profile":"MRP"}')
    assert main(['doctor','--config',str(config)]) == 0
    report=json.loads(capsys.readouterr().out)
    assert report['config_valid'] and 'live' not in report


def test_live_requires_explicit_motion_and_simulator_config(tmp_path,capsys):
    assert main(['validate','--config','none.json','--output',str(tmp_path/'out'),'--live']) == 2
    assert not (tmp_path/'out').exists()
    assert '--allow-motion' in capsys.readouterr().err
