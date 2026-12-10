import importlib.util
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).parents[1]/'integrations/bevfusion'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('identity',['cohort__scene_017',93,0])
def test_source_id_survives_engine_position_replacement(monkeypatch,identity):
    class Registry:
        def register_module(self):
            return lambda cls:cls
    class Parent:
        def parse_data_info(self,info):
            return dict(info,parsed=True)
    monkeypatch.setitem(sys.modules,'mmdet3d.registry',SimpleNamespace(DATASETS=Registry()))
    monkeypatch.setitem(sys.modules,
        'perception.detection3d.bevfusion.plugin.morai_base5_dataset',
        SimpleNamespace(MoraiBase5PedestrianDataset=Parent))
    adapter=load('reference_id_test',ROOT/'reference_dataset.py').MoraiReferenceDataset()
    parsed=adapter.parse_data_info(dict(sample_idx=identity))
    parsed['sample_idx']=7  # The actual BaseDataset.get_data_info behavior.
    output=load('reference_output_id_test',ROOT/'run.py')
    assert output.source_sample_id(parsed)==str(identity)
    assert parsed['sample_idx']==7 and parsed['parsed'] is True


def test_direct_worker_id_fallback_and_pack_config():
    output=load('reference_output_id_direct',ROOT/'run.py')
    assert output.source_sample_id(dict(sample_idx='request_123'))=='request_123'
    config=runpy.run_path(str(ROOT/'configs/morai_reference.py'))
    assert 'source_sample_idx' in config['pack_meta']
    assert config['test_dataloader']['dataset']['type']=='MoraiReferenceDataset'


@pytest.mark.parametrize('identity',[None,True,''])
def test_invalid_source_id_is_not_replaced_with_a_plausible_index(monkeypatch,identity):
    class Registry:
        def register_module(self):
            return lambda cls:cls
    monkeypatch.setitem(sys.modules,'mmdet3d.registry',SimpleNamespace(DATASETS=Registry()))
    monkeypatch.setitem(sys.modules,
        'perception.detection3d.bevfusion.plugin.morai_base5_dataset',
        SimpleNamespace(MoraiBase5PedestrianDataset=object))
    adapter=load('reference_id_invalid_test',ROOT/'reference_dataset.py').MoraiReferenceDataset()
    with pytest.raises(ValueError,match='sample_idx'):
        adapter.parse_data_info(dict(sample_idx=identity))
