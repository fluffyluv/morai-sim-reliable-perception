"""Reference-only metadata adapter; retained upstream/plugin sources stay intact."""
from mmdet3d.registry import DATASETS

from perception.detection3d.bevfusion.plugin.morai_base5_dataset import MoraiBase5PedestrianDataset


@DATASETS.register_module()
class MoraiReferenceDataset(MoraiBase5PedestrianDataset):
    """Keep source identity separately from MMEngine's numeric sample index.

    BaseDataset.get_data_info replaces ``sample_idx`` with its dataset position.
    Retain that engine behavior for evaluation, but preserve the annotation ID
    before it happens so JSON output can be joined to string/nonsequential IDs.
    """

    def parse_data_info(self, info):
        source_id=info['sample_idx']
        if type(source_id) not in (str,int) or (isinstance(source_id,str) and not source_id):
            raise ValueError('Reference data requires a nonempty string or integer sample_idx')
        parsed=super().parse_data_info(info)
        parsed['source_sample_idx']=source_id
        return parsed
