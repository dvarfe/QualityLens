from training.constants import TIMM_DATASET
from training.data.hf_wds import HuggingFaceImageDatasetBuilder
from training.data.registry import register_dataset


@register_dataset(TIMM_DATASET)
class TimmWdsDatasetBuilder(HuggingFaceImageDatasetBuilder):
    """ImageNet-1k WebDataset from timm."""
