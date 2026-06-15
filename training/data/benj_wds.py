from training.constants import BENJ_DATASET
from training.data.hf_wds import HuggingFaceImageDatasetBuilder
from training.data.registry import register_dataset


@register_dataset(BENJ_DATASET)
class BenjWdsDatasetBuilder(HuggingFaceImageDatasetBuilder):
    """Small streaming ImageNet subset for quick experiments."""

    image_field = "image"
    streaming = True
    max_samples = 10
