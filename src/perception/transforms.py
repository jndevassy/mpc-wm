"""Preprocessing transforms for V-JEPA2 encoder."""

import sys
from pathlib import Path

# Add vjepa2 to path for imports
vjepa2_path = Path(__file__).parent.parent.parent / "vjepa2"
sys.path.insert(0, str(vjepa2_path))

import src.datasets.utils.video.transforms as video_transforms
import src.datasets.utils.video.volume_transforms as volume_transforms

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


def build_vjepa2_transform(img_size=256):
    """
    Build preprocessing transform for V-JEPA2 encoder.
    
    Args:
        img_size: Target image size (default 256 for most V-JEPA2 models)
    
    Returns:
        Transform pipeline compatible with V-JEPA2
    """
    short_side_size = int(256.0 / 224 * img_size)
    # Eval transform has no random cropping nor flip
    eval_transform = video_transforms.Compose(
        [
            video_transforms.Resize(short_side_size, interpolation="bilinear"),
            video_transforms.CenterCrop(size=(img_size, img_size)),
            volume_transforms.ClipToTensor(),
            video_transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
        ]
    )
    return eval_transform

