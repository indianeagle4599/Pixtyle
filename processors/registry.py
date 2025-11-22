from typing import Dict, Type

from transforms import (
    BlurTransform,
    ClipTransform,
    ColorPopTransform,
    CombinedCartoonTransform,
    EdgePopTransform,
    EnhancedClusterTransform,
    FourierAnimateTransform,
    InvertTransform,
    KMeansClusteringTransform,
    SharpenTransform,
    TransformBase,
)

REGISTRY: Dict[str, Type[TransformBase]] = {
    "fourier_animate": FourierAnimateTransform,
    "color_pop": ColorPopTransform,
    "invert": InvertTransform,
    "blur": BlurTransform,
    "sharpen": SharpenTransform,
    "clip": ClipTransform,
    "kmeans_cluster": KMeansClusteringTransform,
    "edge_pop": EdgePopTransform,
    "cartoon_combo": CombinedCartoonTransform,
    "enhanced_cluster": EnhancedClusterTransform,
}


def get_transform(name: str, **params) -> TransformBase:
    if name not in REGISTRY:
        available = ", ".join(REGISTRY.keys())
        raise KeyError(f"Unknown transform: '{name}'. Available: {available}")
    transform_cls = REGISTRY[name]
    return transform_cls(**params)


def list_transforms():
    return list(REGISTRY.keys())
