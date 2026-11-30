"""annoconv: convert object-detection labels between YOLO, COCO and Pascal VOC."""

from annoconv.model import Box, Dataset, FormatError, ImageAnnotation

__all__ = ["Box", "Dataset", "FormatError", "ImageAnnotation", "__version__"]
__version__ = "0.1.0"
