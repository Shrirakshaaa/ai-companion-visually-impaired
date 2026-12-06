"""Computer vision modules: camera capture, preprocessing, OCR, object detection, and face recognition."""

from ai_companion.vision.camera import (
    CameraSource,
    FramePacket,
    ImageFileCamera,
    OpenCVCamera,
    SimulatedCamera,
    create_camera,
)
from ai_companion.vision.face_recognizer import (
    FaceMatch,
    FaceRecognizer,
    format_face_matches_for_speech,
)
from ai_companion.vision.object_detector import (
    Detection,
    ObjectDetector,
    compute_spatial_hint,
    format_detections_for_speech,
)
from ai_companion.vision.ocr_engine import (
    OCREngine,
    OCRResult,
    clean_ocr_text,
    extract_bus_and_transit_info,
)
from ai_companion.vision.preprocessing import (
    ImagePreprocessor,
    PreprocessingResult,
    compute_resize_dimensions,
    estimate_lighting_condition,
)

__all__ = [
    "CameraSource",
    "Detection",
    "FaceMatch",
    "FaceRecognizer",
    "FramePacket",
    "ImageFileCamera",
    "ImagePreprocessor",
    "OCREngine",
    "OCRResult",
    "ObjectDetector",
    "OpenCVCamera",
    "PreprocessingResult",
    "SimulatedCamera",
    "clean_ocr_text",
    "compute_resize_dimensions",
    "compute_spatial_hint",
    "create_camera",
    "estimate_lighting_condition",
    "extract_bus_and_transit_info",
    "format_detections_for_speech",
    "format_face_matches_for_speech",
]
