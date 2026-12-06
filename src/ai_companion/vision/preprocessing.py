"""Image preprocessing pipeline for OCR clarity and low-light robustness."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class PreprocessingResult:
    """Output of the image preprocessing stage."""

    image: Any
    steps_applied: list[str] = field(default_factory=list)
    original_shape: tuple[int, ...] | None = None
    processed_shape: tuple[int, ...] | None = None
    brightness_score: float | None = None
    lighting_condition: str = "normal"


def estimate_lighting_condition(mean_brightness: float) -> str:
    """Classify mean grayscale intensity (0-255) into lighting regimes."""
    if mean_brightness < 65.0:
        return "low_light"
    if mean_brightness > 220.0:
        return "overexposed"
    return "normal"


def compute_resize_dimensions(
    width: int,
    height: int,
    target_width: int = 1024,
) -> tuple[int, int]:
    """Compute aspect-ratio-preserving target dimensions for OCR upscaling/downscaling."""
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive integers.")
    if width == target_width:
        return width, height
    scale = target_width / float(width)
    return target_width, max(1, int(round(height * scale)))


class ImagePreprocessor:
    """Applies grayscale conversion, denoising, CLAHE contrast enhancement, and thresholding."""

    def __init__(
        self,
        target_width: int = 1024,
        apply_clahe: bool = True,
        apply_threshold: bool = True,
    ) -> None:
        self.target_width = target_width
        self.apply_clahe = apply_clahe
        self.apply_threshold = apply_threshold

    def process(self, image: Any, simulated_brightness: float | None = None) -> PreprocessingResult:
        """Preprocess an image array if OpenCV/NumPy are available, or pass through metadata."""
        if image is None:
            brightness = simulated_brightness if simulated_brightness is not None else 128.0
            return PreprocessingResult(
                image=None,
                steps_applied=["simulated_passthrough"],
                brightness_score=brightness,
                lighting_condition=estimate_lighting_condition(brightness),
            )

        try:
            import cv2  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            brightness = simulated_brightness if simulated_brightness is not None else 128.0
            return PreprocessingResult(
                image=image,
                steps_applied=["raw_passthrough"],
                brightness_score=brightness,
                lighting_condition=estimate_lighting_condition(brightness),
            )

        if not isinstance(image, np.ndarray):
            image = np.array(image)

        steps: list[str] = []
        original_shape = tuple(int(dim) for dim in image.shape)

        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            steps.append("grayscale")
        else:
            gray = image.copy()

        brightness = float(np.mean(gray))
        lighting = estimate_lighting_condition(brightness)

        h, w = gray.shape[:2]
        if w < self.target_width:
            new_w, new_h = compute_resize_dimensions(w, h, self.target_width)
            gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            steps.append("upscale_cubic")

        denoised = cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)
        steps.append("bilateral_denoise")

        enhanced = denoised
        if self.apply_clahe:
            clip = 3.0 if lighting == "low_light" else 2.0
            clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
            enhanced = clahe.apply(denoised)
            steps.append("clahe_contrast")

        output = enhanced
        if self.apply_threshold:
            output = cv2.adaptiveThreshold(
                enhanced,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                blockSize=21,
                C=10,
            )
            steps.append("adaptive_threshold")

        processed_shape = tuple(int(dim) for dim in output.shape)
        return PreprocessingResult(
            image=output,
            steps_applied=steps,
            original_shape=original_shape,
            processed_shape=processed_shape,
            brightness_score=round(brightness, 2),
            lighting_condition=lighting,
        )
