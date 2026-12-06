"""AI Companion for Visually Impaired Individuals.

A modular, edge-ready assistive system combining Optical Character Recognition
(OCR), real-time object detection, facial recognition, ultrasonic obstacle
proximity sensing, and voice-driven text-to-speech interaction.
"""

from ai_companion.config import CompanionConfig, load_config
from ai_companion.pipeline import AICompanionPipeline

__all__ = ["AICompanionPipeline", "CompanionConfig", "load_config"]
__version__ = "1.0.0"
