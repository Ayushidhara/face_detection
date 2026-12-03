"""Haar Cascade face-detection utilities."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image


FaceRect = Tuple[int, int, int, int]


class FaceDetector:
    """Detect faces in RGB images using OpenCV Haar Cascade."""

    def __init__(
        self,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_size: Tuple[int, int] = (30, 30),
    ) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.classifier = cv2.CascadeClassifier(cascade_path)
        if self.classifier.empty():
            raise RuntimeError("Could not load the Haar Cascade classifier.")

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    @staticmethod
    def load_uploaded_image(uploaded_file) -> np.ndarray:
        """Load an uploaded image as an RGB NumPy array."""
        try:
            with Image.open(uploaded_file) as pil_image:
                pil_image = pil_image.convert("RGB")
                return np.array(pil_image)
        except Exception as exc:
            raise ValueError("Invalid or unsupported image file.") from exc

    def detect_faces(self, rgb_image: np.ndarray) -> List[FaceRect]:
        """Return (x, y, width, height) rectangles for detected faces."""
        if rgb_image is None or rgb_image.size == 0:
            return []
        if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
            raise ValueError("The image must be a three-channel RGB image.")

        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.classifier.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]

    @staticmethod
    def preprocess_face(
        rgb_image: np.ndarray,
        rect: FaceRect,
        size: Tuple[int, int] = (200, 200),
    ) -> np.ndarray:
        """Crop and normalize a face for LBPH recognition."""
        x, y, w, h = rect
        rgb_face = rgb_image[y:y + h, x:x + w]
        if rgb_face.size == 0:
            raise ValueError("The face rectangle does not contain image pixels.")

        gray_face = cv2.cvtColor(rgb_face, cv2.COLOR_RGB2GRAY)
        gray_face = cv2.resize(gray_face, size, interpolation=cv2.INTER_CUBIC)
        return cv2.equalizeHist(gray_face)

    @staticmethod
    def draw_results(
        rgb_image: np.ndarray,
        faces: List[FaceRect],
        labels: List[str] | None = None,
    ) -> np.ndarray:
        """Draw boxes and optional names on an RGB image."""
        output = rgb_image.copy()
        labels = labels or ["Face"] * len(faces)

        for (x, y, w, h), label in zip(faces, labels):
            recognized = label not in ("Unknown", "Face")
            box_color = (40, 180, 99) if recognized else (52, 152, 219)
            cv2.rectangle(output, (x, y), (x + w, y + h), box_color, 3)

            (text_w, text_h), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                2,
            )
            text_y = max(y - 10, text_h + 8)
            cv2.rectangle(
                output,
                (x, text_y - text_h - 8),
                (x + text_w + 10, text_y + baseline),
                box_color,
                -1,
            )
            cv2.putText(
                output,
                label,
                (x + 5, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return output
