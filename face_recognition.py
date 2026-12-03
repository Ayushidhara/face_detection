"""LBPH face recognition for locally registered, consent-based identities."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from face_detection import FaceDetector, FaceRect


class LBPHFaceRecognizer:
    """Train and run an OpenCV LBPH recognizer from local face samples."""

    def __init__(
        self,
        dataset_dir: str | Path = "dataset/registered_faces",
        models_dir: str | Path = "models",
        confidence_threshold: float = 85.0,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.models_dir = Path(models_dir)
        self.model_path = self.models_dir / "lbph_face_model.yml"
        self.labels_path = self.models_dir / "lbph_labels.json"
        self.confidence_threshold = confidence_threshold

        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.detector = FaceDetector()
        self.model = cv2.face.LBPHFaceRecognizer_create(
            radius=1, neighbors=8, grid_x=8, grid_y=8
        )
        self.label_to_name: Dict[int, str] = {}
        self.load()

    @staticmethod
    def safe_identity_name(name: str) -> str:
        """Convert a display name to a safe, non-empty folder name."""
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._")
        if not cleaned:
            raise ValueError("Please enter a valid registered name.")
        return cleaned

    def register_samples(
        self, name: str, rgb_images: List[np.ndarray]
    ) -> Tuple[int, int]:
        """Detect, crop, and save face samples for a registered individual."""
        if not rgb_images:
            raise ValueError("Upload at least one consent-based reference image.")

        identity = self.safe_identity_name(name)
        identity_dir = self.dataset_dir / identity
        identity_dir.mkdir(parents=True, exist_ok=True)

        saved = 0
        existing = list(identity_dir.glob("sample_*.jpg"))
        next_index = len(existing) + 1

        for rgb_image in rgb_images:
            faces = self.detector.detect_faces(rgb_image)
            if not faces:
                continue

            largest = max(faces, key=lambda rect: rect[2] * rect[3])
            face = self.detector.preprocess_face(rgb_image, largest)
            sample_path = identity_dir / f"sample_{next_index:04d}.jpg"
            cv2.imwrite(str(sample_path), face)
            if sample_path.exists():
                saved += 1
                next_index += 1

        if saved == 0:
            raise ValueError("No face was detected in the reference image(s).")
        return saved, next_index - len(existing) - 1

    def train(self) -> int:
        """Train LBPH from local registered face images."""
        faces: List[np.ndarray] = []
        labels: List[int] = []
        label_to_name: Dict[int, str] = {}

        identity_dirs = sorted(
            (path for path in self.dataset_dir.iterdir() if path.is_dir()),
            key=lambda path: path.name.lower(),
        )
        for label, identity_dir in enumerate(identity_dirs, start=1):
            label_to_name[label] = identity_dir.name
            for sample_path in sorted(identity_dir.glob("sample_*.jpg")):
                face = cv2.imread(str(sample_path), cv2.IMREAD_GRAYSCALE)
                if face is not None:
                    face = cv2.resize(face, (200, 200), interpolation=cv2.INTER_CUBIC)
                    faces.append(face)
                    labels.append(label)

        if not faces:
            self.delete_model_files()
            self.label_to_name = {}
            return 0

        self.model = cv2.face.LBPHFaceRecognizer_create(
            radius=1, neighbors=8, grid_x=8, grid_y=8
        )
        self.model.train(faces, np.asarray(labels, dtype=np.int32))
        self.model.save(str(self.model_path))

        with self.labels_path.open("w", encoding="utf-8") as file:
            json.dump(label_to_name, file, ensure_ascii=False, indent=2)

        self.label_to_name = label_to_name
        return len(faces)

    def load(self) -> bool:
        """Load a previously trained model and label mapping."""
        if not self.model_path.exists() or not self.labels_path.exists():
            return False

        try:
            self.model.read(str(self.model_path))
            with self.labels_path.open("r", encoding="utf-8") as file:
                raw_labels = json.load(file)
            self.label_to_name = {int(label): name for label, name in raw_labels.items()}
            return True
        except (cv2.error, json.JSONDecodeError, OSError):
            self.label_to_name = {}
            return False

    def recognize_faces(
        self, rgb_image: np.ndarray, faces: List[FaceRect]
    ) -> List[Tuple[str, float]]:
        """Return display name and LBPH distance for every detected face."""
        if not faces:
            return []
        if not self.label_to_name or not self.model_path.exists():
            return [("Unknown", float("inf")) for _ in faces]

        results: List[Tuple[str, float]] = []
        for rect in faces:
            face = self.detector.preprocess_face(rgb_image, rect)
            label, distance = self.model.predict(face)
            registered_name = self.label_to_name.get(label)
            if registered_name is None or distance > self.confidence_threshold:
                results.append(("Unknown", float(distance)))
            else:
                results.append((registered_name.replace("_", " "), float(distance)))
        return results

    def is_trained(self) -> bool:
        return bool(self.label_to_name) and self.model_path.exists()

    def registered_names(self) -> List[str]:
        return sorted(
            (name.replace("_", " ") for name in self.label_to_name.values()),
            key=str.lower,
        )

    def delete_identity(self, name: str) -> bool:
        """Delete all local samples for an identity and retrain if possible."""
        identity = self.safe_identity_name(name)
        identity_dir = self.dataset_dir / identity
        if identity_dir.exists():
            for sample in identity_dir.glob("*"):
                sample.unlink()
            identity_dir.rmdir()
            self.train()
            return True
        return False

    def delete_all(self) -> None:
        """Delete all registered local face data and model files."""
        for identity_dir in self.dataset_dir.iterdir():
            if identity_dir.is_dir():
                for sample in identity_dir.iterdir():
                    if sample.is_file():
                        sample.unlink()
                identity_dir.rmdir()
        self.delete_model_files()
        self.label_to_name = {}

    def delete_model_files(self) -> None:
        for path in (self.model_path, self.labels_path):
            if path.exists():
                path.unlink()
