"""Chargement et inférence des modèles Keras entraînés."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG_PATH = ROOT / "config" / "models.json"
CLASS_NAMES_PATH = ROOT / "config" / "class_names.json"


def load_config() -> tuple[dict[str, dict[str, Any]], list[str]]:
    config = json.loads(MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    if len(names) != 43:
        raise ValueError(f"La liste de classes doit contenir 43 noms (reçu : {len(names)}).")
    return config, names


def checkpoint_path(model_name: str, config: dict[str, dict[str, Any]]) -> Path | None:
    raw_path = config[model_name].get("checkpoint")
    if not raw_path:
        return None
    path = Path(raw_path)
    return path if path.is_absolute() else ROOT / path


def checkpoint_status(model_name: str, config: dict[str, dict[str, Any]]) -> tuple[bool, str]:
    path = checkpoint_path(model_name, config)
    if path is None:
        return False, "Aucun chemin de poids renseigné dans config/models.json."
    if not path.is_file():
        return False, f"Fichier absent : {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}"
    return True, str(path)


def prepare_image(image: Image.Image, model_name: str, config: dict[str, dict[str, Any]]) -> np.ndarray:
    """Applique uniquement les transformations observées dans le notebook associé."""
    settings = config[model_name]
    size = int(settings["size"])
    array = np.asarray(image.resize((size, size)), dtype=np.uint8)
    scale = settings["scale"]
    if scale == "divide_255":
        array = array.astype(np.float32) / 255.0
    elif scale != "uint8_255":
        raise ValueError(f"Prétraitement inconnu pour {model_name}: {scale}")
    return np.expand_dims(array, axis=0)


def load_keras_model(model_name: str, config: dict[str, dict[str, Any]]):
    """Import TensorFlow à la demande et charge les poids sans compilation."""
    ok, message = checkpoint_status(model_name, config)
    if not ok:
        raise FileNotFoundError(message)
    import tensorflow as tf

    custom_objects = {}
    if model_name == "ViT":
        @tf.keras.utils.register_keras_serializable(package="GTSRB")
        class AddPosition(tf.keras.layers.Layer):
            def build(self, input_shape):
                self.pos = self.add_weight(
                    name="pos",
                    shape=(1, input_shape[1], input_shape[2]),
                    initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02),
                )

            def call(self, inputs):
                return inputs + self.pos

        custom_objects["AddPosition"] = AddPosition
        custom_objects["Custom>AddPosition"] = AddPosition

    path = checkpoint_path(model_name, config)
    model = tf.keras.models.load_model(path, compile=False, custom_objects=custom_objects)
    shape = model.input_shape
    expected = (int(config[model_name]["size"]), int(config[model_name]["size"]), 3)
    if tuple(shape[-3:]) != expected:
        raise ValueError(f"Entrée inattendue pour {model_name}: {shape}; attendu (*, {expected}).")
    if int(model.output_shape[-1]) != 43:
        raise ValueError(f"Le modèle {model_name} doit produire 43 scores, pas {model.output_shape[-1]}.")
    return model


def predict(model, image: Image.Image, model_name: str, config: dict[str, dict[str, Any]]) -> np.ndarray:
    batch = prepare_image(image, model_name, config)
    probabilities = np.asarray(model(batch, training=False))[0].astype(float)
    if probabilities.shape != (43,) or not np.isfinite(probabilities).all():
        raise ValueError("Le modèle a renvoyé des scores invalides ou un nombre de classes inattendu.")
    if (probabilities < 0).any() or (probabilities > 1).any():
        probabilities = np.exp(probabilities - probabilities.max())
        probabilities /= probabilities.sum()
    return probabilities
