"""Pure NumPy contracts shared by the inference UI and tests.

These helpers intentionally do not import TensorFlow, Streamlit, OpenCV, or
Pandas so static and contract tests can run without the heavyweight runtime.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def validate_model_output_shape(output_shape: object, num_classes: int) -> tuple[object, ...]:
    """Validate a single segmentation output shape and return it as a tuple."""
    if isinstance(output_shape, list):
        raise ValueError(  # noqa: TRY004 - invalid model contract is a value error for callers
            "The model must expose one tensor output, not multiple outputs."
        )
    try:
        shape = tuple(output_shape)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"Model output shape is not a sequence: {output_shape!r}") from exc
    if len(shape) != 4:
        raise ValueError(
            "Expected model output shape [batch, height, width, classes], "
            f"received {output_shape!r}."
        )
    if shape[-1] != num_classes:
        raise ValueError(
            f"Expected {num_classes} output classes, received shape {output_shape!r}."
        )
    for dimension_name, dimension in zip(("height", "width"), shape[1:3]):
        if dimension is not None and (not isinstance(dimension, (int, np.integer)) or dimension <= 0):
            raise ValueError(f"Model output {dimension_name} must be positive or None; received {dimension!r}.")
    return shape


def validate_model_input_shape(input_shape: object) -> tuple[object, ...]:
    """Require a single image input with three channels."""
    if isinstance(input_shape, list):
        raise ValueError(  # noqa: TRY004 - invalid model contract is a value error for callers
            "The model must expose one image input, not multiple inputs."
        )
    try:
        shape = tuple(input_shape)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"Model input shape is not a sequence: {input_shape!r}") from exc
    if len(shape) != 4 or shape[-1] != 3:
        raise ValueError(f"Expected model input shape [batch, height, width, 3], received {input_shape!r}.")
    for dimension_name, dimension in zip(("height", "width"), shape[1:3]):
        if dimension is not None and (not isinstance(dimension, (int, np.integer)) or dimension <= 0):
            raise ValueError(f"Model input {dimension_name} must be positive or None; received {dimension!r}.")
    return shape


def prediction_to_probabilities(prediction: object, num_classes: int) -> np.ndarray:
    """Return finite per-pixel probabilities, applying softmax to logits if needed."""
    array = np.asarray(prediction, dtype=np.float32)
    if array.ndim != 4 or array.shape[-1] != num_classes:
        raise ValueError(f"Unexpected prediction shape: {array.shape}; expected [batch, height, width, {num_classes}].")
    if not np.isfinite(array).all():
        raise ValueError("Model prediction contains NaN or infinite values.")
    sums = array.sum(axis=-1, keepdims=True)
    is_probability = np.all(array >= 0) and np.allclose(sums, 1.0, atol=1e-4)
    if is_probability:
        return array
    shifted = array - np.max(array, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def validate_class_mask(pred_mask: object, num_classes: int) -> np.ndarray:
    """Validate a non-empty integer class mask and return int32 values."""
    array = np.asarray(pred_mask)
    if array.size == 0:
        raise ValueError("Class mask must not be empty.")
    if not np.issubdtype(array.dtype, np.integer) and (
        not np.all(np.isfinite(array)) or not np.all(array == np.floor(array))
    ):
        raise ValueError("Class mask values must be finite integers.")
    array = array.astype(np.int32, copy=False)
    if np.any(array < 0) or np.any(array >= num_classes):
        raise ValueError(f"Class mask contains values outside [0, {num_classes - 1}].")
    return array


def class_coverage(pred_mask: object, class_names: Sequence[str]) -> dict[str, float]:
    """Return percentages for present classes; percentages sum to 100."""
    validated = validate_class_mask(pred_mask, len(class_names))
    counts = np.bincount(validated.reshape(-1), minlength=len(class_names))
    total = validated.size
    return {
        class_names[class_id]: round(float(count / total * 100.0), 2)
        for class_id, count in enumerate(counts)
        if count
    }


def segmentation_metrics(
    truth_mask: object, predicted_mask: object, num_classes: int
) -> dict[str, object]:
    """Compute leakage-free pixel metrics from integer masks only.

    The function reports metrics over classes present in either mask and keeps
    the confusion matrix so rare-class failures cannot be hidden by pixel
    accuracy. Inputs are validated before any arithmetic is performed.
    """

    truth = validate_class_mask(truth_mask, num_classes).reshape(-1)
    predicted = validate_class_mask(predicted_mask, num_classes).reshape(-1)
    if truth.size != predicted.size:
        raise ValueError("truth_mask and predicted_mask must contain the same number of pixels")
    confusion = np.bincount(
        truth * num_classes + predicted,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)
    true_positive = np.diag(confusion).astype(np.float64)
    union = confusion.sum(axis=1) + confusion.sum(axis=0) - true_positive
    denominator = confusion.sum(axis=1) + confusion.sum(axis=0)
    present = union > 0
    iou = np.divide(true_positive, union, out=np.zeros(num_classes), where=present)
    dice = np.divide(true_positive * 2.0, denominator, out=np.zeros(num_classes), where=denominator > 0)
    return {
        "pixel_accuracy": float(true_positive.sum() / truth.size),
        "mean_iou": float(iou[present].mean()) if np.any(present) else 0.0,
        "mean_dice": float(dice[denominator > 0].mean()) if np.any(denominator > 0) else 0.0,
        "per_class_iou": iou.tolist(),
        "per_class_dice": dice.tolist(),
        "confusion_matrix": confusion,
    }
