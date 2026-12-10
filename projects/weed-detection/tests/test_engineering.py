from __future__ import annotations

import json
from pathlib import Path

from weed_detection import coco_to_yolo, split_dataset, training_config

REPO_ROOT = Path(__file__).parents[1]


def test_notebook_is_clean_and_all_code_compiles() -> None:
    notebook = json.loads((REPO_ROOT / "weed-detection.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] >= 4
    for cell in notebook["cells"]:
        assert cell.get("outputs", []) == []
        if cell["cell_type"] == "code":
            assert cell.get("execution_count") is None
            source = "".join(cell.get("source", []))
            compile(source, "weed-detection.ipynb", "exec")
            assert "/kaggle/" not in source
            assert "!pip install" not in source


def test_coco_conversion_and_grouped_split(tmp_path: Path) -> None:
    train = tmp_path / "train"
    train.mkdir()
    (train / "plant_a.rf.one.jpg").write_bytes(b"not decoded by converter")
    (train / "plant_b.rf.two.jpg").write_bytes(b"not decoded by converter")
    (train / "_annotations.coco.json").write_text(
        json.dumps(
            {
                "categories": [{"id": 7, "name": "weed"}],
                "images": [
                    {"id": 1, "file_name": "plant_a.rf.one.jpg", "width": 100, "height": 100},
                    {"id": 2, "file_name": "plant_b.rf.two.jpg", "width": 100, "height": 100},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 7, "bbox": [10, 20, 30, 40]},
                    {"id": 2, "image_id": 2, "category_id": 7, "bbox": [0, 0, 100, 100]},
                ],
            }
        ),
        encoding="utf-8",
    )
    converted = tmp_path / "converted"
    report = coco_to_yolo(train / "_annotations.coco.json", train, converted)
    assert report["images"] == 2
    assert (converted / "labels" / "plant_a.rf.one.txt").read_text(encoding="utf-8").startswith("0 ")
    split = split_dataset(converted / "images", tmp_path / "dataset", validation_fraction=0.5, seed=42)
    assert split == {"train": 1, "val": 1}
    assert set((tmp_path / "dataset" / "images" / "train").iterdir()) | set((tmp_path / "dataset" / "images" / "val").iterdir())


def test_training_config_uses_the_same_run_name_as_evaluation(tmp_path: Path) -> None:
    config = training_config(tmp_path / "artifacts", tmp_path / "dataset.yaml", seed=11)
    assert config["name"] == "yolo11m_weed_detection_optimized"
    assert config["imgsz"] == 832
    assert config["optimizer"] == "AdamW"
    assert config["seed"] == 11


def test_flattened_output_name_collision_is_rejected(tmp_path: Path) -> None:
    train = tmp_path / "train"
    (train / "one").mkdir(parents=True)
    (train / "two").mkdir()
    (train / "one" / "plant.jpg").write_bytes(b"one")
    (train / "two" / "plant.jpg").write_bytes(b"two")
    (train / "_annotations.coco.json").write_text(
        json.dumps(
            {
                "categories": [{"id": 1, "name": "weed"}],
                "images": [
                    {"id": 1, "file_name": "one/plant.jpg", "width": 10, "height": 10},
                    {"id": 2, "file_name": "two/plant.jpg", "width": 10, "height": 10},
                ],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )
    import pytest

    with pytest.raises(ValueError, match="collide"):
        coco_to_yolo(train / "_annotations.coco.json", train, tmp_path / "converted")
