# Computer-Vision

Image classification, detection, and semantic-segmentation projects.

## Projects

- [`Malaria-prediction`](./projects/Malaria-prediction/) — [original repository](./projects/Malaria-prediction/)
- [`Self-Driving-Car-Semantic-Segmentation-using-U-Net`](./projects/Self-Driving-Car-Semantic-Segmentation-using-U-Net/) — [original repository](./projects/Self-Driving-Car-Semantic-Segmentation-using-U-Net/)
- [`Skin-cancer-prediction`](./projects/Skin-cancer-prediction/) — [original repository](./projects/Skin-cancer-prediction/)
- [`hieroglyphs-recognition`](./projects/hieroglyphs-recognition/) — [original repository](./projects/hieroglyphs-recognition/)
- [`pest-detection`](./projects/pest-detection/) — [original repository](./projects/pest-detection/)
- [`weed-detection`](./projects/weed-detection/) — [original repository](./projects/weed-detection/)

## Engineering standard

Each project keeps its own README, dependencies, tests, notebooks, and engineering review. Original standalone repositories remain unchanged during this migration.

## Integrated detection system

The two detection workflows (`pest-detection` and `weed-detection`) now share the same production-minded contract:

- validate COCO structure, image references, dimensions, paths, and labels before conversion;
- split before augmentation and keep exact or known derivative duplicates together;
- use deterministic seeds and explicit artifacts, with no placeholder data or fabricated metrics;
- train from pretrained YOLO weights with a high-quality configurable recipe (higher resolution, AdamW, cosine decay, warmup, late mosaic shutdown, moderate mixup, AMP, patience, and plots);
- evaluate only real artifacts and clearly distinguish validation metrics from an independent test benchmark.

The repository does not include datasets or trained weights, so no honest numerical mAP claim can be made from this checkout. A real “best result” requires running the documented pipeline on the intended dataset, selecting checkpoints on validation data, and reporting the final result once on an untouched labelled test split.
