#!/usr/bin/env python3
"""
Convert the hierarchical VOC-XML dataset under dataset/person_car_animal to
COCO detection annotations while preserving the fine-grained 85-class taxonomy.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import xml.etree.ElementTree as ET

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_label_definitions(labels_py: Path) -> Tuple[List[str], Dict[str, str]]:
    spec = importlib.util.spec_from_file_location("person_car_animal_labels", labels_py)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    train_labels = list(module.personcar_train_nc85)
    raw_to_train: Dict[str, str] = {}

    for train_name, raw_names in module.personcar_to_train.items():
        for raw_name in raw_names:
            raw_to_train[raw_name] = train_name

    for train_name in train_labels:
        raw_to_train.setdefault(train_name, train_name)

    return train_labels, raw_to_train


def build_image_lookup(image_dir: Path) -> Dict[str, Path]:
    lookup: Dict[str, Path] = {}
    if not image_dir.exists():
        return lookup

    for path in image_dir.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            lookup[path.stem] = path
    return lookup


def resolve_image_path(xml_path: Path, image_lookup: Dict[str, Path]) -> Optional[Path]:
    if xml_path.stem in image_lookup:
        return image_lookup[xml_path.stem]
    return None


def parse_image_size(xml_root: ET.Element, image_path: Optional[Path]) -> Tuple[int, int]:
    width = xml_root.findtext("./size/width")
    height = xml_root.findtext("./size/height")

    if width and height:
        return int(float(width)), int(float(height))

    if image_path is None:
        raise ValueError("Image size is missing from XML and image file is unavailable.")

    with Image.open(image_path) as image:
        return image.size


def clamp_bbox(xmin: float, ymin: float, xmax: float, ymax: float, width: int, height: int) -> Optional[List[float]]:
    xmin = max(0.0, min(xmin, float(width)))
    ymin = max(0.0, min(ymin, float(height)))
    xmax = max(0.0, min(xmax, float(width)))
    ymax = max(0.0, min(ymax, float(height)))

    if xmax <= xmin or ymax <= ymin:
        return None

    return [xmin, ymin, xmax - xmin, ymax - ymin]


def convert_split(
    split_root: Path,
    output_json: Path,
    train_labels: List[str],
    raw_to_train: Dict[str, str],
    include_empty_images: bool,
) -> Dict[str, int]:
    category_to_id = {name: idx for idx, name in enumerate(train_labels)}

    images: List[dict] = []
    annotations: List[dict] = []
    categories = [{"id": idx, "name": name} for idx, name in enumerate(train_labels)]

    image_id = 0
    annotation_id = 0
    annotated_rel_paths = set()
    raw_counter: Counter[str] = Counter()
    mapped_counter: Counter[str] = Counter()
    skipped_invalid_boxes = 0
    skipped_missing_images = 0

    cluster_dirs = sorted(path for path in split_root.iterdir() if path.is_dir())

    for cluster_dir in cluster_dirs:
        image_dir = cluster_dir / "images"
        label_dir = cluster_dir / "labels"
        image_lookup = build_image_lookup(image_dir)

        if not label_dir.exists():
            continue

        for xml_path in sorted(label_dir.glob("*.xml")):
            image_path = resolve_image_path(xml_path, image_lookup)
            if image_path is None:
                skipped_missing_images += 1
                continue

            xml_root = ET.parse(xml_path).getroot()
            width, height = parse_image_size(xml_root, image_path)
            rel_image_path = image_path.relative_to(split_root).as_posix()

            images.append(
                {
                    "id": image_id,
                    "file_name": rel_image_path,
                    "width": width,
                    "height": height,
                }
            )
            annotated_rel_paths.add(rel_image_path)

            for obj in xml_root.findall("./object"):
                raw_name = (obj.findtext("name") or "").strip()
                if not raw_name:
                    continue

                raw_counter[raw_name] += 1
                mapped_name = raw_to_train.get(raw_name)
                if mapped_name is None:
                    raise KeyError(f"Unmapped label '{raw_name}' found in {xml_path}")

                bndbox = obj.find("bndbox")
                if bndbox is None:
                    continue

                xmin = float(bndbox.findtext("xmin", "0"))
                ymin = float(bndbox.findtext("ymin", "0"))
                xmax = float(bndbox.findtext("xmax", "0"))
                ymax = float(bndbox.findtext("ymax", "0"))
                bbox = clamp_bbox(xmin, ymin, xmax, ymax, width, height)
                if bbox is None:
                    skipped_invalid_boxes += 1
                    continue

                mapped_counter[mapped_name] += 1
                annotations.append(
                    {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": category_to_id[mapped_name],
                        "bbox": bbox,
                        "area": bbox[2] * bbox[3],
                        "iscrowd": 0,
                    }
                )
                annotation_id += 1

            image_id += 1

        if include_empty_images and image_dir.exists():
            for image_path in sorted(image_lookup.values()):
                rel_image_path = image_path.relative_to(split_root).as_posix()
                if rel_image_path in annotated_rel_paths:
                    continue

                with Image.open(image_path) as image:
                    width, height = image.size

                images.append(
                    {
                        "id": image_id,
                        "file_name": rel_image_path,
                        "width": width,
                        "height": height,
                    }
                )
                image_id += 1

    output_json.parent.mkdir(parents=True, exist_ok=True)
    coco = {
        "info": {
            "description": f"person_car_animal {split_root.name} converted from VOC XML to COCO",
        },
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    with output_json.open("w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=False)

    print(f"[{split_root.name}] images={len(images)} annotations={len(annotations)} categories={len(categories)}")
    print(f"[{split_root.name}] skipped_missing_images={skipped_missing_images} skipped_invalid_boxes={skipped_invalid_boxes}")

    top_raw = ", ".join(f"{name}:{count}" for name, count in raw_counter.most_common(10))
    top_mapped = ", ".join(f"{name}:{count}" for name, count in mapped_counter.most_common(10))
    print(f"[{split_root.name}] top_raw_labels={top_raw}")
    print(f"[{split_root.name}] top_mapped_labels={top_mapped}")

    return {
        "images": len(images),
        "annotations": len(annotations),
        "categories": len(categories),
        "skipped_missing_images": skipped_missing_images,
        "skipped_invalid_boxes": skipped_invalid_boxes,
    }


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    dataset_root = repo_root / "dataset" / "person_car_animal"

    parser = argparse.ArgumentParser(description="Convert person_car_animal VOC XML to COCO JSON.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=dataset_root,
        help="Dataset root containing train/, val/, and LABELS.py",
    )
    parser.add_argument(
        "--train-json",
        type=Path,
        default=dataset_root / "annotations" / "train_85class_coco.json",
        help="Output COCO json for the train split.",
    )
    parser.add_argument(
        "--val-json",
        type=Path,
        default=dataset_root / "annotations" / "val_85class_coco.json",
        help="Output COCO json for the val split.",
    )
    parser.add_argument(
        "--no-include-empty-images",
        action="store_true",
        help="Skip images without matching XML annotations.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    labels_py = dataset_root / "LABELS.py"
    train_root = dataset_root / "train"
    val_root = dataset_root / "val"

    train_labels, raw_to_train = load_label_definitions(labels_py)
    include_empty_images = not args.no_include_empty_images

    train_stats = convert_split(train_root, args.train_json.resolve(), train_labels, raw_to_train, include_empty_images)
    val_stats = convert_split(val_root, args.val_json.resolve(), train_labels, raw_to_train, include_empty_images)

    print("done")
    print(json.dumps({"train": train_stats, "val": val_stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
