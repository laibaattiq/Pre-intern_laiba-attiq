"""Dataset loader and balancer for the 5-Fruit (Apple, Banana, Mango, Orange, Cherry) CNN."""

from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub

import config

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _gather_and_copy(source_dirs: list[Path], target_dir: Path, max_items: int) -> int:
    """Copy up to `max_items` image files from `source_dirs` into `target_dir`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    collected: list[Path] = []
    for folder in source_dirs:
        if folder.is_dir():
            collected.extend(
                p for p in sorted(folder.iterdir()) if p.suffix.lower() in VALID_EXTENSIONS
            )

    chosen = collected[:max_items]
    for idx, src_path in enumerate(chosen):
        shutil.copy2(src_path, target_dir / f"{idx:04d}_{src_path.name}")
    return len(chosen)


def prepare_fruit_dataset(rebuild: bool = False) -> Path:
    """Download/cache Kaggle fruit disease datasets and build a balanced directory."""
    if config.DATASET_DIR.exists() and not rebuild:
        existing = [d for d in config.DATASET_DIR.iterdir() if d.is_dir()]
        if len(existing) >= 16:
            return config.DATASET_DIR

    if config.DATASET_DIR.exists():
        shutil.rmtree(config.DATASET_DIR)
    config.DATASET_DIR.mkdir(parents=True, exist_ok=True)

    apple_root = (
        Path(kagglehub.dataset_download("kaivalyashah/apple-disease-detection"))
        / "apple_disease_classification"
    )
    banana_root = (
        Path(kagglehub.dataset_download("shifatearman/bananalsd"))
        / "BananaLSD"
        / "AugmentedSet"
    )
    mango_root = (
        Path(kagglehub.dataset_download("warcoder/mangofruitdds"))
        / "MangoFruitDDS"
        / "SenMangoFruitDDS_original"
    )
    orange_root = Path(kagglehub.dataset_download("jonathansilva2020/orange-diseases-dataset"))

    sources: dict[str, list[Path]] = {
        "Apple___Healthy": [apple_root / "Train" / "Normal_Apple", apple_root / "Test" / "Normal_Apple"],
        "Apple___Blotch": [apple_root / "Train" / "Blotch_Apple", apple_root / "Test" / "Blotch_Apple"],
        "Apple___Rot": [apple_root / "Train" / "Rot_Apple", apple_root / "Test" / "Rot_Apple"],
        "Apple___Scab": [apple_root / "Train" / "Scab_Apple", apple_root / "Test" / "Scab_Apple"],
        "Banana___Healthy": [banana_root / "healthy"],
        "Banana___Cordana": [banana_root / "cordana"],
        "Banana___Pestalotiopsis": [banana_root / "pestalotiopsis"],
        "Banana___Sigatoka": [banana_root / "sigatoka"],
        "Mango___Healthy": [mango_root / "Healthy"],
        "Mango___Alternaria": [mango_root / "Alternaria"],
        "Mango___Anthracnose": [mango_root / "Anthracnose"],
        "Mango___Black_Mould_Rot": [mango_root / "Black Mould Rot"],
        "Orange___Healthy": [orange_root / "train" / "fresh", orange_root / "test" / "fresh"],
        "Orange___Blackspot": [orange_root / "train" / "blackspot", orange_root / "test" / "blackspot"],
        "Orange___Canker": [orange_root / "train" / "canker", orange_root / "test" / "canker"],
        "Orange___Greening": [orange_root / "train" / "grenning", orange_root / "test" / "grenning"],
    }

    try:
        pv_root = Path(kagglehub.dataset_download("mohitsingh1804/plantvillage"))
        cherry_ok = [
            d for d in pv_root.rglob("*")
            if d.is_dir() and "cherry" in d.name.lower() and "healthy" in d.name.lower()
        ]
        cherry_bad = [
            d for d in pv_root.rglob("*")
            if d.is_dir() and "cherry" in d.name.lower() and "mildew" in d.name.lower()
        ]
        if cherry_ok:
            sources["Cherry___Healthy"] = cherry_ok
        if cherry_bad:
            sources["Cherry___Powdery_Mildew"] = cherry_bad
    except Exception as exc:
        print(f"[WARN] Cherry dataset skipped: {exc}")

    total_images = 0
    for class_name, dirs in sources.items():
        saved = _gather_and_copy(dirs, config.DATASET_DIR / class_name, config.SAMPLES_PER_CLASS)
        if saved == 0:
            shutil.rmtree(config.DATASET_DIR / class_name, ignore_errors=True)
        else:
            total_images += saved
            print(f"  - {class_name}: {saved} images")

    print(f"[DONE] Prepared {total_images} images in {config.DATASET_DIR}")
    return config.DATASET_DIR


if __name__ == "__main__":
    prepare_fruit_dataset()
