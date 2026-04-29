# =========================
# 1. Imports and environment checks
# =========================

import os
import io
import gc
import re
import json
import math
import time
import copy
import random
import platform
from dataclasses import dataclass, asdict, is_dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF
from torchvision import models as tv_models

from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt

try:
    import timm
except Exception as e:
    timm = None
    print("timm import warning:", e)

print("Python:", platform.python_version())
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Device count:", torch.cuda.device_count())


# =========================
# 2. Configuration
# =========================

try:
    import google.colab  # type: ignore

    ROOT = Path("/content")
    IN_COLAB = True
except ImportError:
    ROOT = Path(".")
    IN_COLAB = False

PROJECT_ROOT = ROOT / "surface_defect_inspection"


@dataclass
class Config:
    project_name: str = "surface_defect_rcad"
    root_dir: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    artifact_dir: Path = PROJECT_ROOT / "artifacts"
    ckpt_dir: Path = PROJECT_ROOT / "checkpoints"
    history_dir: Path = PROJECT_ROOT / "histories"

    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    mvtec_ad2_categories: Tuple[str, ...] = (
        "can",
        "fabric",
        "fruit_jelly",
        "rice",
        "sheet_metal",
        "vial",
        "wallplugs",
        "walnuts",
    )
    mvtec_loco_categories: Tuple[str, ...] = (
        "breakfast_box",
        "juice_bottle",
        "pushpins",
        "screw_bag",
        "splicing_connectors",
    )
    visa_transfer_categories: Tuple[str, ...] = (
        "capsules",
        "candle",
        "macaroni1",
        "pcb1",
    )

    image_size: int = 224

    # Fallback batch size for any loader call that does not specify one explicitly.
    batch_size: int = 256

    # Dedicated batch sizes used in the main experiment runners.
    train_batch_size_student: int = 64
    train_batch_size_sup: int = 128
    eval_batch_size: int = 256
    knn_batch_size: int = 256

    num_workers: int = 0
    pin_memory: bool = True
    persistent_workers: bool = False

    teacher_model: str = "dinov2_vits14"
    teacher_dim: int = 384
    student_dim: int = 384

    num_train_epochs_student: int = 30
    num_train_epochs_sup: int = 20
    num_train_steps_calibrator: int = 150

    lr_student: float = 3e-4
    lr_calibrator: float = 1e-3
    lr_supervised: float = 2e-4
    weight_decay: float = 1e-4

    support_shots: int = 4
    label_efficiency_shots: Tuple[int, ...] = (0, 2, 8)

    synthetic_margin: float = 0.15
    synthetic_patch_min_frac: float = 0.10
    synthetic_patch_max_frac: float = 0.30
    consistency_weight: float = 0.20
    pseudo_anomaly_weight: float = 0.30

    knn_bank_cap: int = 50000
    topk_percent: float = 0.01
    corruption_severities: Tuple[int, ...] = (1, 3)
    use_mixed_precision: bool = True

    rcad_fusion_weights: Tuple[float, float, float] = (0.50, 0.30, 0.20)
    save_partial_tables_every_category: bool = True


cfg = Config()
DEVICE = cfg.device
torch.backends.cudnn.benchmark = True

for p in [cfg.root_dir, cfg.data_dir, cfg.artifact_dir, cfg.ckpt_dir, cfg.history_dir]:
    p.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(cfg.seed)
print(cfg)


# =========================
# 3. Serialization / filesystem helpers
# =========================


def to_serializable(obj: Any):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.device):
        return str(obj)
    if is_dataclass(obj):
        return {k: to_serializable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def save_json(obj: Any, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_serializable(obj), f, indent=2)


def save_checkpoint(
    model: nn.Module, path: Path, extra: Optional[Dict[str, Any]] = None
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": model.state_dict()}
    if extra is not None:
        payload["extra"] = to_serializable(extra)
    torch.save(payload, path)
    print("Saved checkpoint:", path)


def save_history(history: List[Dict[str, Any]], name: str):
    df = pd.DataFrame(history)
    csv_path = Path(cfg.history_dir) / f"{name}.csv"
    df.to_csv(csv_path, index=False)
    print("Saved history:", csv_path)
    return df, csv_path


# =========================
# Checkpoint reuse helpers
# =========================
def load_checkpoint_payload(path):
    path = Path(path)
    if not path.exists():
        return None
    payload = torch.load(path, map_location=DEVICE)
    print("Loaded existing checkpoint:", path)
    return payload


def maybe_load_history_from_payload(payload):
    if payload is None:
        return []
    return payload.get("extra", {}).get("history", [])


# =========================
# 4. Dataset discovery, manual setup, and verification
# =========================

DATASET_ALIASES = {
    "mvtec": "mvtec_ad2",
    "mvtec_ad2": "mvtec_ad2",
    "mvtecad2": "mvtec_ad2",
    "ad2": "mvtec_ad2",
    "mvtec_loco": "mvtec_loco",
    "loco": "mvtec_loco",
    "visa": "visa",
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
GT_DIR_KEYS = {
    "ground_truth",
    "masks",
    "mask",
    "annotations",
    "annotation",
    "labels",
    "label",
    "gt",
}
NORMAL_KEYS = {"good", "ok", "normal", "normals", "defect_free", "defect-free"}


def canonical_dataset_name(dataset_name: str) -> str:
    key = str(dataset_name).strip().lower()
    return DATASET_ALIASES.get(key, key)


def dataset_root(dataset_name: str) -> Path:
    return Path(cfg.data_dir) / canonical_dataset_name(dataset_name)


def _norm_name(name: str) -> str:
    name = str(name).strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return re.sub(r"_+", "_", name).strip("_")


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def _path_parts_norm(path: Path) -> List[str]:
    return [_norm_name(p) for p in path.parts]


def _contains_gt_dir(path: Path) -> bool:
    return any(part in GT_DIR_KEYS for part in _path_parts_norm(path.parent))


def _is_normal_path(path: Path) -> bool:
    parts = set(_path_parts_norm(path.parent))
    return len(parts.intersection(NORMAL_KEYS)) > 0


def _iter_candidate_category_dirs(root: Path, max_depth: int = 3):
    root = Path(root)
    if not root.exists():
        return
    yield root
    for p in root.rglob("*"):
        if p.is_dir():
            rel_depth = len(p.relative_to(root).parts)
            if rel_depth <= max_depth:
                yield p


def _looks_like_ad2_category_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "train").exists()
        and (path / "validation").exists()
        and (path / "test_public").exists()
    )


def _looks_like_loco_category_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "train").exists()
        and (path / "validation").exists()
        and (path / "test").exists()
    )


def _looks_like_visa_category_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    candidates = [path / "Data" / "Images", path / "images", path / "Images"]
    return any(p.exists() for p in candidates)


def discover_dataset_categories(
    dataset_name: str, root: Optional[Path] = None
) -> List[str]:
    dataset_name = canonical_dataset_name(dataset_name)
    root = Path(root) if root is not None else dataset_root(dataset_name)
    if not root.exists():
        return []

    found = {}
    for d in _iter_candidate_category_dirs(root, max_depth=3):
        if dataset_name == "mvtec_ad2" and _looks_like_ad2_category_dir(d):
            found[_norm_name(d.name)] = d.name
        elif dataset_name == "mvtec_loco" and _looks_like_loco_category_dir(d):
            found[_norm_name(d.name)] = d.name
        elif dataset_name == "visa" and _looks_like_visa_category_dir(d):
            found[_norm_name(d.name)] = d.name
    return sorted(found.values())


def resolve_category_dir(dataset_name: str, root: str, category: str) -> Path:
    dataset_name = canonical_dataset_name(dataset_name)
    root = Path(root)
    want = _norm_name(category)

    for d in _iter_candidate_category_dirs(root, max_depth=3):
        if dataset_name == "mvtec_ad2" and not _looks_like_ad2_category_dir(d):
            continue
        if dataset_name == "mvtec_loco" and not _looks_like_loco_category_dir(d):
            continue
        if dataset_name == "visa" and not _looks_like_visa_category_dir(d):
            continue
        if _norm_name(d.name) == want:
            return d

    available = discover_dataset_categories(dataset_name, root)
    raise FileNotFoundError(
        f"Could not resolve category={category!r} for dataset={dataset_name!r} under root={root}. "
        f"Available categories: {available}"
    )


def _gather_image_files(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    out = []
    for p in folder.rglob("*"):
        if _is_image_file(p) and not _contains_gt_dir(p):
            out.append(p)
    return sorted(out)


def _find_mask_for_image(img_path: Path, search_roots: List[Path]) -> Optional[str]:
    stem = img_path.stem
    parent_hint = _norm_name(img_path.parent.name)
    patterns = [
        f"{stem}.png",
        f"{stem}.jpg",
        f"{stem}.jpeg",
        f"{stem}.bmp",
        f"{stem}_mask.png",
        f"{stem}_mask.jpg",
        f"{stem}_label.png",
    ]
    for root in search_roots:
        root = Path(root)
        if not root.exists():
            continue
        for pat in patterns:
            direct = list(root.rglob(pat))
            if direct:
                return str(direct[0])
            hinted = root / parent_hint
            if hinted.exists():
                hinted_matches = list(hinted.rglob(pat))
                if hinted_matches:
                    return str(hinted_matches[0])
    return None


def prepare_visa_dataset(root: str) -> None:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    try:
        from anomalib.data import Visa
    except Exception as e:
        raise RuntimeError(
            "Could not import anomalib Visa datamodule. Install anomalib first."
        ) from e

    try:
        dm = Visa(
            root=str(root),
            category="capsules",
            train_batch_size=1,
            eval_batch_size=1,
            num_workers=0,
        )
    except TypeError:
        dm = Visa(
            root=str(root),
            category="capsules",
            image_size=(cfg.image_size, cfg.image_size),
        )

    dm.prepare_data()
    if len(discover_dataset_categories("visa", root)) == 0:
        raise FileNotFoundError(
            f"VisA prepare_data() finished, but no recognized category layout was found under {root}"
        )
    print("VisA ready at:", root)


def verify_dataset_layout(
    dataset_name: str, root: Optional[Path] = None, strict: bool = False
) -> Dict[str, Any]:
    dataset_name = canonical_dataset_name(dataset_name)
    root = Path(root) if root is not None else dataset_root(dataset_name)
    root.mkdir(parents=True, exist_ok=True)

    categories = discover_dataset_categories(dataset_name, root)
    summary = {
        "dataset": dataset_name,
        "root": str(root),
        "exists": root.exists(),
        "num_categories": len(categories),
        "categories": categories,
    }

    print(f"Dataset: {dataset_name}")
    print(f"Root   : {root}")
    print(f"Found  : {len(categories)} categories")
    if len(categories) > 0:
        print("Sample :", categories[: min(8, len(categories))])

    if strict and len(categories) == 0:
        raise FileNotFoundError(
            f"No valid categories found for dataset={dataset_name!r} under {root}.\n"
            f"Expected manual extraction inside:\n"
            f"  {dataset_root('mvtec_ad2')} for MVTec AD 2\n"
            f"  {dataset_root('mvtec_loco')} for MVTec LOCO AD\n"
            f"  {dataset_root('visa')} for VisA"
        )
    return summary


def ensure_dataset_layout(dataset_name: str, auto_prepare_visa: bool = False) -> Path:
    dataset_name = canonical_dataset_name(dataset_name)
    root = dataset_root(dataset_name)
    root.mkdir(parents=True, exist_ok=True)

    if (
        dataset_name == "visa"
        and len(discover_dataset_categories(dataset_name, root)) == 0
        and auto_prepare_visa
    ):
        print(f"Preparing dataset: {dataset_name} at {root}")
        prepare_visa_dataset(root)

    verify_dataset_layout(dataset_name, root=root, strict=True)
    return root


print("Expected extraction roots:")
print(" - MVTec AD 2 :", dataset_root("mvtec_ad2"))
print(" - MVTec LOCO :", dataset_root("mvtec_loco"))
print(" - VisA       :", dataset_root("visa"))
print(
    "\nTip: extract the downloaded archives into those folders (or a single wrapper folder inside them)."
)


# =========================
# 5. Dataset wrappers
# =========================

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pil_loader(path: str):
    return Image.open(path).convert("RGB")


def read_mask_or_zeros(mask_path: Optional[str], size_hw: Tuple[int, int]):
    if (
        mask_path is None
        or str(mask_path).strip() == ""
        or not os.path.exists(mask_path)
    ):
        return Image.fromarray(np.zeros(size_hw, dtype=np.uint8))
    return Image.open(mask_path).convert("L")


def build_clean_transform(img_size: int):
    return T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_mask_transform(img_size: int):
    return T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.NEAREST),
            T.PILToTensor(),
        ]
    )


class MVTecAD2OneClassDataset(Dataset):
    """Main benchmark wrapper for MVTec AD 2."""

    def __init__(
        self, root: str, category: str, split: str = "train", img_size: int = 224
    ):
        self.root = Path(root)
        self.category = category
        self.split = split
        self.img_tf = build_clean_transform(img_size)
        self.mask_tf = build_mask_transform(img_size)
        self.samples: List[Dict[str, Any]] = []

        cat_root = resolve_category_dir("mvtec_ad2", self.root, category)

        if split == "train":
            for subset in ["train", "validation"]:
                subset_dir = cat_root / subset
                if subset_dir.exists():
                    for p in _gather_image_files(subset_dir):
                        self.samples.append(
                            {
                                "img_path": str(p),
                                "mask_path": None,
                                "label": 0,
                                "defect_type": "good",
                            }
                        )
        elif split == "test":
            test_dir = cat_root / "test_public"
            if not test_dir.exists():
                raise FileNotFoundError(
                    f"Missing MVTec AD 2 public test folder: {test_dir}"
                )
            gt_roots = [
                cat_root / "ground_truth",
                cat_root / "ground_truth_public",
                cat_root / "test_public_ground_truth",
                cat_root / "test_public" / "ground_truth",
                cat_root / "test_public" / "masks",
                cat_root / "test_public" / "annotations",
            ]
            for p in _gather_image_files(test_dir):
                label = 0 if _is_normal_path(p) else 1
                mask_path = None if label == 0 else _find_mask_for_image(p, gt_roots)
                defect_type = "good" if label == 0 else _norm_name(p.parent.name)
                self.samples.append(
                    {
                        "img_path": str(p),
                        "mask_path": mask_path,
                        "label": label,
                        "defect_type": defect_type,
                    }
                )
        else:
            raise ValueError("split must be 'train' or 'test'")

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No MVTec AD 2 samples found for category={category}, split={split}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = pil_loader(s["img_path"])
        mask = read_mask_or_zeros(s["mask_path"], img.size[::-1])
        x = self.img_tf(img)
        m = self.mask_tf(mask).float() / 255.0
        if m.ndim == 3:
            m = m[:1]
        return {
            "image": x,
            "mask": m,
            "label": torch.tensor(s["label"], dtype=torch.long),
            "img_path": s["img_path"],
            "mask_path": s["mask_path"] if s["mask_path"] is not None else "",
            "defect_type": s["defect_type"],
            "category": self.category,
        }


class MVTecLOCOOneClassDataset(Dataset):
    """Wrapper for MVTec LOCO AD."""

    def __init__(
        self, root: str, category: str, split: str = "train", img_size: int = 224
    ):
        self.root = Path(root)
        self.category = category
        self.split = split
        self.img_tf = build_clean_transform(img_size)
        self.mask_tf = build_mask_transform(img_size)
        self.samples: List[Dict[str, Any]] = []

        cat_root = resolve_category_dir("mvtec_loco", self.root, category)

        if split == "train":
            for subset in ["train", "validation"]:
                subset_dir = cat_root / subset
                if not subset_dir.exists():
                    continue
                files = _gather_image_files(subset_dir)
                normal_files = [p for p in files if _is_normal_path(p)]
                if len(normal_files) == 0 and subset == "train":
                    normal_files = files
                for p in normal_files:
                    self.samples.append(
                        {
                            "img_path": str(p),
                            "mask_path": None,
                            "label": 0,
                            "defect_type": "good",
                        }
                    )
        elif split == "test":
            test_dir = cat_root / "test"
            gt_roots = [
                cat_root / "ground_truth",
                cat_root / "test" / "ground_truth",
                cat_root / "test" / "masks",
                cat_root / "test" / "annotations",
            ]
            for p in _gather_image_files(test_dir):
                label = 0 if _is_normal_path(p) else 1
                mask_path = None if label == 0 else _find_mask_for_image(p, gt_roots)
                defect_type = "good" if label == 0 else _norm_name(p.parent.name)
                self.samples.append(
                    {
                        "img_path": str(p),
                        "mask_path": mask_path,
                        "label": label,
                        "defect_type": defect_type,
                    }
                )
        else:
            raise ValueError("split must be 'train' or 'test'")

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No MVTec LOCO samples found for category={category}, split={split}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = pil_loader(s["img_path"])
        mask = read_mask_or_zeros(s["mask_path"], img.size[::-1])
        x = self.img_tf(img)
        m = self.mask_tf(mask).float() / 255.0
        if m.ndim == 3:
            m = m[:1]
        return {
            "image": x,
            "mask": m,
            "label": torch.tensor(s["label"], dtype=torch.long),
            "img_path": s["img_path"],
            "mask_path": s["mask_path"] if s["mask_path"] is not None else "",
            "defect_type": s["defect_type"],
            "category": self.category,
        }


class VisaOneClassDataset(Dataset):
    """Flexible VisA wrapper for different extracted trees."""

    def __init__(
        self, root: str, category: str, split: str = "train", img_size: int = 224
    ):
        self.root = Path(root)
        self.category = category
        self.split = split
        self.img_tf = build_clean_transform(img_size)
        self.mask_tf = build_mask_transform(img_size)
        self.samples: List[Dict[str, Any]] = []

        cat_root = resolve_category_dir("visa", self.root, category)
        image_roots = [
            cat_root / "Data" / "Images",
            cat_root / "images",
            cat_root / "Images",
        ]
        mask_roots = [
            cat_root / "Data" / "Masks",
            cat_root / "masks",
            cat_root / "Masks",
        ]

        img_root = next((p for p in image_roots if p.exists()), None)
        mask_root = next((p for p in mask_roots if p.exists()), None)
        if img_root is None:
            raise FileNotFoundError(f"Could not find VisA image root for {category}")

        def gather_files(folder_names):
            out = []
            for fn in folder_names:
                d = img_root / fn
                if d.exists():
                    out.extend([p for p in sorted(d.rglob("*")) if _is_image_file(p)])
            return out

        normal_imgs = gather_files(["Normal", "good", "train/good", "test/good"])
        anomaly_imgs = gather_files(
            ["Anomaly", "bad", "defect", "test/anomaly", "test/bad"]
        )

        if split == "train":
            for p in normal_imgs:
                self.samples.append(
                    {
                        "img_path": str(p),
                        "mask_path": None,
                        "label": 0,
                        "defect_type": "good",
                    }
                )
        elif split == "test":
            for p in normal_imgs:
                self.samples.append(
                    {
                        "img_path": str(p),
                        "mask_path": None,
                        "label": 0,
                        "defect_type": "good",
                    }
                )
            for p in anomaly_imgs:
                mask_path = (
                    _find_mask_for_image(p, [mask_root])
                    if mask_root is not None
                    else None
                )
                self.samples.append(
                    {
                        "img_path": str(p),
                        "mask_path": mask_path,
                        "label": 1,
                        "defect_type": "anomaly",
                    }
                )
        else:
            raise ValueError("split must be 'train' or 'test'")

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No VisA samples found for category={category}, split={split}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = pil_loader(s["img_path"])
        mask = read_mask_or_zeros(s["mask_path"], img.size[::-1])
        x = self.img_tf(img)
        m = self.mask_tf(mask).float() / 255.0
        if m.ndim == 3:
            m = m[:1]
        return {
            "image": x,
            "mask": m,
            "label": torch.tensor(s["label"], dtype=torch.long),
            "img_path": s["img_path"],
            "mask_path": s["mask_path"] if s["mask_path"] is not None else "",
            "defect_type": s["defect_type"],
            "category": self.category,
        }


def make_dataset(
    dataset_name: str, root: str, category: str, split: str, img_size: int = 224
):
    dataset_name = canonical_dataset_name(dataset_name)
    if dataset_name == "mvtec_ad2":
        return MVTecAD2OneClassDataset(
            root=root, category=category, split=split, img_size=img_size
        )
    if dataset_name == "mvtec_loco":
        return MVTecLOCOOneClassDataset(
            root=root, category=category, split=split, img_size=img_size
        )
    if dataset_name == "visa":
        return VisaOneClassDataset(
            root=root, category=category, split=split, img_size=img_size
        )
    raise ValueError(dataset_name)


# =========================
# 7. Corruptions and synthetic anomaly exposure
# =========================


def jpeg_compress_pil(img: Image.Image, quality: int):
    buff = io.BytesIO()
    img.save(buff, format="JPEG", quality=quality)
    buff.seek(0)
    return Image.open(buff).convert("RGB")


def apply_corruption_pil(
    img: Image.Image, corruption: str, severity: int = 1
) -> Image.Image:
    severity = int(severity)
    if corruption == "illumination":
        brightness = {1: 0.85, 2: 0.70, 3: 0.55}[severity]
        contrast = {1: 0.95, 2: 0.85, 3: 0.75}[severity]
        out = ImageEnhance.Brightness(img).enhance(brightness)
        out = ImageEnhance.Contrast(out).enhance(contrast)
        return out
    elif corruption == "blur":
        radius = {1: 1.0, 2: 2.0, 3: 3.0}[severity]
        return img.filter(ImageFilter.GaussianBlur(radius=radius))
    elif corruption == "jpeg":
        quality = {1: 75, 2: 50, 3: 30}[severity]
        return jpeg_compress_pil(img, quality=quality)
    else:
        raise ValueError(corruption)


def augment_tensor_batch(x: torch.Tensor) -> torch.Tensor:
    y = x.clone()
    if random.random() > 0.5:
        y = torch.flip(y, dims=[-1])
    if random.random() > 0.5:
        brightness = random.uniform(0.80, 1.10)
        y = y * brightness
    if random.random() > 0.5:
        y = TF.gaussian_blur(y, kernel_size=5, sigma=[0.1, 1.5])
    return y


def cutpaste_batch(x: torch.Tensor, min_frac: float = 0.10, max_frac: float = 0.30):
    """
    Simple synthetic anomaly generator directly on normalized tensors.
    Returns the modified tensor and a binary synthetic mask.
    """
    B, C, H, W = x.shape
    x_syn = x.clone()
    masks = torch.zeros((B, 1, H, W), device=x.device)
    for i in range(B):
        ph = max(4, int(H * random.uniform(min_frac, max_frac)))
        pw = max(4, int(W * random.uniform(min_frac, max_frac)))
        sy = random.randint(0, max(0, H - ph))
        sx = random.randint(0, max(0, W - pw))
        dy = random.randint(0, max(0, H - ph))
        dx = random.randint(0, max(0, W - pw))
        patch = x_syn[i : i + 1, :, sy : sy + ph, sx : sx + pw].clone()
        if random.random() > 0.5:
            patch = torch.flip(patch, dims=[-1])
        if random.random() > 0.5:
            patch = patch + 0.10 * torch.randn_like(patch)
        alpha = random.uniform(0.7, 1.0)
        x_syn[i : i + 1, :, dy : dy + ph, dx : dx + pw] = (
            alpha * patch
            + (1.0 - alpha) * x_syn[i : i + 1, :, dy : dy + ph, dx : dx + pw]
        )
        masks[i, 0, dy : dy + ph, dx : dx + pw] = 1.0
    return x_syn, masks


# =========================
# 8. Model definitions
# =========================


class DinoV2Teacher(nn.Module):
    def __init__(self, model_name: str = "dinov2_vits14"):
        super().__init__()
        self.model_name = model_name
        self.model = None
        self._init_model()

    def _init_model(self):
        try:
            self.model = torch.hub.load("facebookresearch/dinov2", self.model_name)
            print("Loaded DINOv2 from torch.hub:", self.model_name)
        except Exception as e:
            print("torch.hub DINOv2 load failed:", e)
            if timm is None:
                raise RuntimeError("Neither torch.hub nor timm DINOv2 is available.")
            timm_name = "vit_small_patch14_dinov2.lvd142m"
            self.model = timm.create_model(timm_name, pretrained=True)
            print("Loaded DINOv2 from timm:", timm_name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x):
        feats = self.model.forward_features(x)
        if isinstance(feats, dict):
            if "x_norm_patchtokens" in feats:
                patch_tokens = feats["x_norm_patchtokens"]
            elif "x_prenorm" in feats:
                patch_tokens = feats["x_prenorm"][:, 1:, :]
            else:
                raise KeyError(f"Unexpected DINOv2 feature keys: {list(feats.keys())}")
        elif isinstance(feats, torch.Tensor):
            patch_tokens = feats[:, 1:, :]
        else:
            raise TypeError(type(feats))
        B, N, C = patch_tokens.shape
        S = int(math.sqrt(N))
        fmap = patch_tokens.transpose(1, 2).reshape(B, C, S, S)
        return F.normalize(fmap, dim=1)


class StudentNet(nn.Module):
    def __init__(self, out_channels: int = 384):
        super().__init__()
        backbone = tv_models.mobilenet_v3_small(weights=None)
        self.features = backbone.features
        self.head = nn.Sequential(
            nn.Conv2d(576, 384, kernel_size=1),
            nn.BatchNorm2d(384),
            nn.SiLU(inplace=True),
            nn.Conv2d(384, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x, out_hw: Optional[Tuple[int, int]] = None):
        y = self.features(x)
        y = self.head(y)
        if out_hw is not None:
            y = F.interpolate(y, size=out_hw, mode="bilinear", align_corners=False)
        return F.normalize(y, dim=1)


class CalibrationHead(nn.Module):
    def __init__(self, teacher_channels: int = 384):
        super().__init__()
        in_ch = teacher_channels + 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 128, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, teacher_feats, residual_map):
        if residual_map.ndim == 3:
            residual_map = residual_map.unsqueeze(1)
        x = torch.cat([teacher_feats, residual_map], dim=1)
        return self.net(x)


class RCADLite(nn.Module):
    def __init__(
        self,
        teacher_model: str = "dinov2_vits14",
        teacher_dim: int = 384,
        student_channels: int = 384,
        image_size: int = 224,
    ):
        super().__init__()
        self.teacher_model_name = teacher_model
        self.expected_teacher_dim = teacher_dim
        self.student_channels = student_channels
        self.image_size = image_size

        self.teacher = DinoV2Teacher(teacher_model)
        self.teacher_out_dim = self._infer_teacher_dim()

        assert self.teacher_out_dim == self.expected_teacher_dim, (
            f"Teacher feature dim mismatch for {self.teacher_model_name}: "
            f"config teacher_dim={self.expected_teacher_dim}, "
            f"but actual teacher output dim={self.teacher_out_dim}. "
            f"Please update cfg.teacher_dim or use the matching teacher model."
        )
        assert self.student_channels == self.teacher_out_dim, (
            f"Student/teacher mismatch: student_channels={self.student_channels}, "
            f"teacher_out_dim={self.teacher_out_dim}. "
            f"They must match for residual distillation."
        )

        self.student = StudentNet(out_channels=self.student_channels)
        self.calibrator = CalibrationHead(teacher_channels=self.teacher_out_dim)

    @torch.no_grad()
    def _infer_teacher_dim(self):
        device = next(self.teacher.parameters()).device
        dummy = torch.randn(1, 3, self.image_size, self.image_size, device=device)
        feat = self.teacher(dummy)
        if feat.ndim != 4:
            raise RuntimeError(
                f"Unsupported teacher feature shape: {tuple(feat.shape)}"
            )
        return int(feat.shape[1])

    @torch.no_grad()
    def teacher_features(self, x):
        return self.teacher(x)

    def student_features(self, x, out_hw):
        return self.student(x, out_hw=out_hw)

    def residual_map(self, teacher_feats, student_feats):
        return torch.norm(teacher_feats - student_feats, dim=1, p=2)

    def forward(self, x):
        with torch.no_grad():
            t = self.teacher_features(x)
        s = self.student_features(x, out_hw=t.shape[-2:])
        r = self.residual_map(t, s)
        logits = self.calibrator(t, r.unsqueeze(1))
        return {"teacher": t, "student": s, "residual": r, "logits": logits}


# =========================
# 9. Baselines
# =========================


class MobileNetV3Binary(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = tv_models.mobilenet_v3_small(
            weights=tv_models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        )
        in_features = backbone.classifier[-1].in_features
        backbone.classifier[-1] = nn.Linear(in_features, 2)
        self.model = backbone

    def forward(self, x):
        return self.model(x)


class DinoKNNBaseline:
    def __init__(self, teacher: DinoV2Teacher, bank_cap: int = 50000):
        self.teacher = teacher.eval()
        self.bank_cap = bank_cap
        self.feature_bank = None
        self.nn_index = None

    @torch.no_grad()
    def fit(self, loader: DataLoader, device: str = "cuda"):
        feats_list = []
        for batch in tqdm(loader, desc="Building DINO-KNN bank"):
            x = batch["image"].to(device)
            fmap = self.teacher(x)
            flat = (
                fmap.permute(0, 2, 3, 1)
                .reshape(-1, fmap.shape[1])
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            feats_list.append(flat)
        bank = np.concatenate(feats_list, axis=0)
        if len(bank) > self.bank_cap:
            idx = np.random.choice(len(bank), self.bank_cap, replace=False)
            bank = bank[idx]
        self.feature_bank = bank
        self.nn_index = NearestNeighbors(n_neighbors=1, algorithm="auto").fit(
            self.feature_bank
        )
        return self

    @torch.no_grad()
    def predict_map(self, x: torch.Tensor, device: str = "cuda"):
        fmap = self.teacher(x.to(device))
        B, C, H, W = fmap.shape
        flat = fmap.permute(0, 2, 3, 1).reshape(-1, C).cpu().numpy().astype(np.float32)
        dists, _ = self.nn_index.kneighbors(flat, return_distance=True)
        dist_map = torch.from_numpy(dists.reshape(B, H, W)).float()
        dist_map = F.interpolate(
            dist_map.unsqueeze(1),
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return dist_map.squeeze(1)


# =========================
# 10. Losses, metrics, and runtime helpers
# =========================


def topk_image_score(pixel_map: torch.Tensor, topk_percent: float = 0.01):
    B = pixel_map.shape[0]
    flat = pixel_map.view(B, -1)
    k = max(1, int(flat.shape[1] * topk_percent))
    vals, _ = torch.topk(flat, k=k, dim=1)
    return vals.mean(dim=1)


def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6):
    probs = torch.sigmoid(logits)
    bce = F.binary_cross_entropy(probs, targets)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()
    return bce + dice


def image_auroc(y_true: List[int], y_score: List[float]) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def pixel_auroc(mask_list: List[np.ndarray], pred_list: List[np.ndarray]) -> float:
    if len(mask_list) == 0 or len(pred_list) == 0:
        return float("nan")
    y_true = np.concatenate([m.reshape(-1) for m in mask_list]).astype(np.uint8)
    y_score = np.concatenate([p.reshape(-1) for p in pred_list]).astype(np.float32)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def minmax_map(batch_map: torch.Tensor):
    flat = batch_map.view(batch_map.shape[0], -1)
    lo = flat.min(dim=1).values.view(-1, 1, 1)
    hi = flat.max(dim=1).values.view(-1, 1, 1)
    return (batch_map - lo) / (hi - lo + 1e-8)


def _align_map_to_ref(x, ref):
    if x is None:
        return None

    if not torch.is_tensor(x):
        x = torch.as_tensor(x)

    x = x.to(device=ref.device, dtype=ref.dtype)

    # Accept [H,W], [B,H,W], or [B,1,H,W]
    if x.ndim == 2:
        x = x.unsqueeze(0)
    elif x.ndim == 4 and x.shape[1] == 1:
        x = x.squeeze(1)

    if x.shape[-2:] != ref.shape[-2:]:
        if x.ndim == 3:
            x = F.interpolate(
                x.unsqueeze(1),
                size=ref.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
        elif x.ndim == 4:
            x = F.interpolate(
                x,
                size=ref.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            if x.shape[1] == 1:
                x = x.squeeze(1)

    return x


def combine_score_maps(
    residual_map, calibrator_map=None, bank_map=None, weights=(1.0, 0.3, 0.3)
):
    wr, wc, wb = weights

    residual_map = residual_map.float()
    score = wr * minmax_map(residual_map)

    calibrator_map = _align_map_to_ref(calibrator_map, residual_map)
    bank_map = _align_map_to_ref(bank_map, residual_map)

    if calibrator_map is not None:
        score = score + wc * minmax_map(calibrator_map)

    if bank_map is not None:
        score = score + wb * minmax_map(bank_map)

    return score


def count_parameters(model: nn.Module):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def benchmark_latency_ms(fn, warmup=10, iters=30):
    if DEVICE != "cuda":
        print("Latency benchmark on CPU may be noisy.")
        import time

        for _ in range(warmup):
            _ = fn()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = fn()
        t1 = time.perf_counter()
        return (t1 - t0) * 1000.0 / iters

    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()

    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)

    times = []
    for _ in range(iters):
        starter.record()
        _ = fn()
        ender.record()
        torch.cuda.synchronize()
        times.append(starter.elapsed_time(ender))

    return float(np.mean(times))


# =========================
# 11. Training loops with checkpoint/history export
# =========================


def train_rcad_student(
    model: RCADLite,
    train_loader: DataLoader,
    epochs: int = 10,
    use_consistency: bool = True,
    use_pseudo_anomaly: bool = True,
    run_name: str = "rcad_student",
):
    ckpt_path = Path(cfg.ckpt_dir) / f"{run_name}.pt"
    payload = load_checkpoint_payload(ckpt_path)
    if payload is not None:
        model.student.load_state_dict(payload["state_dict"])
        model.to(DEVICE)
        model.teacher.eval()
        model.student.eval()
        return maybe_load_history_from_payload(payload)

    model.to(DEVICE)
    model.teacher.eval()
    model.student.train()

    opt = torch.optim.AdamW(
        model.student.parameters(), lr=cfg.lr_student, weight_decay=cfg.weight_decay
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(cfg.use_mixed_precision and DEVICE == "cuda")
    )
    history = []

    for epoch in range(epochs):
        epoch_loss, epoch_dist, epoch_cons, epoch_sep = [], [], [], []

        for batch in tqdm(
            train_loader, desc=f"RCAD student {run_name} epoch {epoch + 1}/{epochs}"
        ):
            x = batch["image"].to(DEVICE)
            x_aug = augment_tensor_batch(x)
            x_syn, _ = cutpaste_batch(
                x, cfg.synthetic_patch_min_frac, cfg.synthetic_patch_max_frac
            )

            with torch.no_grad():
                t_clean = model.teacher_features(x)
                t_aug = model.teacher_features(x_aug)
                t_syn = model.teacher_features(x_syn)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", enabled=(cfg.use_mixed_precision and DEVICE == "cuda")
            ):
                s_clean = model.student_features(x, out_hw=t_clean.shape[-2:])
                s_aug = model.student_features(x_aug, out_hw=t_aug.shape[-2:])
                s_syn = model.student_features(x_syn, out_hw=t_syn.shape[-2:])

                r_clean = model.residual_map(t_clean, s_clean)
                r_aug = model.residual_map(t_aug, s_aug)
                r_syn = model.residual_map(t_syn, s_syn)

                loss_dist = F.l1_loss(s_clean, t_clean)
                loss_cons = (
                    F.l1_loss(r_clean, r_aug) if use_consistency else 0.0 * loss_dist
                )
                loss_sep = (
                    F.relu(cfg.synthetic_margin + r_clean.mean() - r_syn.mean())
                    if use_pseudo_anomaly
                    else 0.0 * loss_dist
                )
                loss = (
                    loss_dist
                    + cfg.consistency_weight * loss_cons
                    + cfg.pseudo_anomaly_weight * loss_sep
                )

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            epoch_loss.append(float(loss.item()))
            epoch_dist.append(float(loss_dist.item()))
            epoch_cons.append(
                float(loss_cons.item())
                if torch.is_tensor(loss_cons)
                else float(loss_cons)
            )
            epoch_sep.append(
                float(loss_sep.item()) if torch.is_tensor(loss_sep) else float(loss_sep)
            )

        row = {
            "epoch": epoch + 1,
            "loss": np.mean(epoch_loss),
            "loss_dist": np.mean(epoch_dist),
            "loss_cons": np.mean(epoch_cons),
            "loss_sep": np.mean(epoch_sep),
        }
        history.append(row)
        print(row)

    save_checkpoint(
        model.student, Path(cfg.ckpt_dir) / f"{run_name}.pt", extra={"history": history}
    )
    save_history(history, run_name)
    return history


def train_rcad_calibrator(
    model: RCADLite,
    support_loader: DataLoader,
    normal_loader: DataLoader,
    steps: int = 300,
    run_name: str = "rcad_calibrator",
):
    ckpt_path = Path(cfg.ckpt_dir) / f"{run_name}.pt"
    payload = load_checkpoint_payload(ckpt_path)
    if payload is not None:
        model.calibrator.load_state_dict(payload["state_dict"])
        model.to(DEVICE)
        model.student.eval()
        model.calibrator.eval()
        return maybe_load_history_from_payload(payload)

    model.to(DEVICE)
    model.student.eval()
    model.calibrator.train()
    opt = torch.optim.AdamW(
        model.calibrator.parameters(),
        lr=cfg.lr_calibrator,
        weight_decay=cfg.weight_decay,
    )

    support_iter = iter(support_loader)
    normal_iter = iter(normal_loader)
    history = []

    for step in tqdm(range(steps), desc=f"Calibrator {run_name}"):
        try:
            sb = next(support_iter)
        except StopIteration:
            support_iter = iter(support_loader)
            sb = next(support_iter)

        try:
            nb = next(normal_iter)
        except StopIteration:
            normal_iter = iter(normal_loader)
            nb = next(normal_iter)

        x_sup = sb["image"].to(DEVICE)
        y_sup = sb["mask"].to(DEVICE)
        x_norm = nb["image"].to(DEVICE)
        y_norm = torch.zeros(
            (x_norm.shape[0], 1, cfg.image_size, cfg.image_size), device=DEVICE
        )

        x = torch.cat([x_sup, x_norm], dim=0)
        y = torch.cat([y_sup, y_norm], dim=0)

        with torch.no_grad():
            t = model.teacher_features(x)
            s = model.student_features(x, out_hw=t.shape[-2:])
            r = model.residual_map(t, s).unsqueeze(1)

        logits = model.calibrator(t, r)
        logits = F.interpolate(
            logits,
            size=(cfg.image_size, cfg.image_size),
            mode="bilinear",
            align_corners=False,
        )
        loss = bce_dice_loss(logits, y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if (step + 1) % 25 == 0 or step == 0:
            row = {"step": step + 1, "loss": float(loss.item())}
            history.append(row)
            print(row)

    save_checkpoint(
        model.calibrator,
        Path(cfg.ckpt_dir) / f"{run_name}.pt",
        extra={"history": history},
    )
    save_history(history, run_name)
    return history


def train_supervised_classifier(
    model: nn.Module, loader: DataLoader, epochs: int = 10, run_name: str = "supervised"
):
    ckpt_path = Path(cfg.ckpt_dir) / f"{run_name}.pt"
    payload = load_checkpoint_payload(ckpt_path)
    if payload is not None:
        model.load_state_dict(payload["state_dict"])
        model.to(DEVICE)
        model.eval()
        return maybe_load_history_from_payload(payload)

    model.to(DEVICE)
    model.train()
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr_supervised, weight_decay=cfg.weight_decay
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(cfg.use_mixed_precision and DEVICE == "cuda")
    )
    history = []

    for epoch in range(epochs):
        losses, accs = [], []
        for batch in tqdm(
            loader, desc=f"Supervised {run_name} epoch {epoch + 1}/{epochs}"
        ):
            x = batch["image"].to(DEVICE)
            y = batch["label"].to(DEVICE)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda", enabled=(cfg.use_mixed_precision and DEVICE == "cuda")
            ):
                logits = model(x)
                loss = F.cross_entropy(logits, y)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            pred = logits.argmax(dim=1)
            acc = (pred == y).float().mean().item()
            losses.append(float(loss.item()))
            accs.append(float(acc))

        row = {"epoch": epoch + 1, "loss": np.mean(losses), "train_acc": np.mean(accs)}
        history.append(row)
        print(row)

    save_checkpoint(
        model, Path(cfg.ckpt_dir) / f"{run_name}.pt", extra={"history": history}
    )
    save_history(history, run_name)
    return history


# =========================
# 12. Evaluation functions
# =========================


def corrupt_batch_from_paths(batch, corruption: Optional[str], severity: int):
    if corruption is None:
        return batch["image"]
    x_cor_list = []
    for p in batch["img_path"]:
        img = pil_loader(p)
        img = T.Resize((cfg.image_size, cfg.image_size))(img)
        img = apply_corruption_pil(img, corruption, severity)
        xt = T.ToTensor()(img)
        xt = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)(xt)
        x_cor_list.append(xt)
    return torch.stack(x_cor_list, dim=0)


@torch.no_grad()
def evaluate_rcad(
    model: RCADLite,
    loader: DataLoader,
    knn: Optional[DinoKNNBaseline] = None,
    use_calibrator: bool = True,
    use_knn_fusion: bool = True,
    corruption: Optional[str] = None,
    severity: int = 1,
):
    model.to(DEVICE)
    model.eval()

    y_true_img, y_score_img = [], []
    masks, preds = [], []

    for batch in tqdm(loader, desc=f"Evaluating RCAD ({corruption or 'clean'})"):
        x = corrupt_batch_from_paths(batch, corruption, severity).to(DEVICE)
        out = model(x)

        logits = F.interpolate(
            out["logits"], size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        calib = torch.sigmoid(logits).squeeze(1) if use_calibrator else None
        resid = F.interpolate(
            out["residual"].unsqueeze(1),
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

        # make sure optional maps match residual device/shape
        if calib is not None:
            calib = _align_map_to_ref(calib, resid)

        bank_map = (
            knn.predict_map(x, device=DEVICE)
            if (knn is not None and use_knn_fusion)
            else None
        )
        if bank_map is not None:
            bank_map = _align_map_to_ref(bank_map, resid)

        score_map = combine_score_maps(
            resid,
            calibrator_map=calib,
            bank_map=bank_map,
            weights=cfg.rcad_fusion_weights,
        )
        img_score = topk_image_score(score_map, topk_percent=cfg.topk_percent)

        y_true_img.extend(batch["label"].cpu().numpy().tolist())
        y_score_img.extend(img_score.detach().cpu().numpy().tolist())

        score_np = score_map.detach().cpu().numpy()
        mask_np = batch["mask"].squeeze(1).cpu().numpy()
        for m, p in zip(mask_np, score_np):
            masks.append(m)
            preds.append(p)

    return {
        "image_auroc": image_auroc(y_true_img, y_score_img),
        "pixel_auroc": pixel_auroc(masks, preds),
        "y_true_img": y_true_img,
        "y_score_img": y_score_img,
        "mask_list": masks,
        "pred_list": preds,
    }


@torch.no_grad()
def evaluate_dino_knn(
    knn: DinoKNNBaseline,
    loader: DataLoader,
    corruption: Optional[str] = None,
    severity: int = 1,
):
    y_true_img, y_score_img = [], []
    masks, preds = [], []

    for batch in tqdm(loader, desc=f"Evaluating DINO-KNN ({corruption or 'clean'})"):
        x = corrupt_batch_from_paths(batch, corruption, severity).to(DEVICE)
        score_map = knn.predict_map(x, device=DEVICE)
        img_score = topk_image_score(score_map, topk_percent=cfg.topk_percent)

        y_true_img.extend(batch["label"].cpu().numpy().tolist())
        y_score_img.extend(img_score.detach().cpu().numpy().tolist())

        score_np = score_map.detach().cpu().numpy()
        mask_np = batch["mask"].squeeze(1).cpu().numpy()
        for m, p in zip(mask_np, score_np):
            masks.append(m)
            preds.append(p)

    return {
        "image_auroc": image_auroc(y_true_img, y_score_img),
        "pixel_auroc": pixel_auroc(masks, preds),
        "y_true_img": y_true_img,
        "y_score_img": y_score_img,
        "mask_list": masks,
        "pred_list": preds,
    }


@torch.no_grad()
def evaluate_supervised(
    model: nn.Module,
    loader: DataLoader,
    corruption: Optional[str] = None,
    severity: int = 1,
):
    model.to(DEVICE)
    model.eval()
    y_true_img, y_score_img = [], []

    for batch in tqdm(loader, desc=f"Evaluating supervised ({corruption or 'clean'})"):
        x = corrupt_batch_from_paths(batch, corruption, severity).to(DEVICE)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[:, 1]
        y_true_img.extend(batch["label"].cpu().numpy().tolist())
        y_score_img.extend(probs.detach().cpu().numpy().tolist())

    return {
        "image_auroc": image_auroc(y_true_img, y_score_img),
        "pixel_auroc": np.nan,
        "y_true_img": y_true_img,
        "y_score_img": y_score_img,
    }


# =========================
# 13. Visualization and table export
# =========================


def denorm_image(x: torch.Tensor):
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    x = x.detach().cpu() * std + mean
    return x.clamp(0, 1)


def overlay_heatmap(
    img_tensor: torch.Tensor, score_map: np.ndarray, alpha: float = 0.45
):
    img = denorm_image(img_tensor).permute(1, 2, 0).numpy()
    score = score_map.astype(np.float32)
    score = (score - score.min()) / (score.max() - score.min() + 1e-8)
    cmap = plt.get_cmap("jet")
    heat = cmap(score)[..., :3]
    overlay = (1 - alpha) * img + alpha * heat
    return overlay.clip(0, 1)


def save_qualitative_heatmaps(
    batch, score_maps: List[np.ndarray], out_path: str, max_items: int = 6
):
    n = min(len(score_maps), max_items)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.2 * n))
    if n == 1:
        axes = np.expand_dims(axes, 0)
    for i in range(n):
        img = batch["image"][i]
        mask = batch["mask"][i, 0].cpu().numpy()
        score = score_maps[i]
        ov = overlay_heatmap(img, score)

        axes[i, 0].imshow(denorm_image(img).permute(1, 2, 0))
        axes[i, 0].set_title("Input")
        axes[i, 1].imshow(ov)
        axes[i, 1].set_title("Anomaly heatmap")
        axes[i, 2].imshow(mask, cmap="gray")
        axes[i, 2].set_title("Ground-truth mask")
        for j in range(3):
            axes[i, j].axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print("Saved:", out_path)


def save_results_table(df: pd.DataFrame, name: str):
    csv_path = Path(cfg.artifact_dir) / f"{name}.csv"
    tex_path = Path(cfg.artifact_dir) / f"{name}.tex"
    df.to_csv(csv_path, index=False)
    df.to_latex(tex_path, index=False, float_format="%.4f")
    print("Saved:", csv_path)
    print("Saved:", tex_path)


def plot_label_efficiency_curve(df_curve: pd.DataFrame, out_path: str):
    plt.figure(figsize=(6.4, 4.5))
    for method in df_curve["method"].unique():
        sub = df_curve[df_curve["method"] == method].sort_values("shots")
        plt.plot(sub["shots"], sub["image_auroc"], marker="o", label=method)
    plt.xlabel("Anomalous support images per category")
    plt.ylabel("Image AUROC")
    plt.title("Few-label learning curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()
    print("Saved:", out_path)


def plot_history(
    history_df: pd.DataFrame, x_key: str, y_keys: List[str], out_path: str, title: str
):
    plt.figure(figsize=(6.4, 4.5))
    for yk in y_keys:
        if yk in history_df.columns:
            plt.plot(history_df[x_key], history_df[yk], marker="o", label=yk)
    plt.xlabel(x_key)
    plt.ylabel("value")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()
    print("Saved:", out_path)


# =========================
# Support/eval split helpers
# Add this BEFORE "14. Core experiment runners"
# =========================


class IndexSubset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]


def _item_label_to_int(item):
    """
    Robustly convert dataset item label to python int.
    Expected item format:
      {"label": torch.tensor(...), ...}
    """
    label = item["label"]
    if isinstance(label, torch.Tensor):
        return int(label.detach().cpu().item())
    return int(label)


def split_support_and_eval(test_ds, support_shots: int = 4, seed: int = 42):
    """
    Split the test dataset into:
      - support_ds: a few labeled anomalous samples used for calibration / few-label adaptation
      - eval_ds: the remaining test samples for evaluation

    Strategy:
      - support samples are drawn ONLY from anomalous examples (label == 1)
      - if support_shots == 0, support_ds is empty and eval_ds == full test_ds
      - all non-selected samples remain in eval_ds
    """
    n = len(test_ds)
    all_indices = list(range(n))

    anomaly_indices = []
    normal_indices = []

    for i in all_indices:
        y = _item_label_to_int(test_ds[i])
        if y == 1:
            anomaly_indices.append(i)
        else:
            normal_indices.append(i)

    rng = np.random.default_rng(seed)

    if support_shots <= 0 or len(anomaly_indices) == 0:
        support_indices = []
    else:
        k = min(int(support_shots), len(anomaly_indices))
        support_indices = rng.choice(anomaly_indices, size=k, replace=False).tolist()

    support_set = set(support_indices)
    eval_indices = [i for i in all_indices if i not in support_set]

    support_ds = IndexSubset(test_ds, support_indices)
    eval_ds = IndexSubset(test_ds, eval_indices)

    print(
        f"split_support_and_eval -> total={n}, "
        f"normal={len(normal_indices)}, anomaly={len(anomaly_indices)}, "
        f"support={len(support_indices)}, eval={len(eval_indices)}"
    )

    return support_ds, eval_ds, support_indices, eval_indices


def build_supervised_train_dataset(train_ds, support_ds, max_normal=300, seed=42):
    """
    Build a few-label supervised training set by combining:
      - normal training images from train_ds
      - labeled anomalous support samples from support_ds

    Assumptions:
      - train_ds contains only normal samples for the category
      - support_ds contains a small number of anomalous samples sampled from test

    Returns:
      - normal subset only, if support_ds is empty
      - otherwise ConcatDataset([normal_subset, support_ds])
    """
    n_train = len(train_ds)

    if max_normal is None or max_normal <= 0 or max_normal >= n_train:
        normal_indices = list(range(n_train))
    else:
        rng = np.random.default_rng(seed)
        normal_indices = rng.choice(
            np.arange(n_train), size=int(max_normal), replace=False
        ).tolist()

    normal_subset = IndexSubset(train_ds, normal_indices)

    if support_ds is None or len(support_ds) == 0:
        mixed_ds = normal_subset
        n_support = 0
    else:
        mixed_ds = ConcatDataset([normal_subset, support_ds])
        n_support = len(support_ds)

    print(
        f"build_supervised_train_dataset -> "
        f"normal_used={len(normal_subset)}, support_anomaly={n_support}, total={len(mixed_ds)}"
    )

    return mixed_ds


def build_pooled_train_dataset(
    dataset_name: str, root: str, categories, img_size: int = 224
):
    """
    Build one pooled normal-training dataset by concatenating the train split
    from multiple source categories.

    Used for:
      - cross-category generalization
      - source-to-target transfer

    Assumes each category train split is the normal/defect-free training set.
    """
    pooled_parts = []
    used_categories = []

    for category in categories:
        ds = make_dataset(
            dataset_name=dataset_name,
            root=root,
            category=category,
            split="train",
            img_size=img_size,
        )
        if len(ds) > 0:
            pooled_parts.append(ds)
            used_categories.append(category)

    if len(pooled_parts) == 0:
        raise ValueError(
            f"No training data found for dataset={dataset_name}, categories={list(categories)}"
        )

    pooled_ds = (
        pooled_parts[0] if len(pooled_parts) == 1 else ConcatDataset(pooled_parts)
    )

    print(
        f"build_pooled_train_dataset -> dataset={dataset_name}, "
        f"categories={used_categories}, total={len(pooled_ds)}"
    )

    return pooled_ds


# =========================
# 14. Core experiment runners
# =========================


def make_loader(
    dataset, shuffle=False, batch_size=None, drop_last=False, num_workers=None
):
    bs = cfg.batch_size if batch_size is None else batch_size
    nw = cfg.num_workers if num_workers is None else num_workers

    n = len(dataset)
    if n == 0:
        shuffle = False
        drop_last = False
        bs = 1
    else:
        shuffle = bool(shuffle)
        drop_last = bool(drop_last) and (n >= bs)

    return DataLoader(
        dataset,
        batch_size=bs,
        shuffle=shuffle,
        num_workers=nw,
        pin_memory=(cfg.pin_memory and DEVICE == "cuda"),
        persistent_workers=(cfg.persistent_workers and nw > 0),
        drop_last=drop_last,
    )


def run_single_category_experiment(
    dataset_name: str,
    root: str,
    category: str,
    shots: int = 4,
    seed: int = 42,
    save_qualitative: bool = True,
):
    set_seed(seed)

    train_ds = make_dataset(
        dataset_name,
        root=root,
        category=category,
        split="train",
        img_size=cfg.image_size,
    )
    test_ds = make_dataset(
        dataset_name,
        root=root,
        category=category,
        split="test",
        img_size=cfg.image_size,
    )
    support_ds, eval_ds, support_indices, eval_indices = split_support_and_eval(
        test_ds, support_shots=shots, seed=seed
    )
    sup_train_ds = build_supervised_train_dataset(
        train_ds,
        support_ds,
        max_normal=min(len(train_ds), 300),
        seed=seed,
    )

    train_loader = make_loader(
        train_ds, shuffle=True, batch_size=cfg.train_batch_size_student
    )
    support_bs = min(4, max(1, len(support_ds))) if len(support_ds) > 0 else 1
    support_loader = make_loader(
        support_ds, shuffle=(len(support_ds) > 0), batch_size=support_bs
    )
    eval_loader = make_loader(eval_ds, shuffle=False, batch_size=cfg.eval_batch_size)
    sup_loader = make_loader(
        sup_train_ds, shuffle=True, batch_size=cfg.train_batch_size_sup
    )

    # Proposed method
    run_name_prefix = f"{dataset_name}_{category}_k{shots}_seed{seed}"
    rcad = RCADLite(
        teacher_model=cfg.teacher_model,
        teacher_dim=cfg.teacher_dim,
        student_channels=cfg.student_dim,
        image_size=cfg.image_size,
    )
    student_hist = train_rcad_student(
        rcad,
        train_loader,
        epochs=cfg.num_train_epochs_student,
        use_consistency=True,
        use_pseudo_anomaly=True,
        run_name=f"{run_name_prefix}_rcad_student",
    )

    if shots > 0 and len(support_ds) > 0:
        normal_for_calib = IndexSubset(train_ds, list(range(min(128, len(train_ds)))))
        normal_loader = make_loader(
            normal_for_calib, shuffle=True, batch_size=cfg.eval_batch_size
        )
        calib_hist = train_rcad_calibrator(
            rcad,
            support_loader,
            normal_loader,
            steps=cfg.num_train_steps_calibrator,
            run_name=f"{run_name_prefix}_rcad_calibrator",
        )
    else:
        calib_hist = []

    # Self-supervised baseline
    knn_loader = make_loader(train_ds, shuffle=False, batch_size=cfg.knn_batch_size)
    knn = DinoKNNBaseline(rcad.teacher, bank_cap=cfg.knn_bank_cap).fit(
        knn_loader, device=DEVICE
    )

    # Supervised baseline
    sup = MobileNetV3Binary()
    sup_hist = []
    if shots > 0:
        sup_hist = train_supervised_classifier(
            sup,
            sup_loader,
            epochs=cfg.num_train_epochs_sup,
            run_name=f"{run_name_prefix}_supervised",
        )
        sup_clean = evaluate_supervised(sup, eval_loader)
    else:
        sup_clean = {"image_auroc": np.nan, "pixel_auroc": np.nan}

    knn_clean = evaluate_dino_knn(knn, eval_loader)
    rcad_clean = evaluate_rcad(
        rcad, eval_loader, knn=knn, use_calibrator=(shots > 0), use_knn_fusion=True
    )

    rows = [
        {
            "dataset": dataset_name,
            "category": category,
            "shots": shots,
            "seed": seed,
            "method": "MobileNetV3-Sup",
            "image_auroc": sup_clean["image_auroc"],
            "pixel_auroc": sup_clean["pixel_auroc"],
        },
        {
            "dataset": dataset_name,
            "category": category,
            "shots": shots,
            "seed": seed,
            "method": "DINO-KNN",
            "image_auroc": knn_clean["image_auroc"],
            "pixel_auroc": knn_clean["pixel_auroc"],
        },
        {
            "dataset": dataset_name,
            "category": category,
            "shots": shots,
            "seed": seed,
            "method": "RCAD-Lite-v2",
            "image_auroc": rcad_clean["image_auroc"],
            "pixel_auroc": rcad_clean["pixel_auroc"],
        },
    ]

    rob_rows = []
    for corruption in ["illumination", "blur", "jpeg"]:
        for sev in cfg.corruption_severities:
            dk = evaluate_dino_knn(
                knn, eval_loader, corruption=corruption, severity=sev
            )
            rc = evaluate_rcad(
                rcad,
                eval_loader,
                knn=knn,
                use_calibrator=(shots > 0),
                use_knn_fusion=True,
                corruption=corruption,
                severity=sev,
            )
            rob_rows.append(
                {
                    "dataset": dataset_name,
                    "category": category,
                    "shots": shots,
                    "seed": seed,
                    "method": "DINO-KNN",
                    "corruption": corruption,
                    "severity": sev,
                    "image_auroc": dk["image_auroc"],
                    "pixel_auroc": dk["pixel_auroc"],
                }
            )
            rob_rows.append(
                {
                    "dataset": dataset_name,
                    "category": category,
                    "shots": shots,
                    "seed": seed,
                    "method": "RCAD-Lite-v2",
                    "corruption": corruption,
                    "severity": sev,
                    "image_auroc": rc["image_auroc"],
                    "pixel_auroc": rc["pixel_auroc"],
                }
            )
            if shots > 0:
                sc = evaluate_supervised(
                    sup, eval_loader, corruption=corruption, severity=sev
                )
                rob_rows.append(
                    {
                        "dataset": dataset_name,
                        "category": category,
                        "shots": shots,
                        "seed": seed,
                        "method": "MobileNetV3-Sup",
                        "corruption": corruption,
                        "severity": sev,
                        "image_auroc": sc["image_auroc"],
                        "pixel_auroc": np.nan,
                    }
                )

    # ----- efficiency benchmarking -----
    dummy = torch.randn(1, 3, cfg.image_size, cfg.image_size, device=DEVICE)

    sup = sup.to(DEVICE).eval()
    rcad = rcad.to(DEVICE).eval()

    def sup_fn():
        with torch.no_grad():
            _ = sup(dummy)

    def dino_knn_fn():
        with torch.no_grad():
            _ = knn.predict_map(dummy, device=DEVICE)

    def rcad_fn():
        with torch.no_grad():
            out = rcad(dummy)
            resid = F.interpolate(
                out["residual"].unsqueeze(1),
                size=dummy.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
            _ = resid.mean()

    eff_rows = [
        {
            "dataset": dataset_name,
            "category": category,
            "shots": shots,
            "seed": seed,
            "method": "MobileNetV3-Sup",
            "trainable_params_m": count_parameters(sup) / 1e6,
            "latency_ms": benchmark_latency_ms(sup_fn),
        },
        {
            "dataset": dataset_name,
            "category": category,
            "shots": shots,
            "seed": seed,
            "method": "DINO-KNN",
            "trainable_params_m": 0.0,
            "latency_ms": benchmark_latency_ms(dino_knn_fn),
        },
        {
            "dataset": dataset_name,
            "category": category,
            "shots": shots,
            "seed": seed,
            "method": "RCAD-Lite-v2",
            "trainable_params_m": (
                count_parameters(rcad.student)
                + (
                    count_parameters(rcad.calibrator)
                    if rcad.calibrator is not None
                    else 0
                )
            )
            / 1e6,
            "latency_ms": benchmark_latency_ms(rcad_fn),
        },
    ]

    if save_qualitative:
        first_batch = next(iter(eval_loader))
        xb = first_batch["image"].to(DEVICE)
        out = rcad(xb)
        logits = F.interpolate(
            out["logits"], size=xb.shape[-2:], mode="bilinear", align_corners=False
        )
        calib = torch.sigmoid(logits).squeeze(1) if shots > 0 else None
        resid = F.interpolate(
            out["residual"].unsqueeze(1),
            size=xb.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        bank_map = knn.predict_map(xb, device=DEVICE)
        score = (
            combine_score_maps(
                resid,
                calibrator_map=calib,
                bank_map=bank_map,
                weights=cfg.rcad_fusion_weights,
            )
            .detach()
            .cpu()
            .numpy()
        )
        qual_path = (
            Path(cfg.artifact_dir) / f"qual_{dataset_name}_{category}_k{shots}.png"
        )
        save_qualitative_heatmaps(
            first_batch, list(score), str(qual_path), max_items=min(6, len(score))
        )

    if len(student_hist) > 0:
        plot_history(
            pd.DataFrame(student_hist),
            "epoch",
            ["loss", "loss_dist", "loss_cons", "loss_sep"],
            str(Path(cfg.artifact_dir) / f"history_{run_name_prefix}_student.png"),
            f"RCAD student training — {category}",
        )
    if len(calib_hist) > 0:
        plot_history(
            pd.DataFrame(calib_hist),
            "step",
            ["loss"],
            str(Path(cfg.artifact_dir) / f"history_{run_name_prefix}_calibrator.png"),
            f"RCAD calibrator training — {category}",
        )
    if len(sup_hist) > 0:
        plot_history(
            pd.DataFrame(sup_hist),
            "epoch",
            ["loss", "train_acc"],
            str(Path(cfg.artifact_dir) / f"history_{run_name_prefix}_supervised.png"),
            f"Supervised training — {category}",
        )

    try:
        del train_loader, test_ds, support_loader, eval_loader, sup_loader, knn_loader
    except Exception:
        pass

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return pd.DataFrame(rows), pd.DataFrame(rob_rows), pd.DataFrame(eff_rows)


# =========================
# 15. Ablation runner
# =========================


def run_ablation_for_category(
    dataset_name: str, root: str, category: str, shots: int = 4, seed: int = 42
):
    set_seed(seed)

    train_ds = make_dataset(
        dataset_name,
        root=root,
        category=category,
        split="train",
        img_size=cfg.image_size,
    )
    test_ds = make_dataset(
        dataset_name,
        root=root,
        category=category,
        split="test",
        img_size=cfg.image_size,
    )
    support_ds, eval_ds, _, _ = split_support_and_eval(
        test_ds, support_shots=shots, seed=seed
    )

    train_loader = make_loader(
        train_ds, shuffle=True, batch_size=cfg.train_batch_size_student
    )
    eval_loader = make_loader(eval_ds, shuffle=False, batch_size=cfg.eval_batch_size)
    support_loader = (
        make_loader(
            support_ds,
            shuffle=(len(support_ds) > 0),
            batch_size=min(4, max(1, len(support_ds))),
        )
        if len(support_ds) > 0
        else None
    )
    normal_for_calib = IndexSubset(train_ds, list(range(min(128, len(train_ds)))))
    normal_loader = make_loader(
        normal_for_calib, shuffle=True, batch_size=cfg.eval_batch_size
    )

    variants = [
        {
            "name": "full",
            "use_consistency": True,
            "use_pseudo": True,
            "use_calibrator": True,
            "use_knn_fusion": True,
        },
        {
            "name": "w/o_pseudo",
            "use_consistency": True,
            "use_pseudo": False,
            "use_calibrator": True,
            "use_knn_fusion": True,
        },
        {
            "name": "w/o_consistency",
            "use_consistency": False,
            "use_pseudo": True,
            "use_calibrator": True,
            "use_knn_fusion": True,
        },
        {
            "name": "w/o_calibrator",
            "use_consistency": True,
            "use_pseudo": True,
            "use_calibrator": False,
            "use_knn_fusion": True,
        },
        {
            "name": "w/o_bank_fusion",
            "use_consistency": True,
            "use_pseudo": True,
            "use_calibrator": True,
            "use_knn_fusion": False,
        },
    ]

    rows = []
    for v in variants:
        print("Running ablation:", v)
        model = RCADLite(
            teacher_model=cfg.teacher_model,
            teacher_dim=cfg.teacher_dim,
            student_channels=cfg.student_dim,
            image_size=cfg.image_size,
        )
        run_name = f"ablation_{dataset_name}_{category}_{v['name']}_k{shots}_seed{seed}"
        _ = train_rcad_student(
            model,
            train_loader,
            epochs=cfg.num_train_epochs_student,
            use_consistency=v["use_consistency"],
            use_pseudo_anomaly=v["use_pseudo"],
            run_name=run_name + "_student",
        )
        if (
            v["use_calibrator"]
            and shots > 0
            and support_loader is not None
            and len(support_ds) > 0
        ):
            _ = train_rcad_calibrator(
                model,
                support_loader,
                normal_loader,
                steps=cfg.num_train_steps_calibrator,
                run_name=run_name + "_calibrator",
            )

        knn_loader = make_loader(train_ds, shuffle=False, batch_size=cfg.knn_batch_size)
        knn = DinoKNNBaseline(model.teacher, bank_cap=cfg.knn_bank_cap).fit(
            knn_loader, device=DEVICE
        )
        out = evaluate_rcad(
            model,
            eval_loader,
            knn=knn,
            use_calibrator=(v["use_calibrator"] and shots > 0),
            use_knn_fusion=v["use_knn_fusion"],
            corruption=None,
            severity=1,
        )
        rows.append(
            {
                "dataset": dataset_name,
                "category": category,
                "shots": shots,
                "seed": seed,
                "variant": v["name"],
                "image_auroc": out["image_auroc"],
                "pixel_auroc": out["pixel_auroc"],
            }
        )

    return pd.DataFrame(rows)


# =========================
# 16. Multi-category, stability, and transfer runners
# =========================


def run_experiment_suite(
    dataset_name: str, categories: List[str], shots_list: List[int], seed: int = 42
):
    dataset_name = canonical_dataset_name(dataset_name)
    all_main, all_rob, all_eff = [], [], []
    root = str(ensure_dataset_layout(dataset_name))

    for category in categories:
        for shots in shots_list:
            print(
                f"\n===== {dataset_name} / {category} / K={shots} / seed={seed} ====="
            )
            main_df, rob_df, eff_df = run_single_category_experiment(
                dataset_name, root, category, shots=shots, seed=seed
            )
            all_main.append(main_df)
            all_rob.append(rob_df)
            all_eff.append(eff_df)

            if cfg.save_partial_tables_every_category:
                save_results_table(
                    pd.concat(all_main, ignore_index=True),
                    f"{dataset_name}_main_partial_seed{seed}",
                )
                save_results_table(
                    pd.concat(all_rob, ignore_index=True),
                    f"{dataset_name}_robustness_partial_seed{seed}",
                )
                save_results_table(
                    pd.concat(all_eff, ignore_index=True),
                    f"{dataset_name}_efficiency_partial_seed{seed}",
                )

    main_df = pd.concat(all_main, ignore_index=True)
    rob_df = pd.concat(all_rob, ignore_index=True)
    eff_df = pd.concat(all_eff, ignore_index=True)
    save_results_table(main_df, f"{dataset_name}_main_results_seed{seed}")
    save_results_table(rob_df, f"{dataset_name}_robustness_results_seed{seed}")
    save_results_table(eff_df, f"{dataset_name}_efficiency_results_seed{seed}")
    return main_df, rob_df, eff_df


def run_ablation_suite(
    dataset_name: str, categories: List[str], shots: int = 4, seed: int = 42
):
    dataset_name = canonical_dataset_name(dataset_name)
    root = str(ensure_dataset_layout(dataset_name))
    dfs = []
    for category in categories:
        print(
            f"\n===== Ablation / {dataset_name} / {category} / K={shots} / seed={seed} ====="
        )
        dfs.append(
            run_ablation_for_category(
                dataset_name, root, category, shots=shots, seed=seed
            )
        )
    ablation_df = pd.concat(dfs, ignore_index=True)
    save_results_table(ablation_df, f"{dataset_name}_ablation_results_seed{seed}")
    return ablation_df


def run_seed_sweep(
    dataset_name: str,
    categories: List[str],
    shots: int = 4,
    seeds: List[int] = [42, 123, 777],
):
    dfs = []
    for seed in seeds:
        main_df, _, _ = run_experiment_suite(
            dataset_name=dataset_name,
            categories=categories,
            shots_list=[shots],
            seed=seed,
        )
        dfs.append(main_df)
    out = pd.concat(dfs, ignore_index=True)
    save_results_table(
        out, f"{canonical_dataset_name(dataset_name)}_seed_sweep_k{shots}"
    )
    return out


def run_cross_category_generalization(
    dataset_name: str,
    source_categories: List[str],
    target_categories: List[str],
    shots: int = 0,
    seed: int = 42,
):
    dataset_name = canonical_dataset_name(dataset_name)
    set_seed(seed)
    root = str(ensure_dataset_layout(dataset_name))

    pooled_train_ds = build_pooled_train_dataset(
        dataset_name, root=root, categories=source_categories, img_size=cfg.image_size
    )
    pooled_loader = make_loader(
        pooled_train_ds, shuffle=True, batch_size=cfg.train_batch_size_student
    )

    model = RCADLite(
        teacher_model=cfg.teacher_model,
        teacher_dim=cfg.teacher_dim,
        student_channels=cfg.student_dim,
        image_size=cfg.image_size,
    )
    _ = train_rcad_student(
        model,
        pooled_loader,
        epochs=cfg.num_train_epochs_student,
        use_consistency=True,
        use_pseudo_anomaly=True,
        run_name=f"crosscat_{dataset_name}_pooled_student_seed{seed}",
    )
    knn_loader = make_loader(
        pooled_train_ds, shuffle=False, batch_size=cfg.knn_batch_size
    )
    knn = DinoKNNBaseline(model.teacher, bank_cap=cfg.knn_bank_cap).fit(
        knn_loader, device=DEVICE
    )

    rows = []
    for category in target_categories:
        test_ds = make_dataset(
            dataset_name,
            root=root,
            category=category,
            split="test",
            img_size=cfg.image_size,
        )
        support_ds, eval_ds, _, _ = split_support_and_eval(
            test_ds, support_shots=shots, seed=seed
        )
        eval_loader = make_loader(
            eval_ds, shuffle=False, batch_size=cfg.eval_batch_size
        )

        if shots > 0 and len(support_ds) > 0:
            normal_ref_ds = make_dataset(
                dataset_name,
                root=root,
                category=category,
                split="train",
                img_size=cfg.image_size,
            )
            normal_loader = make_loader(
                IndexSubset(normal_ref_ds, list(range(min(128, len(normal_ref_ds))))),
                shuffle=True,
                batch_size=cfg.eval_batch_size,
            )
            support_loader = make_loader(
                support_ds, shuffle=True, batch_size=min(4, max(1, len(support_ds)))
            )
            _ = train_rcad_calibrator(
                model,
                support_loader,
                normal_loader,
                steps=cfg.num_train_steps_calibrator,
                run_name=f"crosscat_{dataset_name}_{category}_calibrator_seed{seed}",
            )

        rc = evaluate_rcad(
            model, eval_loader, knn=knn, use_calibrator=(shots > 0), use_knn_fusion=True
        )
        dk = evaluate_dino_knn(knn, eval_loader)
        rows.append(
            {
                "dataset": dataset_name,
                "target_category": category,
                "shots": shots,
                "seed": seed,
                "method": "DINO-KNN",
                "image_auroc": dk["image_auroc"],
                "pixel_auroc": dk["pixel_auroc"],
            }
        )
        rows.append(
            {
                "dataset": dataset_name,
                "target_category": category,
                "shots": shots,
                "seed": seed,
                "method": "RCAD-Lite-v2",
                "image_auroc": rc["image_auroc"],
                "pixel_auroc": rc["pixel_auroc"],
            }
        )

    df = pd.DataFrame(rows)
    save_results_table(
        df, f"{dataset_name}_cross_category_generalization_k{shots}_seed{seed}"
    )
    return df


def run_source_to_target_transfer(
    source_dataset: str,
    target_dataset: str,
    source_categories: List[str],
    target_categories: List[str],
    shots: int = 0,
    seed: int = 42,
):
    source_dataset = canonical_dataset_name(source_dataset)
    target_dataset = canonical_dataset_name(target_dataset)
    set_seed(seed)

    source_root = str(ensure_dataset_layout(source_dataset))
    target_root = str(ensure_dataset_layout(target_dataset, auto_prepare_visa=False))

    pooled_train_ds = build_pooled_train_dataset(
        source_dataset,
        root=source_root,
        categories=source_categories,
        img_size=cfg.image_size,
    )
    pooled_loader = make_loader(
        pooled_train_ds, shuffle=True, batch_size=cfg.train_batch_size_student
    )

    model = RCADLite(
        teacher_model=cfg.teacher_model,
        teacher_dim=cfg.teacher_dim,
        student_channels=cfg.student_dim,
        image_size=cfg.image_size,
    )
    _ = train_rcad_student(
        model,
        pooled_loader,
        epochs=cfg.num_train_epochs_student,
        use_consistency=True,
        use_pseudo_anomaly=True,
        run_name=f"{source_dataset}_to_{target_dataset}_pooled_student_seed{seed}",
    )
    knn_loader = make_loader(
        pooled_train_ds, shuffle=False, batch_size=cfg.knn_batch_size
    )
    knn = DinoKNNBaseline(model.teacher, bank_cap=cfg.knn_bank_cap).fit(
        knn_loader, device=DEVICE
    )

    rows = []
    for category in target_categories:
        test_ds = make_dataset(
            target_dataset,
            root=target_root,
            category=category,
            split="test",
            img_size=cfg.image_size,
        )
        support_ds, eval_ds, _, _ = split_support_and_eval(
            test_ds, support_shots=shots, seed=seed
        )
        eval_loader = make_loader(
            eval_ds, shuffle=False, batch_size=cfg.eval_batch_size
        )

        if shots > 0 and len(support_ds) > 0:
            try:
                normal_ref_ds = make_dataset(
                    target_dataset,
                    root=target_root,
                    category=category,
                    split="train",
                    img_size=cfg.image_size,
                )
                normal_loader = make_loader(
                    IndexSubset(
                        normal_ref_ds, list(range(min(128, len(normal_ref_ds))))
                    ),
                    shuffle=True,
                    batch_size=cfg.eval_batch_size,
                )
                support_loader = make_loader(
                    support_ds, shuffle=True, batch_size=min(4, max(1, len(support_ds)))
                )
                _ = train_rcad_calibrator(
                    model,
                    support_loader,
                    normal_loader,
                    steps=cfg.num_train_steps_calibrator,
                    run_name=f"{source_dataset}_to_{target_dataset}_{category}_calibrator_seed{seed}",
                )
            except Exception as e:
                print(f"Skipping target-domain calibrator for {category}: {e}")

        rc = evaluate_rcad(
            model, eval_loader, knn=knn, use_calibrator=(shots > 0), use_knn_fusion=True
        )
        dk = evaluate_dino_knn(knn, eval_loader)
        rows.append(
            {
                "source": source_dataset,
                "target": target_dataset,
                "target_category": category,
                "shots": shots,
                "seed": seed,
                "method": "DINO-KNN",
                "image_auroc": dk["image_auroc"],
                "pixel_auroc": dk["pixel_auroc"],
            }
        )
        rows.append(
            {
                "source": source_dataset,
                "target": target_dataset,
                "target_category": category,
                "shots": shots,
                "seed": seed,
                "method": "RCAD-Lite-v2",
                "image_auroc": rc["image_auroc"],
                "pixel_auroc": rc["pixel_auroc"],
            }
        )

    df = pd.DataFrame(rows)
    save_results_table(
        df, f"{source_dataset}_to_{target_dataset}_transfer_k{shots}_seed{seed}"
    )
    return df


# =========================
# Convenience execution helpers for script usage
# =========================
def get_discovered_categories():
    ad2_categories = discover_dataset_categories("mvtec_ad2") or list(
        cfg.mvtec_ad2_categories
    )
    loco_categories = discover_dataset_categories("mvtec_loco") or list(
        cfg.mvtec_loco_categories
    )
    visa_categories = discover_dataset_categories("visa") or list(
        cfg.visa_transfer_categories
    )
    return ad2_categories, loco_categories, visa_categories


def run_main_ad2(categories=None, shots_list=None, seed=None):
    categories = categories or (
        discover_dataset_categories("mvtec_ad2") or list(cfg.mvtec_ad2_categories)
    )
    shots_list = shots_list or list(cfg.label_efficiency_shots)
    seed = cfg.seed if seed is None else seed
    return run_experiment_suite(
        "mvtec_ad2", categories=categories, shots_list=shots_list, seed=seed
    )


def run_post_ad2_full(seed=None):
    seed = cfg.seed if seed is None else seed
    ad2_categories, loco_categories, visa_categories = get_discovered_categories()
    source_categories_ad2 = ad2_categories[: max(1, min(6, len(ad2_categories)))]
    source_categories_loco = loco_categories[: max(1, min(3, len(loco_categories)))]
    target_categories_loco = (
        loco_categories[max(1, len(loco_categories) // 2) :]
        if len(loco_categories) > 2
        else loco_categories
    )

    full_loco_main, full_loco_rob, full_loco_eff = run_experiment_suite(
        dataset_name="mvtec_loco",
        categories=loco_categories,
        shots_list=[0, cfg.support_shots],
        seed=seed,
    )
    loco_crosscat_df = run_cross_category_generalization(
        dataset_name="mvtec_loco",
        source_categories=source_categories_loco,
        target_categories=target_categories_loco,
        shots=0,
        seed=seed,
    )
    ad2_to_visa_df = run_source_to_target_transfer(
        source_dataset="mvtec_ad2",
        target_dataset="visa",
        source_categories=source_categories_ad2,
        target_categories=visa_categories,
        shots=cfg.support_shots,
        seed=seed,
    )
    ad2_to_loco_df = run_source_to_target_transfer(
        source_dataset="mvtec_ad2",
        target_dataset="mvtec_loco",
        source_categories=source_categories_ad2,
        target_categories=loco_categories,
        shots=0,
        seed=seed,
    )
    return {
        "full_loco_main": full_loco_main,
        "full_loco_rob": full_loco_rob,
        "full_loco_eff": full_loco_eff,
        "loco_crosscat_df": loco_crosscat_df,
        "ad2_to_visa_df": ad2_to_visa_df,
        "ad2_to_loco_df": ad2_to_loco_df,
    }
