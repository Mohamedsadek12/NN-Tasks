from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms


from models import (
    ARCH_BUILDERS,
    CLASS_TO_IDX,
    CLASSES,
    IMG_SIZE,
    MEAN,
    STD,
    load_checkpoint_weights,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

LIVE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


def parse_weight_specs(specs: list[str]) -> list[tuple[str, str, Path, float]]:
    """Format: name:arch:path[:weight]"""
    parsed = []
    for item in specs:
        parts = item.split(":")
        if len(parts) not in (3, 4):
            raise ValueError(f"Invalid spec '{item}'. Use name:arch:path[:weight]")
        name, arch, path_str = parts[0], parts[1], parts[2]
        weight = float(parts[3]) if len(parts) == 4 else 1.0
        if arch not in ARCH_BUILDERS:
            raise ValueError(f"Unknown arch '{arch}'. Expected one of {list(ARCH_BUILDERS)}")
        parsed.append((name, arch, Path(path_str), weight))
    return parsed


def load_models(specs: list[tuple[str, str, Path, float]], device: torch.device):
    models = []
    for name, arch, path, weight in specs:
        model = ARCH_BUILDERS[arch]().to(device)
        load_checkpoint_weights(model, path, device)
        models.append((name, model, weight))
    return models


@torch.no_grad()
def predict_8x_tta(model: torch.nn.Module, images: torch.Tensor, device: torch.device) -> np.ndarray:
    images = images.to(device, non_blocking=True)
    probs = torch.zeros((images.size(0), len(CLASSES)), device=device)
    use_amp = device.type == "cuda"

    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        for k in range(4):
            rot = torch.rot90(images, k=k, dims=[2, 3])
            probs += F.softmax(model(rot).float(), dim=1)
            probs += F.softmax(model(torch.flip(rot, dims=[3])).float(), dim=1)

    return (probs / 8.0).cpu().numpy()


def collect_images(input_path: str | Path) -> list[Path]:
    p = Path(input_path)
    if p.is_file():
        return [p]
    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTS)
        if not files:
            raise FileNotFoundError(f"No images found in {p}")
        return files
    raise FileNotFoundError(f"Input not found: {p}")


def main():
    parser = argparse.ArgumentParser(description="Live multi-model inference using downloaded architectures & weights.")
    parser.add_argument("--input", required=True, help="Single image path or folder of images")
    parser.add_argument("--weights", nargs="+", required=True, help="Specs as name:arch:path[:weight]")
    parser.add_argument("--labels-csv", default=None, help="Optional CSV with image_id,label for evaluation")
    parser.add_argument("--output-csv", default="live_predictions.csv", help="Output CSV path")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(parse_weight_specs(args.weights), device)
    image_paths = collect_images(args.input)

    gt_map: dict[str, str] = {}
    if args.labels_csv:
        gt_df = pd.read_csv(args.labels_csv)
        id_col = "image_id" if "image_id" in gt_df.columns else gt_df.columns[0]
        gt_map = {
            str(row[id_col]).removesuffix(".jpg"): str(row["label"]).strip().lower()
            for _, row in gt_df.iterrows()
        }

    ids, tensors, gts = [], [], []
    per_model_probs = {name: [] for name, _, _ in models}

    def flush():
        batch = torch.stack(tensors, dim=0)
        for name, model, _ in models:
            per_model_probs[name].append(predict_8x_tta(model, batch, device))
        tensors.clear()

    for path in image_paths:
        img_id = path.stem
        img = Image.open(path).convert("RGB")
        tensors.append(LIVE_TRANSFORM(img))
        ids.append(img_id)
        gts.append(gt_map.get(img_id))
        if len(tensors) == args.batch_size:
            flush()
    if tensors:
        flush()

    df = pd.DataFrame({"image_id": ids})
    blend_log = np.zeros((len(ids), len(CLASSES)), dtype=np.float64)
    total_weight = 0.0

    for name, _, weight in models:
        probs = np.vstack(per_model_probs[name])
        df[f"pred_{name}"] = [CLASSES[i] for i in probs.argmax(axis=1)]
        df[f"conf_{name}"] = probs.max(axis=1).round(4)
        if weight > 0:
            blend_log += weight * np.log(np.clip(probs, 1e-12, 1.0))
            total_weight += weight

    if total_weight > 0:
        blend_probs = np.exp(blend_log / total_weight)
        blend_probs /= blend_probs.sum(axis=1, keepdims=True)
        df["label"] = [CLASSES[i] for i in blend_probs.argmax(axis=1)]
        df["confidence"] = blend_probs.max(axis=1).round(4)

    if args.labels_csv and all(g is not None for g in gts):
        y_true = np.array([CLASS_TO_IDX[g] for g in gts])
        df["true_label"] = gts
        for name, _, _ in models:
            y_pred = np.array([CLASS_TO_IDX[c] for c in df[f"pred_{name}"]])
            print(
                f"{name}: acc={accuracy_score(y_true, y_pred):.4f} "
                f"macro_f1={f1_score(y_true, y_pred, average='macro'):.4f}"
            )
        if "label" in df.columns:
            y_blend = np.array([CLASS_TO_IDX[c] for c in df["label"]])
            print(
                f"blend: acc={accuracy_score(y_true, y_blend):.4f} "
                f"macro_f1={f1_score(y_true, y_blend, average='macro'):.4f}"
            )
            print("\n" + classification_report(y_true, y_blend, target_names=CLASSES, digits=4))
            print("Confusion Matrix:\n", confusion_matrix(y_true, y_blend))

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({df.shape})")


if __name__ == "__main__":
    main()
