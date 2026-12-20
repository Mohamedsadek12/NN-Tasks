from pathlib import Path
import pandas as pd
from datasets import load_dataset  # pip install datasets

OUT_DIR = Path("external_test_ucmerced")
IMG_DIR = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

# Map UC Merced class names -> your exact 11 class names
UCM_TO_OURS = {
    "river": "river",
    "denseresidential": "dense_residential",
    "agricultural": "farmland",
    "mediumresidential": "medium_residential",
    "sparseresidential": "sparse_residential",
    "storagetanks": "storage_tanks",
    "forest": "forest",
    "harbor": "harbor",
    "beach": "beach",
    "parkinglot": "parking_lot",
    "baseballdiamond": "baseball_field",
}

ds = load_dataset("blanchon/UC_Merced", split="train")
label_names = ds.features["label"].names

per_class_limit = 10
counts = {v: 0 for v in UCM_TO_OURS.values()}
rows = []

for i, sample in enumerate(ds):
    ucm_label = label_names[sample["label"]]
    if ucm_label not in UCM_TO_OURS:
        continue
    our_label = UCM_TO_OURS[ucm_label]
    if counts[our_label] >= per_class_limit:
        continue

    img_id = f"ucm_{our_label}_{counts[our_label]:02d}"
    img_path = IMG_DIR / f"{img_id}.jpg"
    sample["image"].convert("RGB").save(img_path, quality=95)

    rows.append({"image_id": img_id, "label": our_label})
    counts[our_label] += 1

    if all(c >= per_class_limit for c in counts.values()):
        break

labels_csv = OUT_DIR / "labels.csv"
pd.DataFrame(rows).to_csv(labels_csv, index=False)
print(f"Saved {len(rows)} images to {IMG_DIR} and ground truth to {labels_csv}")
