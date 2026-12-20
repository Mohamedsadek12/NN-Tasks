from __future__ import annotations

import ast
from pathlib import Path
import re
import sys
import types
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
SEARCH_DIRS = (HERE, HERE.parent, HERE.parent / "source")

DEFAULT_CLASSES = [
    "river",
    "dense_residential",
    "farmland",
    "medium_residential",
    "sparse_residential",
    "storage_tanks",
    "forest",
    "harbor",
    "beach",
    "parking_lot",
    "baseball_field",
]
DEFAULT_IMG_SIZE = 256
DEFAULT_MEAN = [0.3552861213684082, 0.3759264051914215, 0.3317086696624756]
DEFAULT_STD = [0.19607725739479065, 0.1796567738056183, 0.17832298576831818]

_DISABLE_FLAGS_RE = re.compile(
    r"(?m)^(\s*RUN_[A-Z0-9_]*(?:INFERENCE|TRAINING)[A-Z0-9_]*\s*=\s*)True\b"
)

_SKIP_TOP_LEVEL_CALLS = {
    "next",
    "extract_8x_tta_probs",
}


def _resolve_script(filename: str) -> Path:
    for base in SEARCH_DIRS:
        candidate = base / filename
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find {filename} in {[str(d) for d in SEARCH_DIRS]}"
    )


def _is_skipped_call(expr: ast.AST) -> bool:
    if not isinstance(expr, ast.Call):
        return False
    func = expr.func
    if isinstance(func, ast.Name):
        return func.id in _SKIP_TOP_LEVEL_CALLS
    if isinstance(func, ast.Attribute):
        return func.attr in _SKIP_TOP_LEVEL_CALLS
    return False


def _sanitize_source_for_import(source: str, filename: str) -> str:
    sanitized = _DISABLE_FLAGS_RE.sub(r"\1False", source)

    tree = ast.parse(sanitized, filename=filename)
    kept: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.Expr) and _is_skipped_call(node.value):
            continue
        if isinstance(node, ast.Assign) and _is_skipped_call(node.value):
            continue
        kept.append(node)

    if len(kept) != len(tree.body):
        tree.body = kept
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)
    return sanitized


def _load_module(alias: str, filename: str, sanitize: bool = True):
    if alias in sys.modules:
        return sys.modules[alias]
    path = _resolve_script(filename)
    module = types.ModuleType(alias)
    module.__file__ = str(path)
    sys.modules[alias] = module

    if filename == "CNN1.py" and sanitize:
        module.__dict__["images"] = torch.zeros((2, 3, IMG_SIZE, IMG_SIZE))
        module.__dict__["labels"] = torch.zeros(2, dtype=torch.long)

    raw_source = path.read_text(encoding="utf-8")
    source = _sanitize_source_for_import(raw_source, filename) if sanitize else raw_source
    code = compile(source, str(path), "exec")
    exec(code, module.__dict__)
    return module


DATA_DIR = HERE.parent / "Data"
HAS_ORIGINAL_DATA = all(
    (DATA_DIR / p).exists()
    for p in ("data", "test", "labels.csv", "test.csv")
)

if HAS_ORIGINAL_DATA and (HERE.parent / "source" / "preprocessing.py").is_file():
    _prep = _load_module("preprocessing", "preprocessing.py", sanitize=False)
    CLASSES = list(_prep.CLASSES)
    IMG_SIZE = int(_prep.IMG_SIZE)
    MEAN = [float(x) for x in _prep.dataset_mean.tolist()]
    STD = [float(x) for x in _prep.dataset_std.tolist()]
else:
    CLASSES = list(DEFAULT_CLASSES)
    IMG_SIZE = DEFAULT_IMG_SIZE
    MEAN = list(DEFAULT_MEAN)
    STD = list(DEFAULT_STD)

    if "preprocessing" not in sys.modules:
        empty_df = pd.DataFrame()
        stub = types.ModuleType("preprocessing")
        stub.SEED = 42
        stub.IMG_SIZE = IMG_SIZE
        stub.BATCH_SIZE = 32
        stub.NUM_WORKERS = 0
        stub.PROJECT_DIR = HERE.parent
        stub.DATA_DIR = DATA_DIR
        stub.TRAIN_DIR = DATA_DIR / "data"
        stub.TEST_DIR = DATA_DIR / "test"
        stub.CLASSES = CLASSES
        stub.class_to_idx = {c: i for i, c in enumerate(CLASSES)}
        stub.idx_to_class = {i: c for i, c in enumerate(CLASSES)}
        stub.dataset_mean = torch.tensor(MEAN)
        stub.dataset_std = torch.tensor(STD)
        stub.val_transform = None
        stub.labels_df = empty_df
        stub.train_df = empty_df
        stub.val_df = empty_df
        stub.test_df = empty_df
        stub.OverheadDataset = object
        stub.create_loader = lambda *a, **kw: None
        stub.create_data_loaders = lambda *a, **kw: (None, None, None)
        sys.modules["preprocessing"] = stub

CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}

# Import architectures from downloaded scripts in source/ without modifying them on disk.
SceneNet = _load_module("downloaded_scenenet", "SceneNetCode.py").SceneNet
MSRFNet = _load_module("downloaded_msrfnet", "MSRFNetCode.py").MSRFNet
VisionTransformerModel = _load_module(
    "downloaded_vit", "Hybrid ViT v3.py"
).VisionTransformerModel
CNN1 = _load_module("downloaded_cnn1", "CNN1.py").CNN1

ARCH_BUILDERS = {
    "scenenet": lambda: SceneNet(num_classes=len(CLASSES), dropout=0.3),
    "msrfnet": lambda: MSRFNet(num_classes=len(CLASSES), dropout_p=0.4),
    "vit_v3": lambda: VisionTransformerModel(
        img_size=IMG_SIZE,
        patch_size=16,
        in_channels=3,
        num_classes=len(CLASSES),
        embed_dim=384,
        depth=6,
        num_heads=6,
        mlp_ratio=4.0,
        drop_rate=0.1,
        drop_path_rate=0.15,
    ),
    "cnn1": lambda: CNN1(num_classes=len(CLASSES)),
}


def load_checkpoint_weights(
    model: torch.nn.Module,
    weights_path: str | Path,
    device: torch.device,
) -> torch.nn.Module:
    ckpt = torch.load(Path(weights_path), map_location=device, weights_only=False)
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    model.load_state_dict(ckpt)
    model.eval()
    return model
