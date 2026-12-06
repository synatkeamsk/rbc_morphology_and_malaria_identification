"""
src/train_malaria.py
Dual-Head ConvNeXt-Nano for Plasmodium Species (falciparum, vivax, ovale, malariae, uninfected)
and Form Stages (ring, trophozoite, schizont, gametocyte, uninfected) + self-contained ONNX export.
"""

import argparse
import json
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import seaborn as sns
import timm
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.data import get_transforms


class DualHeadMalariaNet(nn.Module):
    def __init__(self, num_species: int, num_stages: int, backbone_name: str = "convnext_nano", pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        in_f = self.backbone.num_features
        self.shared = nn.Sequential(
            nn.BatchNorm1d(in_f),
            nn.Dropout(0.3),
            nn.Linear(in_f, 256),
            nn.SiLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.15),
        )
        self.species_head = nn.Linear(256, num_species)
        self.stage_head = nn.Linear(256, num_stages)

    def forward(self, x: torch.Tensor):
        feat = self.shared(self.backbone(x))
        return self.species_head(feat), self.stage_head(feat)


class MalariaMultiDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None, is_train: bool = True):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        bgr = cv2.imread(row["image_path"])
        if bgr is None:
            raise FileNotFoundError(f"Missing image: {row['image_path']}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Replace NIH black exterior with realistic plasma background (p=0.7)
        if self.is_train and row.get("source", "") == "nih" and np.random.rand() < 0.7:
            bg_mask = rgb.max(axis=2) < 12
            if bg_mask.any():
                plasma = np.random.randint(155, 232, size=(1, 1, 3), dtype=np.int16)
                noise = np.random.randint(-6, 7, size=rgb.shape, dtype=np.int16)
                rgb = np.where(bg_mask[:, :, None], np.clip(plasma + noise, 0, 255).astype(np.uint8), rgb)

        if self.transform is not None:
            rgb = self.transform(image=rgb)["image"]

        sp_lbl = torch.tensor(int(row["species_label"]), dtype=torch.long)
        st_lbl = torch.tensor(int(row["stage_label"]), dtype=torch.long)
        return rgb, sp_lbl, st_lbl


def compute_inv_sqrt_weights(labels: np.ndarray, num_classes: int, device: torch.device) -> torch.Tensor:
    valid = labels[labels >= 0]
    counts = np.bincount(valid, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    w = 1.0 / np.sqrt(counts)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=device)


def export_self_contained_onnx(model, out_onnx: Path, img_size: int = 224):
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    tmp_onnx = out_onnx.with_suffix(".tmp.onnx")
    out_onnx.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model_cpu,
        dummy,
        str(tmp_onnx),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["species_logits", "stage_logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "species_logits": {0: "batch_size"},
            "stage_logits": {0: "batch_size"},
        },
    )
    onnx_model = onnx.load(str(tmp_onnx), load_external_data=True)
    onnx.save_model(onnx_model, str(out_onnx), save_as_external_data=False)
    for leftover in [tmp_onnx, Path(str(tmp_onnx) + ".data")]:
        if leftover.exists():
            leftover.unlink()

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    print(f"[*] Exported self-contained ONNX ({out_onnx.stat().st_size / 1e6:.1f} MB): {out_onnx}")
    print("    Outputs:", [(o.name, o.shape) for o in sess.get_outputs()])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", default="data/splits_malaria/train.csv")
    parser.add_argument("--val_csv", default="data/splits_malaria/val.csv")
    parser.add_argument("--mapping", default="data/splits_malaria/class_mapping.json")
    parser.add_argument("--out_dir", default="model_training/malaria_v01")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    cmap = json.loads(Path(args.mapping).read_text())
    sp_names = [k for k, v in sorted(cmap["species"].items(), key=lambda x: x[1])]
    st_names = [k for k, v in sorted(cmap["stage"].items(), key=lambda x: x[1])]

    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"

    train_ds = MalariaMultiDataset(train_df, transform=get_transforms(args.img_size, is_train=True), is_train=True)
    val_ds = MalariaMultiDataset(val_df, transform=get_transforms(args.img_size, is_train=False), is_train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    model = DualHeadMalariaNet(len(sp_names), len(st_names), pretrained=True).to(device)

    sp_w = compute_inv_sqrt_weights(train_df["species_label"].values, len(sp_names), device)
    st_w = compute_inv_sqrt_weights(train_df["stage_label"].values, len(st_names), device)
    crit_sp = nn.CrossEntropyLoss(weight=sp_w)
    crit_st = nn.CrossEntropyLoss(weight=st_w)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "best_malaria.pt"
    best_score = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for imgs, sp_t, st_t in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            sp_t = sp_t.to(device, non_blocking=True)
            st_t = st_t.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast(device.type, enabled=(device.type == "cuda")):
                sp_out, st_out = model(imgs)
                loss_sp = crit_sp(sp_out, sp_t)
                valid_st = st_t != -100
                loss_st = crit_st(st_out[valid_st], st_t[valid_st]) if valid_st.any() else 0.0
                loss = loss_sp + loss_st

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        model.eval()
        sp_preds, sp_trues, st_preds, st_trues = [], [], [], []
        with torch.no_grad():
            for imgs, sp_t, st_t in val_loader:
                sp_out, st_out = model(imgs.to(device, non_blocking=True))
                sp_preds.extend(sp_out.argmax(1).cpu().tolist())
                sp_trues.extend(sp_t.tolist())
                valid_st = st_t != -100
                if valid_st.any():
                    st_preds.extend(st_out[valid_st].argmax(1).cpu().tolist())
                    st_trues.extend(st_t[valid_st].tolist())

        sp_f1 = f1_score(sp_trues, sp_preds, average="macro")
        st_f1 = f1_score(st_trues, st_preds, average="macro") if st_trues else 0.0
        mean_f1 = 0.5 * (sp_f1 + st_f1)
        print(f"Epoch [{epoch:02d}/{args.epochs}] Val Species Macro-F1: {sp_f1:.4f} | Val Stage Macro-F1: {st_f1:.4f}")

        if mean_f1 > best_score:
            best_f1 = mean_f1
            best_score = best_f1
            torch.save({"model_state_dict": model.state_dict(), "mapping": cmap, "score": best_score}, best_ckpt)
            print(f"  [*] Saved best -> {best_ckpt} (Mean Macro-F1={best_score:.4f})")

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    sp_preds, sp_trues, st_preds, st_trues = [], [], [], []
    with torch.no_grad():
        for imgs, sp_t, st_t in val_loader:
            sp_out, st_out = model(imgs.to(device))
            sp_preds.extend(sp_out.argmax(1).cpu().tolist())
            sp_trues.extend(sp_t.tolist())
            valid_st = st_t != -100
            if valid_st.any():
                st_preds.extend(st_out[valid_st].argmax(1).cpu().tolist())
                st_trues.extend(st_t[valid_st].tolist())

    print("\n=== SPECIES VALIDATION REPORT ===")
    print(classification_report(sp_trues, sp_preds, labels=list(range(len(sp_names))), target_names=sp_names, digits=4, zero_division=0))
    print("\n=== FORM STAGE VALIDATION REPORT ===")
    print(classification_report(st_trues, st_preds, labels=list(range(len(st_names))), target_names=st_names, digits=4, zero_division=0))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(confusion_matrix(sp_trues, sp_preds, labels=list(range(len(sp_names)))), annot=True, fmt="d", cmap="Blues", xticklabels=sp_names, yticklabels=sp_names, ax=axes[0])
    axes[0].set_title("Plasmodium Species (Val)")
    sns.heatmap(confusion_matrix(st_trues, st_preds, labels=list(range(len(st_names)))), annot=True, fmt="d", cmap="Greens", xticklabels=st_names, yticklabels=st_names, ax=axes[1])
    axes[1].set_title("Parasite Form Stage (Val)")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix_malaria.png", dpi=150)

    export_self_contained_onnx(model, out_dir / "malaria_deploy.onnx", img_size=args.img_size)


if __name__ == "__main__":
    main()
