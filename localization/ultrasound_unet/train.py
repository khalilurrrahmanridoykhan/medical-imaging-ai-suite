"""Train the BUSI ultrasound lesion-segmentation U-Net (Phase 2 of the
reliability roadmap). Reuses the BUSI download already used by
modalities/ultrasound; only benign/malignant images are used (normal
has no lesion to segment, see data.py).

Usage:
    python -m localization.ultrasound_unet.train --epochs 40 --out localization/ultrasound_unet/out
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import optim
from torch.nn import BCEWithLogitsLoss
from torch.utils.data import DataLoader, Dataset

from common.device import get_device
from common.metrics import mean_segmentation_metrics, segmentation_metrics
from common.provenance import record, seed_everything
from localization.ultrasound_unet.data import download, list_samples, load_union_mask
from localization.ultrasound_unet.model import DiceLoss, build_model

IMAGE_SIZE = 128


class LesionMaskDataset(Dataset):
    def __init__(self, samples: list, train: bool):
        self.samples = samples
        self.train = train

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["image"]).convert("L").resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR
        )
        mask = load_union_mask(sample["masks"]).resize((IMAGE_SIZE, IMAGE_SIZE), Image.NEAREST)

        if self.train and random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        image_t = torch.from_numpy(np.array(image, dtype="float32") / 255.0).unsqueeze(0)
        mask_t = (torch.from_numpy(np.array(mask, dtype="float32")) > 0).float().unsqueeze(0)
        return image_t, mask_t


def run_epoch(model, loader, device, bce, dice, optimizer=None) -> dict:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, n = 0.0, 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = bce(logits, masks) + dice(logits, masks)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * images.size(0)
        n += images.size(0)
    return {"loss": total_loss / n}


def evaluate_segmentation(model, loader, device) -> list:
    model.eval()
    per_image = []
    with torch.no_grad():
        for images, masks in loader:
            logits = model(images.to(device))
            preds = (torch.sigmoid(logits) > 0.5).cpu().numpy()
            truths = masks.numpy() > 0
            for pred, true in zip(preds, truths):
                per_image.append(segmentation_metrics(pred[0], true[0]))
    return per_image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="localization/ultrasound_unet/out")
    args = parser.parse_args()

    seed_everything()
    image_root = download()
    device = get_device()
    print(f"Using device: {device}")

    samples = list_samples(image_root)
    labels = [s["label"] for s in samples]
    train_samples, temp_samples, train_labels, temp_labels = train_test_split(
        samples, labels, test_size=0.3, stratify=labels, random_state=42
    )
    val_samples, test_samples = train_test_split(
        temp_samples, test_size=0.5, stratify=temp_labels, random_state=42
    )
    print(f"train={len(train_samples)} val={len(val_samples)} test={len(test_samples)}")

    train_loader = DataLoader(
        LesionMaskDataset(train_samples, train=True), batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(LesionMaskDataset(val_samples, train=False), batch_size=args.batch_size)
    test_loader = DataLoader(LesionMaskDataset(test_samples, train=False), batch_size=args.batch_size)

    model = build_model().to(device)
    bce = BCEWithLogitsLoss()
    dice_loss = DiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "ultrasound_unet_model.pt"
    best_val_dice = -1.0

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, device, bce, dice_loss, optimizer)
        val_segmentation = evaluate_segmentation(model, val_loader, device)
        val_dice = mean_segmentation_metrics(val_segmentation)["dice"]
        print(f"epoch {epoch}: train_loss={train_metrics['loss']:.4f} val_dice={val_dice:.4f}")
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), weights_path)

    model.load_state_dict(torch.load(weights_path, map_location=device))
    test_segmentation = evaluate_segmentation(model, test_loader, device)
    test_summary = mean_segmentation_metrics(test_segmentation)
    print(f"test metrics: {test_summary}")

    metadata = {
        "model_version": "1.0.0",
        "method": "unet",
        "image_size": IMAGE_SIZE,
        "classes_included": ["benign", "malignant"],
        "test_segmentation_metrics": test_summary,
        **record(),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved weights and metadata to {out_dir}")


if __name__ == "__main__":
    main()
