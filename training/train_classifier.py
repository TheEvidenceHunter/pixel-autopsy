"""Fine-tune the Layer 4 detector.

Data layout:  data/{train,val}/{authentic,manipulated}/*.jpg
Usage:        python training/train_classifier.py data --arch efficientnet_b0 --out weights.pt
Then:         PA_WEIGHTS=weights.pt uvicorn backend.main:app

Use a val set from sources and generators NOT seen in training, otherwise the
reported error rates will be far too optimistic.
"""
import argparse
import io
import random
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.forensics.dl_classifier import MEAN, STD, build_model, pick_device  # noqa: E402


def random_jpeg(img):
    """Recompress both classes so the model cannot just learn file format."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=random.randint(60, 98))
    return Image.open(buf).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "resnet50"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", default="weights.pt")
    args = ap.parse_args()

    tail = [transforms.ToTensor(), transforms.Normalize(list(MEAN), list(STD))]
    tf_train = transforms.Compose([transforms.Lambda(random_jpeg), transforms.Resize((224, 224)),
                                   transforms.RandomHorizontalFlip(), *tail])
    tf_val = transforms.Compose([transforms.Resize((224, 224)), *tail])
    train = datasets.ImageFolder(args.data / "train", tf_train)
    val = datasets.ImageFolder(args.data / "val", tf_val)
    assert train.classes == ["authentic", "manipulated"] == val.classes, "folders must be authentic/ manipulated/"

    device = pick_device()
    model, _ = build_model(args.arch, pretrained=True)   # downloads ImageNet weights once
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        for x, y in DataLoader(train, args.batch, shuffle=True, num_workers=2):
            opt.zero_grad()
            loss_fn(model(x.to(device)), y.to(device)).backward()
            opt.step()
        model.eval()
        conf = torch.zeros(2, 2)
        with torch.no_grad():
            for x, y in DataLoader(val, args.batch):
                for t, p in zip(y, model(x.to(device)).argmax(1).cpu()):
                    conf[t, p] += 1
        fpr = (conf[0, 1] / conf[0].sum().clamp(min=1)).item()
        fnr = (conf[1, 0] / conf[1].sum().clamp(min=1)).item()
        balanced = 1 - (fpr + fnr) / 2
        print(f"epoch {epoch + 1}: balanced_acc={balanced:.3f} FPR={fpr:.3f} FNR={fnr:.3f}")
        if balanced > best:
            best = balanced
            torch.save({"arch": args.arch, "input_size": 224,
                        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "notes": f"val n={len(val)} FPR={fpr:.3f} FNR={fnr:.3f}"}, args.out)
    print("saved best checkpoint to", args.out)


if __name__ == "__main__":
    main()
