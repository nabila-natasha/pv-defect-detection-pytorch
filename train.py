"""Train the final PV-cell defect classifier and export it to ONNX.

Reproduces the best configuration found in notebooks/02_train.ipynb
(ResNet18, lr 1e-4, dropout 0.5, flips + brightness augmentation).

    python train.py                 # full training (use a GPU, e.g. Colab T4)
    python train.py --quick         # 1-epoch smoke test on a tiny subset (CPU is fine)

Outputs (in --out, default models/): model.onnx, metadata.json, metrics.json
"""
import argparse, json, os, random, subprocess, time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)
from torchvision import models

COMMIT = "93e82ae507c36b3f2c8227eade8b792fcbefcca6"   # pinned ELPV dataset version
MEAN = [0.485, 0.456, 0.406]                           # ImageNet statistics
STD = [0.229, 0.224, 0.225]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet18", choices=["small_cnn", "resnet18", "efficientnet_b0"])
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--splits", default="splits.csv")
    p.add_argument("--data-dir", default="elpv-dataset/src/elpv_dataset/data")
    p.add_argument("--out", default="models")
    p.add_argument("--no-pretrained", action="store_true", help="random weights (offline testing)")
    p.add_argument("--quick", action="store_true", help="smoke test: tiny subset, 1 epoch, no pretrained weights")
    return p.parse_args()


def ensure_data(data_dir):
    if os.path.exists(f"{data_dir}/labels.csv"):
        return
    subprocess.run(["bash", "download_data.sh"], check=True)


def load_split(df, split, root, size, step=1):
    d = df[df.split == split].iloc[::step]
    x = np.stack([np.array(Image.open(f"{root}/{p}").convert("L").resize((size, size))) for p in d.path])
    return torch.from_numpy(x).unsqueeze(1), torch.tensor(d.defective.values, dtype=torch.float32)


def build(name, dropout, pretrained):
    if name == "small_cnn":
        layers, c = [], 3
        for o in (16, 32, 64, 128):
            layers += [nn.Conv2d(c, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
            c = o
        return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, 1))
    if name == "resnet18":
        m = models.resnet18(weights="DEFAULT" if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, 1))
    else:
        m = models.efficientnet_b0(weights="DEFAULT" if pretrained else None)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, 1))
    return m


class Deployable(nn.Module):
    """Raw grayscale pixels (0-255) in, defect probability out.
    Scaling and normalisation live inside the model, so training and serving cannot drift apart."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):                       # x: (N, 1, H, W) float, 0-255
        x = (x / 255).expand(-1, 3, -1, -1)
        return self.net((x - self.mean) / self.std).sigmoid().squeeze(1)


def prep(x, augment=False):
    """Same preprocessing as the notebook. Returns (N, 1, H, W) in 0-1 (before normalisation)."""
    x = x.float() / 255
    if augment:
        for dim in (2, 3):                      # random vertical / horizontal flips
            m = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5
            x = torch.where(m, x.flip(dim), x)
        x = (x * (0.8 + 0.4 * torch.rand(len(x), 1, 1, 1, device=x.device))).clamp(0, 1)
    return x


@torch.no_grad()
def predict(deploy, x, device, batch):
    deploy.eval()
    return torch.cat([deploy(x[i:i + batch].to(device).float()).cpu() for i in range(0, len(x), batch)]).numpy()


def main():
    a = parse_args()
    if a.quick:
        a.epochs, a.patience, a.no_pretrained = 1, 1, True
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device} | model: {a.model} | lr: {a.lr} | dropout: {a.dropout}")

    ensure_data(a.data_dir)
    df = pd.read_csv(a.splits)
    step = 20 if a.quick else 1
    data = {s: load_split(df, s, a.data_dir, a.size, step) for s in ["train", "val", "test"]}
    print({s: (len(y), round(y.mean().item(), 3)) for s, (_, y) in data.items()})

    deploy = Deployable(build(a.model, a.dropout, not a.no_pretrained)).to(device)
    x_tr, y_tr = data["train"]
    pos_weight = ((y_tr == 0).sum() / (y_tr == 1).sum()).to(device)
    opt = torch.optim.AdamW(deploy.net.parameters(), lr=a.lr, weight_decay=1e-4)
    mean, std = deploy.mean, deploy.std

    best, best_ep, best_state, t0 = -1.0, 0, None, time.time()
    for ep in range(1, a.epochs + 1):
        deploy.train(); total = 0.0
        for idx in torch.randperm(len(y_tr)).split(a.batch):
            xb = prep(x_tr[idx].to(device), augment=True).expand(-1, 3, -1, -1)
            out = deploy.net((xb - mean) / std).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(out, y_tr[idx].to(device), pos_weight=pos_weight)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        ap = average_precision_score(data["val"][1], predict(deploy, data["val"][0], device, a.batch))
        print(f"epoch {ep}: loss {total / len(y_tr):.3f} val PR-AUC {ap:.3f}")
        if ap > best:
            best, best_ep = ap, ep
            best_state = {k: v.detach().cpu().clone() for k, v in deploy.state_dict().items()}
        if ep - best_ep >= a.patience:
            break
    deploy.load_state_dict(best_state)
    print(f"best epoch {best_ep}, val PR-AUC {best:.3f}, {(time.time() - t0) / 60:.1f} min")

    # Decision threshold: chosen on validation data only (maximises F1)
    pv = predict(deploy, data["val"][0], device, a.batch)
    prec, rec, thr = precision_recall_curve(data["val"][1].numpy(), pv)
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    threshold = float(thr[f1[:-1].argmax()])

    # Final test evaluation (touched once)
    yt, pt = data["test"][1].numpy(), predict(deploy, data["test"][0], device, a.batch)
    yh = (pt >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, yh, labels=[0, 1]).ravel()
    metrics = dict(val_pr_auc=best, best_epoch=best_ep, threshold=threshold,
                   test_pr_auc=average_precision_score(yt, pt),
                   test_precision=precision_score(yt, yh, zero_division=0),
                   test_recall=recall_score(yt, yh), test_f1=f1_score(yt, yh),
                   tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    print(json.dumps(metrics, indent=2))

    # Export to ONNX
    os.makedirs(a.out, exist_ok=True)
    onnx_path = f"{a.out}/model.onnx"
    deploy = deploy.cpu().eval()
    dummy = torch.zeros(1, 1, a.size, a.size)
    kw = dict(input_names=["image"], output_names=["probability"], opset_version=17,
              dynamic_axes={"image": {0: "batch"}, "probability": {0: "batch"}})
    try:
        torch.onnx.export(deploy, dummy, onnx_path, dynamo=False, **kw)   # stable legacy exporter
    except Exception as e:                     # e.g. newer/older torch: fall back to the default exporter
        print("legacy ONNX export failed, using default exporter:", type(e).__name__)
        torch.onnx.export(deploy, dummy, onnx_path, **kw)

    # Check the ONNX model gives the same answers as PyTorch
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    xs = data["test"][0][:8].float().numpy()
    diff = float(np.abs(sess.run(None, {"image": xs})[0] - predict(deploy, data["test"][0][:8], "cpu", 8)).max())
    print(f"max |ONNX - PyTorch| on 8 test images: {diff:.2e}")
    assert diff < 1e-4, "ONNX output differs from PyTorch"

    meta = dict(model=a.model, input_size=a.size, threshold=threshold, dataset_commit=COMMIT,
                seed=a.seed, lr=a.lr, dropout=a.dropout, quick=a.quick)
    json.dump(meta, open(f"{a.out}/metadata.json", "w"), indent=2)
    json.dump(metrics, open(f"{a.out}/metrics.json", "w"), indent=2)
    print(f"saved {onnx_path} ({os.path.getsize(onnx_path) / 1e6:.1f} MB), metadata.json, metrics.json")


if __name__ == "__main__":
    main()
