import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from torch.utils.data import DataLoader

from dataset import (CLASSES, FERDataset, class_weights, eval_transform,
                     train_transform)
from models import SmallCNN, make_resnet18

SEED = 42


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(name):
    if name == "small_cnn":
        return SmallCNN()
    return make_resnet18(pretrained=True)


def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(device))
            ps.append(out.argmax(1).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["small_cnn", "resnet18"], default="small_cnn")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--size", type=int, default=48)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = get_device()
    print("device: {}".format(device))

    train_ds = FERDataset("splits/train.csv", train_transform(args.size))
    val_ds = FERDataset("splits/val.csv", eval_transform(args.size))
    test_ds = FERDataset("splits/test.csv", eval_transform(args.size))
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers)
    val_dl = DataLoader(val_ds, batch_size=256, num_workers=args.workers)
    test_dl = DataLoader(test_ds, batch_size=256, num_workers=args.workers)

    model = build_model(args.model).to(device)
    weights = class_weights("splits/train.csv").to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    tag = "{}_{}".format(args.model, args.size)
    Path("checkpoints").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    ckpt = "checkpoints/{}.pt".format(tag)

    best_f1, bad_epochs, history = 0.0, 0, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total_loss, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(y)
            n += len(y)
        sched.step()

        yv, pv = predict(model, val_dl, device)
        val_acc = accuracy_score(yv, pv)
        val_f1 = f1_score(yv, pv, average="macro")
        history.append({"epoch": epoch, "train_loss": total_loss / n,
                        "val_acc": val_acc, "val_macro_f1": val_f1})
        print("epoch {:2d} | loss {:.3f} | val acc {:.3f} | val macro-F1 {:.3f} | {:.0f}s".format(
            epoch, total_loss / n, val_acc, val_f1, time.time() - t0))

        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("early stopping")
                break

    # final evaluation on the test set, using the best validation checkpoint
    model.load_state_dict(torch.load(ckpt, map_location=device))
    yt, pt = predict(model, test_dl, device)

    with open("splits/test.csv") as f:
        leaked = np.array([int(r["leaked"]) for r in csv.DictReader(f)])
    clean = leaked == 0

    results = {
        "model": args.model,
        "size": args.size,
        "params": sum(p.numel() for p in model.parameters()),
        "best_val_macro_f1": best_f1,
        "test_acc_full": accuracy_score(yt, pt),
        "test_macro_f1_full": f1_score(yt, pt, average="macro"),
        "test_acc_clean": accuracy_score(yt[clean], pt[clean]),
        "test_macro_f1_clean": f1_score(yt[clean], pt[clean], average="macro"),
        "confusion_matrix": confusion_matrix(yt, pt).tolist(),
        "history": history,
    }
    with open("results/{}.json".format(tag), "w") as f:
        json.dump(results, f, indent=2)

    print("\nTEST (full, {} images): acc {:.3f}, macro-F1 {:.3f}".format(
        len(yt), results["test_acc_full"], results["test_macro_f1_full"]))
    print("TEST (clean, {} images): acc {:.3f}, macro-F1 {:.3f}".format(
        int(clean.sum()), results["test_acc_clean"], results["test_macro_f1_clean"]))
    print(classification_report(yt, pt, target_names=CLASSES, digits=3))


if __name__ == "__main__":
    main()
