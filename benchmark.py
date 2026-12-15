import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import torch

from models import SmallCNN, make_resnet18

SIZE = 48
BATCHES = [1, 64]
WARMUP = 50
ITERS = 300


def sync(device):
    # GPU calls are asynchronous, so wait for them to finish before timing
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def load(name, device):
    if name == "small_cnn":
        model = SmallCNN()
    else:
        model = make_resnet18(pretrained=False)
    path = "checkpoints/{}_{}.pt".format(name, SIZE)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()


def bench(model, device, batch):
    x = torch.randn(batch, 1, SIZE, SIZE, device=device)
    times = []
    with torch.no_grad():
        for _ in range(WARMUP):
            model(x)
        sync(device)
        for _ in range(ITERS):
            t0 = time.perf_counter()
            model(x)
            sync(device)
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    median = statistics.median(times)
    return {
        "median_ms": median,
        "p95_ms": times[int(0.95 * len(times)) - 1],
        "per_image_ms": median / batch,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="macbook")
    args = ap.parse_args()

    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    out = {
        "tag": args.tag,
        "machine": platform.platform(),
        "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "models": {},
    }
    for name in ["small_cnn", "resnet18"]:
        ckpt = "checkpoints/{}_{}.pt".format(name, SIZE)
        entry = {
            "params": None,
            "size_mb": os.path.getsize(ckpt) / 1e6,
            "latency": {},
        }
        for device in devices:
            model = load(name, device)
            entry["params"] = sum(p.numel() for p in model.parameters())
            for batch in BATCHES:
                key = "{}_batch{}".format(device.type, batch)
                entry["latency"][key] = bench(model, device, batch)
                r = entry["latency"][key]
                print("{:10s} {:12s} median {:8.3f} ms | p95 {:8.3f} ms | {:8.4f} ms/img".format(
                    name, key, r["median_ms"], r["p95_ms"], r["per_image_ms"]))
        out["models"][name] = entry

    Path("results").mkdir(exist_ok=True)
    with open("results/latency_{}.json".format(args.tag), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
