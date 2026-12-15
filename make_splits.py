import csv
from pathlib import Path

from sklearn.model_selection import train_test_split

from data_utils import hash_split

SEED = 42
OUT = Path("splits")


def label(path):
    return path.parent.name


def write_csv(name, rows, header):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    train = hash_split("train")
    test = hash_split("test")

    kept = []
    n_dupes = 0
    n_conflict = 0
    n_leak = 0
    for h, paths in train.items():
        labels = set(label(p) for p in paths)
        if len(labels) > 1:
            n_conflict += len(paths)
        elif h in test:
            n_leak += len(paths)
        else:
            kept.append(paths[0])
            n_dupes += len(paths) - 1

    print("kept (unique, clean): {}".format(len(kept)))
    print("removed duplicate copies: {}".format(n_dupes))
    print("removed conflicting-label images: {}".format(n_conflict))
    print("removed train images that appear in test: {}".format(n_leak))

    y = [label(p) for p in kept]
    tr, va = train_test_split(kept, test_size=0.1, stratify=y, random_state=SEED)

    write_csv("train.csv", [(str(p), label(p)) for p in tr], ["path", "label"])
    write_csv("val.csv", [(str(p), label(p)) for p in va], ["path", "label"])

    test_rows = []
    for h, paths in test.items():
        leaked = 1 if h in train else 0
        for p in paths:
            test_rows.append((str(p), label(p), leaked))
    write_csv("test.csv", test_rows, ["path", "label", "leaked"])

    print("train: {}, val: {}, test: {}".format(len(tr), len(va), len(test_rows)))
