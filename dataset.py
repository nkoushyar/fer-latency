import csv

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def train_transform(size=48):
    return transforms.Compose([
        transforms.Resize(size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])


def eval_transform(size=48):
    return transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])


class FERDataset(Dataset):
    def __init__(self, csv_path, transform):
        with open(csv_path) as f:
            self.rows = list(csv.DictReader(f))
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = Image.open(row["path"]).convert("L")
        return self.transform(img), CLASS_TO_IDX[row["label"]]


def class_weights(csv_path):
    """Inverse-frequency weights for the loss, to counter class imbalance."""
    counts = [0] * len(CLASSES)
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            counts[CLASS_TO_IDX[row["label"]]] += 1
    total = sum(counts)
    return torch.tensor([total / (len(CLASSES) * c) for c in counts],
                        dtype=torch.float)
