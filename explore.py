from pathlib import Path

root = Path("data")
for split in ["train", "test"]:
    print(f"\n{split}")
    for cls in sorted((root / split).iterdir()):
        if cls.is_dir():
            n = len(list(cls.glob("*.jpg")))
            print(f"  {cls.name:10s} {n}")
