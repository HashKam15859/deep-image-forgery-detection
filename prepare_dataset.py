import os
import shutil
import random
from pathlib import Path

# ----------------------CONFIG------------------------
CASIA_PATH = "raw_datasets/CASIA2"
IMD_PATH = "raw_datasets/IMD2020"
OUTPUT_PATH = "data2"

TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# ----------------------------------


def create_dirs():
    for split in ["train", "val", "test"]:
        for cls in ["authentic", "tampered"]:
            Path(f"{OUTPUT_PATH}/{split}/{cls}").mkdir(parents=True, exist_ok=True)

"""
def collect_casia():
    print("[+] Collecting CASIA.....")

    auth = list(Path(CASIA_PATH + "/Au").rglob("*.*"))
    tampered = list(Path(CASIA_PATH + "/Tp").rglob("*.*"))

    return [(str(p), 0) for p in auth] + [(str(p), 1) for p in tampered]

"""
def collect_imd():
    print("[+] Collecting IMD2020.........")
    data = []
    o, f, m = 0, 0, 0

    for folder in os.listdir(IMD_PATH):
        folder_path = os.path.join(IMD_PATH, folder)

        if not os.path.isdir(folder_path):
            continue

        files = os.listdir(folder_path)

        original = None
        manipulated = None

        for f in files:
            f_lower = f.lower()

            if "orig" in f_lower:
                original = os.path.join(folder_path, f)
                o += 1

            elif "mask" in f_lower:
                m += 1
                continue
            else:
                manipulated = os.path.join(folder_path, f)
                f += 1

        if original:
            data.append((original, 0))

        if manipulated:
            data.append((manipulated, 1))
        print(f"Processed {folder} | O: {o}, F: {f}, M: {m}")

    return data


def split_data(data):
    random.shuffle(data)

    n = len(data)
    train_end = int(n * TRAIN_SPLIT)
    val_end = int(n * (TRAIN_SPLIT + VAL_SPLIT))

    return (data[:train_end], data[train_end:val_end], data[val_end:])


def save_split(split_data, split_name):
    print(f"[+] Saving {split_name} set.....")

    counters = {"authentic": 0, "tampered": 0}

    for path, label in split_data:
        cls = "authentic" if label == 0 else "tampered"

        ext = Path(path).suffix
        new_name = f"{cls}_{counters[cls]}{ext}"
        dst = os.path.join(OUTPUT_PATH, split_name, cls, new_name)

        try:
            shutil.copy(path, dst)
            counters[cls] += 1
        except Exception as e:
            print(f"Skipping {path}: {e}")


def main():
    create_dirs()

    #casia_data = collect_casia()
    imd_data = collect_imd()

    all_data = imd_data # + casia_data

    print(f"[+] Total images: {len(all_data)}")

    train, val, test = split_data(all_data)

    save_split(train, "train")
    save_split(val, "val")
    save_split(test, "test")

    print("[+] Dataset preparation completed!")


if __name__ == "__main__":
    main()
