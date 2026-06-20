import os
import cv2
import torch
import random
import numpy as np
from torch.utils.data import Dataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SRMFilter:
    def __init__(self):
        self.kernels = [
            np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=np.float32),
            np.array([[0, 1, 0], [0, -2, 0], [0, 1, 0]], dtype=np.float32),
            np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32),
        ]

    def apply(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        residuals = []

        for k in self.kernels:
            res = cv2.filter2D(gray, -1, k)
            residuals.append(res)

        residuals = np.stack(residuals, axis=0)  # (3, H, W)
        return residuals


def get_high_gradient_patches(image, patch_size, num_patches):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    sobel = cv2.Sobel(gray, cv2.CV_32F, 1, 1, ksize=3)
    magnitude = np.abs(sobel)

    patches = []
    h, w = gray.shape

    for _ in range(num_patches * 3):
        y = np.random.randint(0, h - patch_size)
        x = np.random.randint(0, w - patch_size)

        score = magnitude[y : y + patch_size, x : x + patch_size].mean()
        patches.append((score, y, x))
    patches.sort(reverse=True)

    selected = []
    for i in range(num_patches):
        _, y, x = patches[i]
        selected.append(image[y : y + patch_size, x : x + patch_size])

    return selected


def recompression_features(image):
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    _, enc = cv2.imencode(".jpg", image, encode_param)
    dec = cv2.imdecode(enc, 1)
    diff = cv2.absdiff(image, dec)
    return diff


class PatchDataset(Dataset):
    def __init__(self, root_dir, patch_size=64, patches_per_image=8, max_samples=None):
        self.paths = []
        self.labels = []
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.srm = SRMFilter()

        for label, category in enumerate(["authentic", "tampered"]):
            folder = os.path.join(BASE_DIR, root_dir, category)
            valid_exts = (".jpg", ".jpeg", ".png", ".tif", ".tiff")

            for file in os.listdir(folder):
                path = os.path.join(folder, file)
                if not file.lower().endswith(valid_exts):
                    continue
                self.paths.append(os.path.join(folder, file))
                self.labels.append(label)

        combined = list(zip(self.paths, self.labels))
        random.shuffle(combined)
        self.paths, self.labels = zip(*combined)
        self.paths = list(self.paths)
        self.labels = list(self.labels)

        # Debug mode: limit dataset size
        if max_samples is not None:
            self.paths = self.paths[:max_samples]
            self.labels = self.labels[:max_samples]

        print(f"Dataset loaded: {len(self.paths)} samples")

    def __len__(self):
        return len(self.paths)


    def __getitem__(self, idx):
        image = cv2.imread(self.paths[idx])

        if image is None:
            print(f"[WARNING] Failed to load: {self.paths[idx]}")
            new_idx = np.random.randint(len(self.paths))
            return self.__getitem__(new_idx)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        num_half = self.patches_per_image // 2
        h, w, _ = image.shape

        # Random patches
        random_patches = []
        for _ in range(num_half):
            y = np.random.randint(0, h - self.patch_size)
            x = np.random.randint(0, w - self.patch_size)
            patch = image[y:y+self.patch_size, x:x+self.patch_size]
            random_patches.append(patch)

        # High gradient patches
        grad_patches = get_high_gradient_patches(image, self.patch_size, num_half)
        selected_patches = random_patches + grad_patches
        patch_tensors = []

        for patch in selected_patches:
            
            #RGB
            rgb = torch.tensor(patch).permute(2, 0, 1).float() / 255.0
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            rgb = (rgb - mean) / std

            #SRM
            srm = self.srm.apply(patch)
            srm = torch.tensor(srm).float()
            srm = torch.clamp(srm, -3, 3) / 3.0

            combined = torch.cat([rgb, srm], dim=0)
            patch_tensors.append(combined)

        patch_tensors = torch.stack(patch_tensors)  # (K, 6, 64, 64)
        label = self.labels[idx]

        return patch_tensors, label
