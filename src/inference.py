import torch
import cv2
import numpy as np
from model import SRMResNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_path):
    model = SRMResNet().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model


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


def preprocess_patch(patch, srm_filter):
    # RGB
    rgb = torch.tensor(patch).permute(2, 0, 1).float() / 255.0

    # SRM
    srm = srm_filter.apply(patch)
    srm = torch.tensor(srm).float() / 255.0

    return torch.cat([rgb, srm], dim=0)


def extract_patches(image, patch_size=64):
    patches = []
    h, w, _ = image.shape

    for y in range(0, h, patch_size):
        for x in range(0, w, patch_size):
            patch = image[y : y + patch_size, x : x + patch_size]

            if patch.shape[0] == patch_size and patch.shape[1] == patch_size:
                patches.append(patch)

    return patches


def predict_image(model, image_path, patch_size=64):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Invalid image path")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    patches = extract_patches(image, patch_size)

    if len(patches) == 0:
        image = cv2.resize(image, (patch_size, patch_size))
        patches = [image]

    srm_filter = SRMFilter()
    patch_tensors = []

    for patch in patches:
        combined = preprocess_patch(patch, srm_filter)
        patch_tensors.append(combined)

    patches_tensor = torch.stack(patch_tensors).to(DEVICE)

    with torch.no_grad():
        outputs = model(patches_tensor)
        probs = torch.sigmoid(outputs).view(-1)

    # aggregation
    k = max(1, int(0.2 * len(probs)))
    topk_vals, _ = torch.topk(probs, k)
    image_score = topk_vals.mean()

    # decision
    if image_score > 0.5:
        label = "Tampered"
    else:
        label = "Authentic"

    return label, image_score

def compare_models(image_path):
    label_casia, score_casia = predict_image(model_casia, image_path)
    label_mixed, score_mixed = predict_image(model_mixed, image_path)

    print("\n----Comparison----")
    
    print(f"CASIA Model: {label_casia} | Score: {score_casia:.4f}")
    print(f"Mixed Model: {label_mixed} | Score: {score_mixed:.4f}")
    
    diff = abs(score_casia - score_mixed)
    print(f"\nConfidence Difference: {diff:.4f}")


if __name__ == "__main__":
    model_casia = load_model("src/model_casia.pth")
    model_mixed = load_model("src/model.pth")

    #compare_models("src/test3.jpg")