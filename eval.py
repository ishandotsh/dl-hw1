import torch
import numpy as np
import torch.nn as nn
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torchvision.models import resnet18, efficientnet_b0, vit_b_16

device = "cuda"

# model_type = "resnet"
# model_type = "efficientnet"
model_type = "vit"

ckpt_path_dict = {
    "resnet": "models/resnet/best_resnet_scratch.pt",
    "efficientnet": "models/efficientnet/best_efficientnet_scratch.pt",
    "vit": "models/vit/best_vit_scratch.pt",
}

ckpt_path = ckpt_path_dict[model_type]

eval_tfms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_ds = ImageFolder(root="data/test", transform=eval_tfms)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=12, pin_memory=True)

num_classes = len(val_ds.classes)
cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)

def load_model(model_type):
    if model_type == "resnet":
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    elif model_type == "efficientnet":
        model = efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model
    elif model_type == "vit":
        model = vit_b_16(weights=None)
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)
        return model

model = load_model(model_type)

ckpt = torch.load(ckpt_path, map_location=device)
model.load_state_dict(ckpt["model"])
model.to(device)
model.eval()

with torch.inference_mode():
    for images, labels in val_loader:
        logits = model(images.to(device))
        preds = logits.argmax(1).cpu()
        for t, p in zip(labels, preds):
            cm[t, p] += 1

print("Confusion matrix:\n", cm.numpy())

cm_float = cm.float()
tp = cm_float.diag()
fp = cm_float.sum(dim=0) - tp
fn = cm_float.sum(dim=1) - tp

precision = tp / (tp + fp).clamp(min=1e-12)
recall = tp / (tp + fn).clamp(min=1e-12)
f1_per_class = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
accuracy = (cm.diag().sum().float() / cm.sum().float()).item()

support = cm_float.sum(dim=1)
present_mask = support > 0

macro_f1 = f1_per_class[present_mask].mean().item() if present_mask.any() else 0.0
weighted_f1 = (f1_per_class * support).sum() / support.sum().clamp(min=1e-12)
weighted_f1 = weighted_f1.item()

tp_total = tp.sum()
fp_total = fp.sum()
fn_total = fn.sum()
micro_f1 = (2 * tp_total) / (2 * tp_total + fp_total + fn_total + 1e-12)
micro_f1 = micro_f1.item()

print(f"Macro F1: {macro_f1:.3f}")
print(f"Micro F1: {micro_f1:.3f}")
print(f"Weighted F1: {weighted_f1:.3f}")
print(f"Accuracy: {accuracy:.3f}")
