import torch
import numpy as np
import torch.nn as nn
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import open_clip

device = "cuda"

ckpt_path = "models/vlm/best_vlm_scratch.pt"

clip_model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32-quickgelu", pretrained="openai", device=device
)
for p in clip_model.parameters():
    p.requires_grad = False

eval_tfms = preprocess

val_ds = ImageFolder(root="data/test", transform=eval_tfms)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=12, pin_memory=True)

num_classes = len(val_ds.classes)
cm = torch.zeros(num_classes, num_classes, dtype=torch.int64)

class VLMClassifier(nn.Module):
    def __init__(self, clip_model, num_classes):
        super().__init__()
        self.clip = clip_model
        d = getattr(self.clip.visual, "output_dim", None)
        if d is None:
            with torch.no_grad():
                d = self.clip.encode_image(torch.randn(1, 3, 224, 224, device=device)).shape[-1]
        self.fc = nn.Linear(d, num_classes)
    def forward(self, x):
        with torch.no_grad():
            feats = self.clip.encode_image(x)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return self.fc(feats)

model = VLMClassifier(clip_model, num_classes).to(device)

ckpt = torch.load(ckpt_path, map_location=device)
model.load_state_dict(ckpt["model"], strict=True)
model.eval()

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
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
