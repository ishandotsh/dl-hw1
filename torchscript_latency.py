import os, time
import torch
import torch.nn as nn
from torchvision.models import resnet18, efficientnet_b0, vit_b_16
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

# model_type = "resnet"
# model_type = "efficientnet"
model_type = "vit"

ckpt_path_dict = {
    "resnet": "models/resnet/best_resnet_scratch.pt",
    "efficientnet": "models/efficientnet/best_efficientnet_scratch.pt",
    "vit": "models/vit/best_vit_scratch.pt",
}

DEVICE = "cuda"

eval_tfms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
val_ds = ImageFolder(root="data/val", transform=eval_tfms)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False,
                        num_workers=12, pin_memory=True)

num_classes = len(val_ds.classes)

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

state = torch.load(ckpt_path_dict[model_type], map_location="cpu")
model.load_state_dict(state["model"])
model.eval().to(DEVICE)

lat_list_pt = []
for images, _ in val_loader:
    if images.size(0) != 32:
        continue
    images = images.to(DEVICE, non_blocking=True)
    t0 = time.perf_counter()
    _ = model(images)
    if DEVICE.startswith("cuda"):
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    lat_list_pt.append((t1 - t0) * 1000.0)

mean_pt_ms = sum(lat_list_pt) / len(lat_list_pt)


ts_path = ckpt_path_dict[model_type].replace(".pt", "_ts.pt")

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



model_ts = load_model(model_type)
model_ts.load_state_dict(state["model"])
model_ts.eval().to(DEVICE)

dummy = torch.randn(32, 3, 224, 224, device=DEVICE)
ts = torch.jit.trace(model_ts, dummy, check_trace=False)
ts.save(ts_path)

ts_loaded = torch.jit.load(ts_path, map_location=DEVICE)
ts_loaded.eval()

lat_list_ts = []
for images, _ in val_loader:
    if images.size(0) != 32:
        continue
    images = images.to(DEVICE, non_blocking=True)
    t0 = time.perf_counter()
    _ = ts_loaded(images)
    if DEVICE.startswith("cuda"):
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    lat_list_ts.append((t1 - t0) * 1000.0)

mean_ts_ms = sum(lat_list_ts) / len(lat_list_ts)

print(f"PyTorch mean batch latency: {mean_pt_ms:.3f} ms")
print(f"TorchScript mean batch latency: {mean_ts_ms:.3f} ms")
