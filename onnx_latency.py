import os, time
import torch
import torch.nn as nn
from torchvision.models import resnet18, efficientnet_b0, vit_b_16
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import onnx
import onnxruntime as ort
import numpy as np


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


model_cpu = load_model(model_type)
model_cpu.load_state_dict(state["model"])
model_cpu.eval().to("cpu")

dummy = torch.randn(32, 3, 224, 224, device="cpu")
torch.onnx.export(
    model_cpu,
    dummy,
    ckpt_path_dict[model_type].replace(".pt", ".onnx"),
    export_params=True,
    opset_version=18,
    do_constant_folding=True,
    input_names=["x"],
    output_names=["logits"],
)

providers = ["CUDAExecutionProvider"]
sess_options = ort.SessionOptions()
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session = ort.InferenceSession(ckpt_path_dict[model_type].replace(".pt", ".onnx"), providers=["CUDAExecutionProvider"])


input_name = session.get_inputs()[0].name

lat_list_onnx = []
for images, _ in val_loader:
    if images.size(0) != 32:
        continue
    np_in = images.numpy().astype("float32")
    t0 = time.perf_counter()
    _ = session.run(None, {input_name: np_in})
    t1 = time.perf_counter()
    lat_list_onnx.append((t1 - t0) * 1000.0)

mean_onnx_ms = sum(lat_list_onnx) / len(lat_list_onnx)

print(f"PyTorch mean batch latency: {mean_pt_ms:.3f} ms")
print(f"ONNX mean batch latency: {mean_onnx_ms:.3f} ms")
