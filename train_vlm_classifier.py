import os, math, time, random, csv
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import open_clip

device = "cuda"
seed = 1337

random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

clip_model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai", device=device)
for p in clip_model.parameters():
    p.requires_grad = False

train_tfms = preprocess
eval_tfms = preprocess

train_ds = ImageFolder(root="data/train", transform=train_tfms)
val_ds = ImageFolder(root="data/val",   transform=eval_tfms)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=12, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=12, pin_memory=True)

num_classes = len(train_ds.classes)

class VLMClassifier(nn.Module):
    def __init__(self, clip_model, num_classes):
        super().__init__()
        self.clip = clip_model
        with torch.no_grad():
            d = self.clip.encode_image(torch.randn(1,3,224,224, device=device)).shape[-1]
        self.fc = nn.Linear(d, num_classes)
    def forward(self, x):
        with torch.no_grad():
            feats = self.clip.encode_image(x)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return self.fc(feats)

model = VLMClassifier(clip_model, num_classes)
model.to(device)

criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = optim.AdamW(model.fc.parameters(), lr=3e-4, weight_decay=1e-2)

epochs = 50

best_acc = 0.0
global_step = 0


@torch.inference_mode()
def evaluate(model, val_loader, device, criterion):
    model.eval()
    loss_sum = 0.0
    n_samples = 0
    top1_correct = 0.0
    top5_correct = 0.0

    for images, labels in val_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        bsz = labels.size(0)
        n_samples += bsz
        loss_sum += loss.item() * bsz

        c1, c5 = topk_correct(logits, labels, ks=(1, 5))
        top1_correct += c1
        top5_correct += c5

    avg_loss = loss_sum / n_samples
    top1 = top1_correct / n_samples
    top5 = top5_correct / n_samples
    return avg_loss, top1, top5

def topk_correct(logits: torch.Tensor, targets: torch.Tensor, ks=(1, 5)):
    maxk = max(ks)
    with torch.no_grad():
        _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1))
        out = []
        for k in ks:
            out.append(correct[:k].any(dim=0).float().sum().item())
        return out

log_dir = "models/vlm"
log_path = os.path.join(log_dir, "training_log.csv")

with open(log_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "epoch",
        "train_loss",
        "train_top1",
        "train_top5",
        "val_loss",
        "val_top1",
        "val_top5",
        "lr",
        "overfit_indicator_loss_diff",
        "generalization_gap_acc_diff"
    ])


for epoch in range(epochs):
    model.train()
    t0 = time.time()

    train_loss_running = 0.0
    train_top1_correct = 0.0
    train_top5_correct = 0.0
    train_seen = 0

    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        bsz = labels.size(0)
        train_seen += bsz
        train_loss_running += loss.item() * bsz

        c1, c5 = topk_correct(logits, labels, ks=(1, 5))
        train_top1_correct += c1
        train_top5_correct += c5

        global_step += 1

    train_loss = train_loss_running / train_seen
    train_top1 = train_top1_correct / train_seen
    train_top5 = train_top5_correct / train_seen

    val_loss, val_top1, val_top5 = evaluate(model, val_loader, device, criterion)

    lr = optimizer.param_groups[0]["lr"]

    overfit_indicator = train_loss - val_loss
    generalization_gap = train_top1 - val_top1

    print(
        f"Epoch {epoch+1}/{epochs} "
        f"train_loss={train_loss:.4f} "
        f"train_top1={train_top1:.4f} "
        f"train_top5={train_top5:.4f} "
        f"val_loss={val_loss:.4f} "
        f"val_top1={val_top1:.4f} "
        f"val_top5={val_top5:.4f} "
        f"lr={lr:.6f} "
        f"epoch_time={time.time()-t0:.1f}s"
    )

    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            epoch + 1,
            f"{train_loss:.6f}",
            f"{train_top1:.6f}",
            f"{train_top5:.6f}",
            f"{val_loss:.6f}",
            f"{val_top1:.6f}",
            f"{val_top5:.6f}",
            f"{lr:.8f}",
            f"{overfit_indicator:.6f}",
            f"{generalization_gap:.6f}",
        ])

    if val_top1 > best_acc:
        best_acc = val_top1
        torch.save(
            {
                "model": model.state_dict(),
                "acc": best_acc,
                "epoch": epoch + 1,
            },
            os.path.join(log_dir, "best_vlm_scratch.pt"),
        )
