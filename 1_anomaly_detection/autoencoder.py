import random

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("module://matplotlib-backend-sixel")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchsummary import summary
from torchvision import datasets, transforms
from tqdm import tqdm

# transforms
transform = transforms.Compose(
    [
        transforms.ToTensor(),
    ]
)

PATH_TRAIN = "../datasets/mvtec_anomaly_dataset/train/"

train_dataset = datasets.ImageFolder(root=PATH_TRAIN, transform=transform)

PATH_TEST = "../datasets/mvtec_anomaly_dataset/test/"

test_dataset = datasets.ImageFolder(root=PATH_TEST, transform=transform)

print(f"Train dataset size: {len(train_dataset)}")
print(f"Test dataset size: {len(test_dataset)}")

print(f"Categories: {test_dataset.class_to_idx}")

idx_to_class = {v: k for k, v in test_dataset.class_to_idx.items()}

idx = random.sample(range(len(test_dataset)), 6)

# show Images

fig, ax = plt.subplots(2, 3, figsize=(20, 8))
for i in range(6):
    img, lbl = test_dataset[idx[i]]
    ax[i // 3, i % 3].imshow(img.permute(1, 2, 0))

    ax[i // 3, i % 3].set_title(f"Label: {idx_to_class[lbl]}")
    ax[i // 3, i % 3].axis("off")
plt.tight_layout(w_pad=0.5)
plt.show(block=False)
print("\n")

print(img.shape)
print(img.min(), img.max())


# Autoencoder architecture
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=4),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=4),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 256, kernel_size=3),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=5, stride=2, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 3, kernel_size=5, stride=2, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


DEVICE = str(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
NUM_EPOCHS = 10

print(f"Using device: {DEVICE}")

model = Autoencoder().to(device=DEVICE)
summary(model, input_size=(3, 224, 224))

# Create train data loader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Loss function

loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
model.train()

# train loop
for epoch in range(NUM_EPOCHS):
    loss_acumulator = 0.0
    epoch_losses = []
    train_progress = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}/{NUM_EPOCHS}")
    for imgs, _ in train_progress:
        imgs = imgs.to(device=DEVICE)

        # generate predictions and compute loss
        preds = model(imgs)
        loss = loss_fn(preds, imgs)  # reconstructed image

        # update parameters
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_losses.append(loss.item() * imgs.size(0))
        train_progress.set_postfix(
            {"Loss": f"{loss.item():.6}", "Avg Loss": f"{np.mean(epoch_losses):.6}"}
        )

# test reconstruct image
print(test_dataset.class_to_idx)

img_norm, lbl_norm = test_dataset[600]
img_anom, lbl_anom = test_dataset[0]

print(lbl_norm)
print(lbl_anom)

img_norm = img_norm.unsqueeze(0).to(DEVICE)
img_anom = img_anom.unsqueeze(0).to(DEVICE)

recon_norm = model(img_norm)
recon_anom = model(img_anom)

# fig, ax = plt.subplots(2, 2, figsize=(20, 8))
# ax[0, 0].imshow(img_norm.squeeze().permute(1, 2, 0).cpu().numpy())
# ax[0, 1].imshow(recon_norm.squeeze().permute(1, 2, 0).detach().cpu().numpy())
# ax[0, 0].set_title("Normal - original")
# ax[0, 1].set_title("Normal - Recontructed")
#
# ax[1, 0].imshow(img_anom.squeeze().permute(1, 2, 0).cpu().numpy())
# ax[1, 1].imshow(recon_anom.squeeze().permute(1, 2, 0).detach().cpu().numpy())
# ax[1, 0].set_title("Anomaly - original")
# ax[1, 1].set_title("Anomaly - Recontructed")
#
# for i in range(2):
#     for j in range(2):
#         ax[i, j].axis("off")
# plt.tight_layout()
# plt.show(block=False)
print("\n")

fig, ax = plt.subplots(2, 2, figsize=(20, 8))
ax[0, 0].imshow(img_norm.squeeze()[:, :-10, :-10].permute(1, 2, 0).cpu().numpy())
ax[0, 1].imshow(
    recon_norm.squeeze()[:, :-10, :-10].permute(1, 2, 0).detach().cpu().numpy()
)
ax[0, 0].set_title("Normal - original")
ax[0, 1].set_title("Normal - Recontructed")

ax[1, 0].imshow(img_anom.squeeze()[:, :-10, :-10].permute(1, 2, 0).cpu().numpy())
ax[1, 1].imshow(
    recon_anom.squeeze()[:, :-10, :-10].permute(1, 2, 0).detach().cpu().numpy()
)
ax[1, 0].set_title("Anomaly - original")
ax[1, 1].set_title("Anomaly - Recontructed")

for i in range(2):
    for j in range(2):
        ax[i, j].axis("off")
plt.tight_layout()
plt.show(block=False)
print("\n")

test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
model.eval()  # mode inference

categories = []
errors = []

with torch.no_grad():
    test_progress = tqdm(test_loader, desc="Test progress...")
    for img, label in test_progress:
        img = img.to(DEVICE)
        pred = model(img)
        loss = F.mse_loss(
            pred[:, :, :-10, :-10], img[:, :, :-10, :-10], reduction="mean"
        ).item()
        errors.append(loss)
        categories.append(label.item())  # 0 = good, 1 = anomaly

errors = np.array(errors)
categories = np.array(categories)

plt.figure(figsize=(20, 8))
plt.hist(errors[categories == 0], bins=50, alpha=0.5, label="good")
plt.hist(errors[categories == 1], bins=50, alpha=0.5, label="anomaly")
plt.legend()
plt.title("Reconstructed losses distribution")
plt.xlabel("MSE")
plt.ylabel("Count")
plt.tight_layout()
plt.show(block=False)
print("\n")


def calculate_anomaly_map(img: torch.Tensor, rec: torch.Tensor):
    diff_q = (img - rec) ** 2  # 224x224x3
    return torch.max(diff_q, dim=1)[0]  # 224x224


# normal and anomaly
img_norm, lbl_norm = test_dataset[600]
img_anom, lbl_anom = test_dataset[0]

# reconstructed
img_norm = img_norm.unsqueeze(0).to(DEVICE)
img_anom = img_anom.unsqueeze(0).to(DEVICE)

recon_norm = model(img_norm)
recon_anom = model(img_anom)

# calculate anomaly map

map_norm = calculate_anomaly_map(img_norm, recon_norm)[:, :-10, :-10]
map_anom = calculate_anomaly_map(img_anom, recon_anom)[:, :-10, :-10]

# calculate mean of each anomaly map

map_norm_mean = torch.mean(map_norm)
map_norm_mean = torch.mean(map_anom)


fig, ax = plt.subplots(2, 2, figsize=(20, 8))
ax[0, 0].imshow(img_norm[0].permute(1, 2, 0).cpu().numpy())
ax[0, 1].imshow(
    map_norm[0].detach().cpu().numpy(),
    cmap="jet",
    vmax=map_norm.max(),
    vmin=map_norm.min(),
)
ax[0, 0].set_title("Normal - original")
ax[0, 1].set_title("Normal - Anomaly map - mean")

ax[1, 0].imshow(img_anom[0].permute(1, 2, 0).cpu().numpy())
ax[1, 1].imshow(
    map_anom[0].detach().cpu().numpy(),
    cmap="jet",
    vmax=map_anom.max(),
    vmin=map_anom.min(),
)
ax[1, 0].set_title("Anomaly - original")
ax[1, 1].set_title("Anomaly - Anomaly map - mean")

for i in range(2):
    for j in range(2):
        ax[i, j].axis("off")
plt.tight_layout()
plt.show(block=False)
print("\n")

# construt the distributions using this metric to calulate errors

# test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
# model.eval()

# generate predictions
categories = []
errors = []
with torch.no_grad():
    test_progress = tqdm(test_loader, desc="Test progress...")
    for img, label in test_progress:
        img = img.to(DEVICE)
        pred = model(img)

        anom_map = calculate_anomaly_map(img, pred)[:, :-10, :-10]
        loss = anom_map.mean().item()

        errors.append(loss)
        categories.append(label.item())  # 0 = good, 1 = anomaly

errors = np.array(errors)
categories = np.array(categories)

plt.figure(figsize=(20, 8))
plt.hist(errors[categories == 0], bins=50, alpha=0.5, label="good")
plt.hist(errors[categories == 1], bins=50, alpha=0.5, label="anomaly")
plt.legend()
plt.title("Reconstructed losses distribution")
plt.xlabel("MSE")
plt.ylabel("Count")
plt.tight_layout()
plt.show(block=False)
print("\n")
