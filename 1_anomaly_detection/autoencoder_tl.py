import os
import random

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("module://matplotlib-backend-sixel")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from torchsummary import summary
from torchvision import datasets, transforms
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.models.feature_extraction import create_feature_extractor
from tqdm import tqdm

# transforms
transform = transforms.Compose(
    [
        transforms.ToTensor(),
    ]
)

PATH_TRAIN = "./datasets/mvtec_anomaly_dataset/train/"

train_dataset = datasets.ImageFolder(root=PATH_TRAIN, transform=transform)

PATH_TEST = "./datasets/mvtec_anomaly_dataset/test/"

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


DEVICE = str(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
resnet = resnet50(weights=ResNet50_Weights.DEFAULT).to(DEVICE)

summary(resnet, input_size=(3, 224, 224))

# layers of interest
return_nodes = {"layer2": "feature_layer2", "layer3": "feature_layer3"}

# feature extraction
resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(DEVICE)
resnet.eval()

feature_extractor = create_feature_extractor(resnet, return_nodes=return_nodes)

# simulate input
x = torch.randn(1, 3, 224, 224).to(DEVICE)
with torch.no_grad():
    features = feature_extractor(x)

print(features["feature_layer2"].shape)
print(features["feature_layer3"].shape)


class Extractor(nn.Module):
    def __init__(self):
        super().__init__()

        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        resnet.eval()
        return_nodes = {"layer2": "feature_layer2", "layer3": "feature_layer3"}
        self.feature_extractor = create_feature_extractor(
            resnet, return_nodes=return_nodes
        )

        # layer pooling (homogenize features)
        self.smoothing_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)

        # output fields
        self.fields_output = list(return_nodes.values())  # layer2, layer3

    def forward(self, x):
        # extract features
        features = self.feature_extractor(x)

        features = [features[key] for key in self.fields_output]

        # smoothing features to homogenize
        feature_smooth = [self.smoothing_pool(feat) for feat in features]

        # height and width of first feature
        feat_h, feat_w = feature_smooth[0].shape[-2:]

        # adjust size of second feature to 1024xfeat_hxfeat_w (1024x28x28)
        resizer = nn.AdaptiveAvgPool2d((feat_h, feat_w))

        # combine features applying resize
        features_res = [resizer(feat) for feat in feature_smooth]

        # concat features
        return torch.cat(features_res, dim=1)


# test of the above
x = torch.randn(1, 3, 224, 224).to(DEVICE)
model = Extractor().to(DEVICE)
features = model(x)
print(f"output size {features.shape}")


class AutoencoderFeatures(nn.Module):
    def __init__(self, in_channels=1536, latent_dim=50):
        super().__init__()
        # Define number of intermediate channels
        channels_1 = (in_channels + 2 * latent_dim) // 2  # 818
        channels_2 = 2 * latent_dim  # 100

        # compress tensor of features from 1536 to 50 channels
        self.encoder = nn.Sequential(
            # layer 1
            nn.Conv2d(in_channels, channels_1, kernel_size=1),
            nn.BatchNorm2d(channels_1),
            nn.ReLU(inplace=True),
            # layer 2
            nn.Conv2d(channels_1, channels_2, kernel_size=1),
            nn.BatchNorm2d(channels_2),
            nn.ReLU(inplace=True),
            # Bottleneck
            nn.Conv2d(channels_2, latent_dim, kernel_size=1),
        )

        self.decoder = nn.Sequential(
            # layer 1
            nn.Conv2d(latent_dim, channels_2, kernel_size=1),
            nn.BatchNorm2d(channels_2),
            nn.ReLU(inplace=True),
            # layer 2
            nn.Conv2d(channels_2, channels_1, kernel_size=1),
            nn.BatchNorm2d(channels_1),
            nn.ReLU(inplace=True),
            # layer 3
            # output reconstructed (the ativation function is
            # not utilised due to the potential for negative
            # values in the features)
            nn.Conv2d(channels_1, in_channels, kernel_size=1),
        )

    def forward(self, x):
        x = self.encoder(x)
        return self.decoder(x)


x = torch.randn(1, 1536, 28, 28).to(DEVICE)
print(f"Size of input: {x.shape}")
model = AutoencoderFeatures().to(DEVICE)
features = model(x)
print(f"Size of output: {features.shape}")

# show model
summary(model, input_size=(1536, 28, 28))

extractor = Extractor().to(DEVICE)
autoencoder = AutoencoderFeatures().to(DEVICE)

# hiperparameters
NUM_EPOCHS = 100
BATCH_SIZE = 16
LR = 1e-3

# loss function and optimizer
loss_fn = torch.nn.MSELoss()
optimizer = torch.optim.Adam(autoencoder.parameters(), lr=LR)

# DataLoader
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

OUTPUT_DIR = "./chekpoints"
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"output dir: {OUTPUT_DIR}")

# find best loss
best_loss = float("inf")

# train loop
train_losses = []
for epoch in range(NUM_EPOCHS):
    epoch_losses = []
    train_progress = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}")
    for imgs, _ in train_progress:
        imgs = imgs.to(DEVICE)

        # extract features without train extractor
        with torch.no_grad():
            features = extractor(imgs)

        # pass features to autoencoder
        output = autoencoder(features)

        # compute loss
        loss = loss_fn(output, features)

        # update parameters of autoencoder
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_losses.append(loss.item())
        train_progress.set_postfix(
            {"Loss": f"{loss.item():.6}", "Avg Loss": f"{np.mean(epoch_losses):.6}"}
        )

    avg_train_loss = np.mean(epoch_losses) if epoch_losses else float("inf")
    train_losses.append(avg_train_loss)
    print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
    print(f"    Training Loss: {avg_train_loss:.6f}")

    if avg_train_loss < best_loss:
        best_loss = avg_train_loss

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": autoencoder.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": best_loss,
            },
            os.path.join(OUTPUT_DIR, "best_model.pth"),
        )


# test
extractor = Extractor().to(DEVICE)
autoencoder = AutoencoderFeatures().to(DEVICE)

# load best model
checkpoint = torch.load(os.path.join(OUTPUT_DIR, "best_model.pth"), weights_only=False)
autoencoder.load_state_dict(checkpoint["model_state_dict"])


def calculate_anomaly_map(
    images: torch.Tensor, extractor: nn.Module, autoencoder: nn.Module
):
    extractor.eval()
    autoencoder.eval()

    # calculate features with extractor and reconstructed features with autoencoder
    with torch.no_grad():
        features = extractor(images)
        recon = autoencoder(features)

    error_q = (features - recon) ** 2
    map_error = torch.mean(error_q, dim=1).unsqueeze(0)

    # resize to the size of the image original (224x224)
    return F.interpolate(map_error, size=(224, 224), mode="bilinear")


def calculate_error_top10(map: torch.Tensor):
    # flatten map and sort in ascending order
    flatten_map = map.view(-1)
    flatten_map, _ = torch.sort(flatten_map, descending=True)

    return torch.mean(flatten_map[:10])


# test with one normal image and anomaly image
img_norm, lbl_norm = test_dataset[600]
img_anom, lbl_anom = test_dataset[0]

# concat
batch_imgs = torch.cat(
    [img_norm.unsqueeze(0).to(DEVICE), img_anom.unsqueeze(0).to(DEVICE)], dim=0
)

# get maps
maps = calculate_anomaly_map(batch_imgs, extractor, autoencoder)
print(maps.shape)

# errors asociate
error_top10_norm = calculate_error_top10(maps[0, 0, :, :])
error_top10_anom = calculate_error_top10(maps[0, 1, :, :])

print(f"Error top-10 normal = {error_top10_norm}")
print(f"Error top-10 anomaly = {error_top10_anom}")

map_norm = maps[0, 0, :, :].cpu().numpy()
map_anom = maps[0, 1, :, :].cpu().numpy()

fig, ax = plt.subplots(2, 2, figsize=(20, 8))
ax[0, 0].imshow(img_norm.permute(1, 2, 0))
ax[0, 0].set_title("Normal - original")

im_norm = ax[0, 1].imshow(
    map_norm,
    cmap="jet",
    vmax=map_norm.max(),
    vmin=map_norm.min(),
)
ax[0, 1].set_title("Normal - Anomaly map - top-10")
fig.colorbar(im_norm, ax=ax[0, 1])

ax[1, 0].imshow(img_anom.permute(1, 2, 0))
ax[1, 0].set_title("Anomaly - original")

im_anom = ax[1, 1].imshow(
    map_anom,
    cmap="jet",
    vmax=map_anom.max(),
    vmin=map_anom.min(),
)
ax[1, 1].set_title("Anomaly - Anomaly map - top-10")
fig.colorbar(im_anom, ax=ax[1, 1])

for i in range(2):
    for j in range(2):
        ax[i, j].axis("off")
plt.tight_layout()
plt.show(block=False)
print("\n")

print(test_dataset.class_to_idx)
cat_neg = test_dataset.class_to_idx["good"]
cat_pos = test_dataset.class_to_idx["anomaly"]

print(cat_neg, cat_pos)

# histograms

test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

categories = []
errors = []

for img, lbl in tqdm(test_loader):
    img = img.to(DEVICE)
    map = calculate_anomaly_map(img, extractor, autoencoder)
    error_top10 = calculate_error_top10(map)

    errors.append(error_top10.item())
    categories.append(lbl.item())

errors_np = np.array(errors)
categories_np = np.array(categories)

plt.figure(figsize=(20, 8))
plt.hist(
    errors_np[categories_np == cat_neg], bins=50, alpha=0.5, label=idx_to_class[cat_neg]
)
plt.hist(
    errors_np[categories_np == cat_pos], bins=50, alpha=0.5, label=idx_to_class[cat_pos]
)
plt.legend(loc="upper right")
plt.title("Reconstructed losses distribution")
plt.xlabel("MSE")
plt.ylabel("Count")
plt.tight_layout()
plt.show(block=False)
print("\n")

# find best threshold

threshold_min = np.mean(errors_np[categories_np == cat_neg]) + 1 * np.std(
    errors_np[categories_np == cat_neg]
)
threshold_max = np.mean(errors_np[categories_np == cat_neg]) + 5 * np.std(
    errors_np[categories_np == cat_neg]
)

print(f"threshold min: {threshold_min}")
print(f"threshold_max: {threshold_max}")

thresholds = np.linspace(threshold_min, threshold_max, 20)

scores = []
for threshold in thresholds:
    y_pred = [cat_neg if error < threshold else cat_pos for error in errors_np]
    y_pred = np.array(y_pred)
    scores.append(f1_score(categories, y_pred, pos_label=cat_pos))

# choose best threshold
b_idx = np.argmax(scores)
b_threshold = thresholds[b_idx]
b_f1 = scores[b_idx]

print(f"Best threshold: {b_threshold:.4f}")
print(f"Best F1 score : {b_f1:.4f}")

y_pred = [cat_neg if error < b_threshold else cat_pos for error in errors_np]
precission = precision_score(categories, y_pred, pos_label=cat_pos)
recall = recall_score(categories, y_pred, pos_label=cat_pos)

print(f"Precission: {precission:.2f}")
print(f"Recall: {recall:.2f}")
