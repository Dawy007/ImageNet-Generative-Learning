
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE

from src.data.dataset import load_npz, to_tensor
from src.models.autoencoder import Autoencoder


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "imagenet10_64_rgb.npz"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "results"
    / "ae"
    / "checkpoints"
    / "ae_z256_last.pt"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "ae"
    / "latent_analysis"
)

LATENT_DIM = 256
BATCH_SIZE = 128
RANDOM_STATE = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading dataset...")

data = load_npz(str(DATASET_PATH))

# Extract validation images
x_val = data.x_trainval[data.val_idx]

# Extract corresponding validation labels
y_val = data.y_trainval[data.val_idx]

print("Dataset loaded successfully.")
print("Number of validation images:", len(x_val))
print("Number of validation labels:", len(y_val))

# Check that images and labels correspond
assert len(x_val) == len(y_val), (
    "Number of images and labels does not match!"
)


# ============================================================
# 3. LOAD TRAINED AUTOENCODER
# ============================================================

print("\nLoading trained Autoencoder...")

model = Autoencoder(
    latent_dim=LATENT_DIM,
    input_channels=3
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model"])

model = model.to(DEVICE)
model.eval()

print("Autoencoder loaded successfully.")
print("Device:", DEVICE)
print("Latent dimension:", LATENT_DIM)


# ============================================================
# 4. EXTRACT LATENT VECTORS
# ============================================================

print("\nExtracting latent vectors...")

latent_vectors = []

with torch.no_grad():

    for start in range(0, len(x_val), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(x_val))

        batch_images = x_val[start:end]

        # Convert images from NHWC uint8 to NCHW float32
        images_tensor = to_tensor(
            batch_images,
            device=DEVICE
        )

        # Encode images into latent vectors
        z = model.encode(images_tensor)

        latent_vectors.append(
            z.cpu().numpy()
        )

latent_vectors = np.concatenate(
    latent_vectors,
    axis=0
)

print("Latent extraction completed.")
print("Latent vectors shape:", latent_vectors.shape)


# ============================================================
# 5. APPLY t-SNE
# ============================================================

print("\nApplying t-SNE...")

tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate="auto",
    init="pca",
    max_iter=1000,
    random_state=RANDOM_STATE
)

latent_2d = tsne.fit_transform(latent_vectors)

print("t-SNE completed.")
print("2D coordinates shape:", latent_2d.shape)


# ============================================================
# 6. SAVE LATENT VECTORS AND t-SNE RESULTS
# ============================================================

print("\nSaving results...")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Save original 256-dimensional latent vectors
np.save(
    OUTPUT_DIR / "latent_vectors.npy",
    latent_vectors
)

# Save 2D t-SNE coordinates
np.save(
    OUTPUT_DIR / "tsne_coordinates.npy",
    latent_2d
)

# Save coordinates with their corresponding class labels
results = np.column_stack(
    (latent_2d, y_val)
)

np.savetxt(
    OUTPUT_DIR / "tsne_coordinates.csv",
    results,
    delimiter=",",
    header="TSNE_1,TSNE_2,Class_Label",
    comments="",
    fmt=["%.6f", "%.6f", "%d"]
)

print("Files saved successfully.")


# ============================================================
# 7. VISUALIZE LATENT SPACE USING CLASS LABELS
# ============================================================

print("\nGenerating labeled t-SNE visualization...")

plt.figure(figsize=(12, 9))

scatter = plt.scatter(
    latent_2d[:, 0],
    latent_2d[:, 1],
    c=y_val,
    cmap="tab10",
    s=12,
    alpha=0.7
)

# Colorbar showing the numerical class labels
unique_labels = np.unique(y_val)

cbar = plt.colorbar(
    scatter,
    ticks=unique_labels
)

cbar.set_label("Class Label")

plt.title(
    "Autoencoder Latent Space Visualization (t-SNE)"
)

plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")

plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "tsne_latent_space_labeled.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 8. FINAL INFORMATION
# ============================================================

print("\n" + "=" * 55)
print("STEP 3.1 COMPLETED SUCCESSFULLY!")
print("=" * 55)

print("Validation images:", len(x_val))
print("Latent dimension:", LATENT_DIM)
print("Number of classes:", len(unique_labels))

print("\nResults saved in:")
print(OUTPUT_DIR)

print("\nGenerated files:")
print("- latent_vectors.npy")
print("- tsne_coordinates.npy")
print("- tsne_coordinates.csv")
print("- tsne_latent_space_labeled.png")
