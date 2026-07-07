# guardar como make_grid.py en la raíz del proyecto
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

def sample_images(folder, n=4):
    files = list(Path(folder).rglob("*.jpg")) + list(Path(folder).rglob("*.png"))
    return files[:n]

sources = {
    "Real": "/srv/datasets/imagenes/UTKFace/utkface_aligned_cropped/UTKFace",
    "CAE": "data/generated/cae",
    "VAE": "data/generated/vae",
    "GAN": "data/generated/gan",
}

fig, axes = plt.subplots(len(sources), 4, figsize=(12, 12))
for row, (name, folder) in enumerate(sources.items()):
    imgs = sample_images(folder)
    for col in range(4):
        ax = axes[row][col]
        if col < len(imgs):
            ax.imshow(Image.open(imgs[col]))
        ax.axis("off")
        if col == 0:
            ax.set_ylabel(name, fontsize=14)
    axes[row][0].set_title(name, fontsize=14, loc="left")

plt.tight_layout()
plt.savefig("outputs/figures/comparacion_visual.png", dpi=150)
print("Guardado en outputs/figures/comparacion_visual.png")
