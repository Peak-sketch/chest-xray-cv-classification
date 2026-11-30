import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from torchvision.datasets import ImageFolder

train_dataset = ImageFolder("data/raw/train")
val_dataset = ImageFolder("data/raw/val")

train_counts = np.bincount(train_dataset.targets)
val_counts = np.bincount(val_dataset.targets)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

sns.barplot(x=train_dataset.classes, y=train_counts, ax=ax[0])

ax[0].set_title("Train data")
ax[0].set_ylabel("Number of Images")

sns.barplot(x=val_dataset.classes, y=val_counts, ax=ax[1])

ax[1].set_title("Validation data")
ax[1].set_ylabel("Number of Images")

plt.tight_layout()
plt.show()