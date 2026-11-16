import os
import pandas as pd
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# Config
DATA_DIR = "Data"
TRAIN_DIR = os.path.join(DATA_DIR, "data")
TEST_DIR = os.path.join(DATA_DIR, "test")
LABELS_FILE = os.path.join(DATA_DIR, "labels.csv")
TEST_FILE = os.path.join(DATA_DIR, "test.csv")
IMG_SIZE = 224
BATCH_SIZE = 32

# Check if the files exist
print("Train folder:", os.path.exists(TRAIN_DIR))
print("Test folder:", os.path.exists(TEST_DIR))
print("labels.csv:", os.path.exists(LABELS_FILE))
print("test.csv:", os.path.exists(TEST_FILE))

labels_df = pd.read_csv(LABELS_FILE)
test_df = pd.read_csv(TEST_FILE)

print("\nTraining samples:", len(labels_df))
print("Test samples:", len(test_df))

print("\nClasses:")
print(labels_df["label"].unique())

print("\nClass distribution:")
print(labels_df["label"].value_counts())


# Split the dataset
train_df, val_df = train_test_split(labels_df, test_size=0.20, random_state=42, stratify=labels_df["label"])

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

print("Train images:", len(train_df))
print("Validation images:", len(val_df))


# map label to index
CLASSES = ['river', 'dense_residential', 'farmland', 'medium_residential', 'sparse_residential',
           'storage_tanks', 'forest', 'harbor', 'beach','parking_lot', 'baseball_field']

class_to_idx = {class_name: index for index, class_name in enumerate(CLASSES)}
idx_to_class = {index: class_name for class_name, index in class_to_idx.items()}
print(class_to_idx)


# Image transformations
train_transform = transforms.Compose([

    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([

    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
]) # We dont want random changes in validation because we want a consistent measurement of model performance


class OverheadDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image_id = row["image_id"]
        label = row["label"]

        image_path = os.path.join(self.image_dir, image_id + ".jpg")
        image = Image.open(image_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)

        label = class_to_idx[label]

        return image, label


train_dataset = OverheadDataset(
    dataframe=train_df,
    image_dir=TRAIN_DIR,
    transform=train_transform
)

val_dataset = OverheadDataset(
    dataframe=val_df,
    image_dir=TRAIN_DIR,
    transform=val_transform
)

# DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# # test 1 image
# image, label = train_dataset[0]

# print("Image shape:", image.shape)
# print("Label:", label)
# print("Class:", idx_to_class[label])

# # test the loaders
# images, labels = next(iter(train_loader))

# print("Images shape:", images.shape)
# print("Labels shape:", labels.shape)


# Visualize an augmented batch
images, labels = next(iter(train_loader))
fig, axes = plt.subplots(3, 4, figsize=(10, 8))
axes = axes.flatten()

for i in range(12):

    image = images[i].permute(1, 2, 0).numpy()

    # Undo normalization for visualization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = image * std + mean
    image = np.clip(image, 0, 1)

    axes[i].imshow(image)
    axes[i].set_title(idx_to_class[labels[i].item()])
    axes[i].axis("off")

plt.tight_layout()
plt.show()


# Models

