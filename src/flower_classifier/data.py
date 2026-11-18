from pathlib import Path

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLASS_NAMES = [
    "daisy",
    "dandelion",
    "roses",
    "sunflowers",
    "tulips"
]

CLASS_TO_INDEX = {
    name: index
    for index, name in enumerate(CLASS_NAMES)
}

INDEX_TO_CLASS = {
    index: name
    for name, index in CLASS_TO_INDEX.items()
}

IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def resolve_image_path(value):
    path = Path(str(value))

    if path.is_absolute() and path.exists():
        return path

    project_path = PROJECT_ROOT / path

    if project_path.exists():
        return project_path

    raw_path = PROJECT_ROOT / "data" / "raw" / "flower_photos" / path

    if raw_path.exists():
        return raw_path

    raise FileNotFoundError(
        f"Fotografija nije pronadjena: {value}"
    )


def find_column(df, candidates, description):
    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"Nije pronadjena kolona za {description}. "
        f"Dostupne kolone: {list(df.columns)}"
    )


def load_manifest(csv_path):
    csv_path = Path(csv_path)

    if not csv_path.is_absolute():
        csv_path = PROJECT_ROOT / csv_path

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Manifest nije pronadjen: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    path_column = find_column(
        df,
        ["path", "image_path", "filepath", "relative_path", "file_path"],
        "putanju fotografije"
    )

    class_column = find_column(
        df,
        ["class", "class_name", "label_name", "category"],
        "naziv klase"
    )

    df = df.copy()

    df["image_path"] = df[path_column].apply(resolve_image_path)
    df["class_name"] = df[class_column].astype(str)

    unknown_classes = sorted(
        set(df["class_name"]) - set(CLASS_NAMES)
    )

    if unknown_classes:
        raise ValueError(
            f"Nepoznate klase u manifestu: {unknown_classes}"
        )

    df["label"] = df["class_name"].map(CLASS_TO_INDEX)

    return df


def get_transforms(image_size=160, strong_augmentation=False):
    if strong_augmentation:

        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.65, 1.0)
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.15),
            transforms.RandomRotation(degrees=25),
            transforms.ColorJitter(
                brightness=0.25,
                contrast=0.25,
                saturation=0.25,
                hue=0.08
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
            transforms.RandomErasing(
                p=0.2,
                scale=(0.02, 0.12)
            )
        ])

    else:

        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.8, 1.0)
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=12),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD)
        ])

    validation_transform = transforms.Compose([
        transforms.Resize(
            int(image_size * 1.15)
        ),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGE_MEAN, IMAGE_STD)
    ])

    return train_transform, validation_transform


class FlowerDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image_path = Path(row["image_path"])
        label = int(row["label"])

        with Image.open(image_path) as image:
            image = image.convert("RGB")

            if self.transform is not None:
                image = self.transform(image)

        return image, label


def create_dataloader(
    dataframe,
    batch_size=32,
    image_size=160,
    training=False,
    strong_augmentation=False,
    num_workers=0
):

    train_transform, validation_transform = get_transforms(
        image_size=image_size,
        strong_augmentation=strong_augmentation
    )

    transform = (
        train_transform
        if training
        else validation_transform
    )

    dataset = FlowerDataset(
        dataframe=dataframe,
        transform=transform
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False
    )


def get_class_distribution(dataframe):
    distribution = (
        dataframe["class_name"]
        .value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
    )

    return distribution.to_dict()
