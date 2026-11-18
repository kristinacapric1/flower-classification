from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = PROJECT_ROOT / "artifacts" / "pretrained"


class CustomCNN(nn.Module):
    def __init__(self, num_classes=5, strong=False):
        super().__init__()

        # Osnovna konfiguracija ima 3 bloka,
        # a prosirena konfiguracija ima 4 bloka.
        channels = (
            [3, 32, 64, 128, 256]
            if strong
            else [3, 32, 64, 128]
        )

        layers = []

        for index in range(len(channels) - 1):
            layers.extend([
                nn.Conv2d(
                    channels[index],
                    channels[index + 1],
                    kernel_size=3,
                    padding=1
                ),
                nn.BatchNorm2d(channels[index + 1]),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2)
            ])

        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        final_channels = channels[-1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4 if strong else 0.3),
            nn.Linear(final_channels, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def load_local_weights(model, filename):
    weights_path = WEIGHTS_DIR / filename

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Nedostaju prethodno istrenirane tezine: {weights_path}"
        )

    state_dict = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)

    print(f"Ucitane lokalne tezine: {filename}")

    return model


def build_model(config):
    name = config.architecture
    num_classes = config.num_classes

    if name == "custom_cnn":
        model = CustomCNN(
            num_classes=num_classes,
            strong=config.strong_augmentation
        )

    elif name == "resnet18":
        model = models.resnet18(weights=None)

        if config.pretrained:
            model = load_local_weights(
                model,
                "resnet18-f37072fd.pth"
            )

        if config.freeze_backbone:
            for parameter in model.parameters():
                parameter.requires_grad = False

        input_features = model.fc.in_features
        model.fc = nn.Linear(input_features, num_classes)

    elif name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=None)

        if config.pretrained:
            model = load_local_weights(
                model,
                "mobilenet_v2-7ebf99e0.pth"
            )

        if config.freeze_backbone:
            for parameter in model.parameters():
                parameter.requires_grad = False

        input_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(
            input_features,
            num_classes
        )

    else:
        raise ValueError(f"Nepoznata arhitektura: {name}")

    return model


def count_parameters(model):
    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": total - trainable
    }


def get_model_size_mb(model):
    import io

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)

    return buffer.getbuffer().nbytes / (1024 ** 2)
