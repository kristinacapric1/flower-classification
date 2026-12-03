from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    architecture: str
    pretrained: bool
    freeze_backbone: bool
    strong_augmentation: bool
    image_size: int = 160
    batch_size: int = 32
    epochs: int = 15
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    optimizer: str = "AdamW"
    num_classes: int = 5


EXPERIMENTS = {
    "cnn_3blocks_baseline": ExperimentConfig(
        name="cnn_3blocks_baseline",
        architecture="custom_cnn",
        pretrained=False,
        freeze_backbone=False,
        strong_augmentation=False
    ),

    "cnn_4blocks_strong_aug": ExperimentConfig(
        name="cnn_4blocks_strong_aug",
        architecture="custom_cnn",
        pretrained=False,
        freeze_backbone=False,
        strong_augmentation=True
    ),

    "resnet18_frozen": ExperimentConfig(
        name="resnet18_frozen",
        architecture="resnet18",
        pretrained=True,
        freeze_backbone=True,
        strong_augmentation=False,
        learning_rate=0.0005
    ),

    "resnet18_finetune": ExperimentConfig(
        name="resnet18_finetune",
        architecture="resnet18",
        pretrained=True,
        freeze_backbone=False,
        strong_augmentation=False,
        learning_rate=0.0001
    ),

    "mobilenetv2_frozen": ExperimentConfig(
        name="mobilenetv2_frozen",
        architecture="mobilenet_v2",
        pretrained=True,
        freeze_backbone=True,
        strong_augmentation=False,
        learning_rate=0.0005
    ),

    "mobilenetv2_finetune": ExperimentConfig(
        name="mobilenetv2_finetune",
        architecture="mobilenet_v2",
        pretrained=True,
        freeze_backbone=False,
        strong_augmentation=False,
        learning_rate=0.0001
    )
}


# Optimizacija hiperparametara: pretraga stope ucenja za najbolju konfiguraciju
# iz unakrsne validacije (resnet18_finetune, learning_rate = 0.0001).
# Sve ostalo (arhitektura, augmentacija, seed, foldovi) ostaje isto, pa je
# poredjenje upareno po foldovima.
HPARAM_SEARCH = {
    "resnet18_finetune_lr3e-4": ExperimentConfig(
        name="resnet18_finetune_lr3e-4",
        architecture="resnet18",
        pretrained=True,
        freeze_backbone=False,
        strong_augmentation=False,
        learning_rate=0.0003
    ),

    "resnet18_finetune_lr3e-5": ExperimentConfig(
        name="resnet18_finetune_lr3e-5",
        architecture="resnet18",
        pretrained=True,
        freeze_backbone=False,
        strong_augmentation=False,
        learning_rate=0.00003
    )
}


def get_experiment(name):
    if name in EXPERIMENTS:
        return EXPERIMENTS[name]
    if name in HPARAM_SEARCH:
        return HPARAM_SEARCH[name]
    raise ValueError(f"Nepoznata konfiguracija: {name}")


def get_hparam_search():
    return HPARAM_SEARCH


def get_all_experiments():
    return EXPERIMENTS


def config_to_dict(config):
    return asdict(config)
