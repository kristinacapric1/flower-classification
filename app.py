import os
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageOps


# Putanja je relativna u odnosu na glavni direktorijum projekta.
# U Docker kontejneru se zadaje promenljivom okruzenja FLOWER_MODEL_PATH.
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = (
    PROJECT_DIR
    / "artifacts"
    / "final_runs"
    / "resnet18_finetune"
    / "fold_1"
    / "best_model.pth"
)
MODEL_PATH = Path(os.environ.get("FLOWER_MODEL_PATH", DEFAULT_MODEL_PATH))

# Prag ispod kog aplikacija upozorava da model nije siguran u odgovor.
LOW_CONFIDENCE = 0.60

# Rezultat ovog modela (fold 1) na nezavisnom test skupu od 550 fotografija
# (artifacts/test_evaluation/resnet18_finetune/fold_1/summary.json).
TEST_ACCURACY = 0.9473
TEST_MACRO_F1 = 0.9455

IMAGE_SIZE = 160
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)

DEFAULT_CLASSES = [
    "daisy",
    "dandelion",
    "roses",
    "sunflowers",
    "tulips",
]

CLASS_LABELS_SR = {
    "daisy": "Bela rada",
    "dandelion": "Maslačak",
    "roses": "Ruže",
    "sunflowers": "Suncokret",
    "tulips": "Lale",
}

CLASS_EMOJI = {
    "daisy": "🌼",
    "dandelion": "🌻",
    "roses": "🌹",
    "sunflowers": "🌻",
    "tulips": "🌷",
}

# Ista obrada kao u validacionom delu projekta:
# Resize(184), CenterCrop(160), ToTensor i ImageNet normalizacija.
INFERENCE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(int(IMAGE_SIZE * 1.15)),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
    ]
)


@st.cache_resource(show_spinner="Učitavanje istreniranog modela...")
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model nije pronađen na očekivanoj lokaciji:\n"
            f"{MODEL_PATH}\n\n"
            "Proverite da li je app.py u glavnom direktorijumu projekta "
            "i da li postoji folder artifacts/final_runs/..."
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    class_names = checkpoint.get("class_names", DEFAULT_CLASSES)
    state_dict = checkpoint.get("model_state_dict")

    if state_dict is None:
        raise KeyError(
            "U checkpoint fajlu nije pronađen ključ 'model_state_dict'."
        )

    if len(class_names) != 5:
        raise ValueError(
            f"Očekivano je 5 klasa, a checkpoint sadrži: {class_names}"
        )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(state_dict)
    model.eval()

    return model, class_names, checkpoint


def predict(image: Image.Image, model, class_names):
    image = ImageOps.exif_transpose(image).convert("RGB")
    input_tensor = INFERENCE_TRANSFORM(image).unsqueeze(0)

    with torch.inference_mode():
        logits = model(input_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    confidence, predicted_index = torch.max(probabilities, dim=0)

    results = [
        {
            "class_name": class_names[index],
            "label": CLASS_LABELS_SR.get(
                class_names[index], class_names[index]
            ),
            "probability": float(probabilities[index].item()),
        }
        for index in range(len(class_names))
    ]
    results.sort(key=lambda item: item["probability"], reverse=True)

    predicted_class = class_names[int(predicted_index.item())]

    return (
        predicted_class,
        float(confidence.item()),
        results,
    )


# --------------------------- IZGLED APLIKACIJE ---------------------------

st.set_page_config(
    page_title="Flower Classification",
    page_icon="🌸",
    layout="wide",
)

st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.35rem;
            font-weight: 750;
            color: #8b2854;
            margin-bottom: 0.15rem;
        }
        .subtitle {
            color: #666;
            font-size: 1.05rem;
            margin-bottom: 1.5rem;
        }
        .result-card {
            padding: 1.25rem 1.4rem;
            border: 1px solid #ead5df;
            border-radius: 14px;
            background: #fff8fb;
            color: #3a1f2b;
        }
        .result-name {
            color: #8b2854;
            font-size: 1.8rem;
            font-weight: 700;
        }
        div[data-testid="stMetric"] {
            background: #fff8fb;
            border: 1px solid #ead5df;
            padding: 12px;
            border-radius: 12px;
        }
        /* Tekst u svetlim karticama mora biti taman i u tamnoj temi pregledaca. */
        div[data-testid="stMetric"] * {
            color: #3a1f2b !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-title">🌸 Flower Classification</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">'
    'Aplikacija za automatsko prepoznavanje pet vrsta cveća '
    'pomoću modela dubokog učenja ResNet18.'
    '</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("O aplikaciji")
    st.write(
        "Aplikacija koristi prethodno istrenirani ResNet18 model "
        "iz konfiguracije resnet18_finetune."
    )
    st.write("Model je izabran na osnovu rezultata petostruke unakrsne validacije.")
    st.divider()
    st.caption("Kategorije koje model prepoznaje:")
    for class_name in DEFAULT_CLASSES:
        st.write(
            f"{CLASS_EMOJI.get(class_name, '🌸')} "
            f"{CLASS_LABELS_SR.get(class_name, class_name)}"
        )

left_col, right_col = st.columns([1, 1], gap="large")

with left_col:
    st.subheader("1. Učitaj fotografiju")
    uploaded_file = st.file_uploader(
        "Izaberite fotografiju cveta",
        type=["jpg", "jpeg", "png", "webp"],
        help="Podržani formati: JPG, JPEG, PNG i WEBP.",
    )

    if uploaded_file is None:
        st.info("Učitajte fotografiju da biste pokrenuli klasifikaciju.")
        st.markdown(
            """
            <div style="border:1px dashed #d9b7c7; border-radius:14px;
                        padding:3rem 1rem; text-align:center;
                        background:#fff8fb; color:#8b2854;">
                <div style="font-size:3rem;">🌷 🌼 🌹</div>
                <div>Fotografija će se prikazati ovde nakon učitavanja.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        try:
            uploaded_image = Image.open(uploaded_file)
            uploaded_image = ImageOps.exif_transpose(uploaded_image).convert("RGB")
            st.image(uploaded_image, caption="Učitana fotografija")
        except Exception as exc:
            st.error(f"Fotografija ne može da se otvori: {exc}")
            uploaded_image = None

with right_col:
    st.subheader("2. Rezultat klasifikacije")

    if uploaded_file is not None and "uploaded_image" in locals() and uploaded_image is not None:
        try:
            model, class_names, checkpoint = load_model()
            predicted_class, confidence, results = predict(
                uploaded_image, model, class_names
            )

            predicted_label = CLASS_LABELS_SR.get(
                predicted_class, predicted_class
            )
            emoji = CLASS_EMOJI.get(predicted_class, "🌸")

            st.markdown(
                f"""
                <div class="result-card">
                    <div>Model je prepoznao:</div>
                    <div class="result-name">{emoji} {predicted_label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.metric(
                "Pouzdanost predikcije",
                f"{confidence * 100:.2f}%",
            )

            if confidence < LOW_CONFIDENCE:
                st.warning(
                    "Model nije siguran u ovaj odgovor. Moguće je da fotografija "
                    "ne prikazuje nijednu od pet poznatih vrsta, da je cvet slabo "
                    "vidljiv ili da liči na više vrsta istovremeno."
                )

            st.markdown("#### Verovatnoće po kategorijama")
            chart_data = {
                item["label"]: item["probability"] * 100
                for item in results
            }
            st.bar_chart(chart_data, horizontal=True)

            with st.expander("Tehnički podaci o modelu"):
                st.write(f"Konfiguracija: `{checkpoint.get('configuration', 'N/A')}`")
                st.write(f"Fold: `{checkpoint.get('fold', 'N/A')}`")
                st.write(f"Najbolja epoha: `{checkpoint.get('epoch', 'N/A')}`")
                st.write("Ulaz modela: RGB fotografija, 160 × 160 piksela.")
                st.write(
                    f"Rezultat ovog modela na nezavisnom test skupu (550 fotografija): "
                    f"tačnost {TEST_ACCURACY * 100:.2f}%, Macro-F1 {TEST_MACRO_F1:.4f}."
                )
                st.write(
                    "Napomena: prikazani procenat je izlazna verovatnoća "
                    "modela, a ne garancija tačnosti."
                )

        except Exception as exc:
            st.error("Došlo je do greške prilikom učitavanja ili rada modela.")
            st.exception(exc)

st.divider()
st.caption(
    "Flower Classification | PyTorch + ResNet18 + Streamlit"
)
