from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from html import escape

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.model_service import (
    checkpoint_status,
    load_config,
    load_keras_model,
    predict,
)

st.set_page_config(page_title="Reconnaissance de panneaux", page_icon="🚦", layout="wide")

st.markdown(
    """
    <style>
    .block-container {max-width: 1100px; padding-top: 3.5rem;}
    .resultat {
        border-radius: 14px; padding: 18px 22px; margin-bottom: 10px;
        border: 1px solid; border-left-width: 8px; color: #172b4d;
    }
    .resultat.fiable  {background: #ecf8f0; border-color: #2e8b57;}
    .resultat.douteux {background: #fff6e0; border-color: #c98a00;}
    .resultat .modele {font-size: .95rem; font-weight: 600;}
    .resultat .panneau {font-size: 1.6rem; font-weight: 700; line-height: 1.3; margin: 4px 0;}
    .resultat .details {font-size: 1.05rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

MODELS = {
    "CNN": "CNN classique · entrée 64 × 64",
    "ResNet50": "Réseau résiduel · entrée 64 × 64",
    "MobileNetV3": "Modèle léger · entrée 64 × 64",
    "ViT": "Vision Transformer · entrée 64 × 64",
}
LOW_CONFIDENCE = 0.55


@st.cache_data
def app_config():
    return load_config()


@st.cache_resource(show_spinner="Chargement du modèle…")
def cached_model(model_name: str):
    config, _ = app_config()
    return load_keras_model(model_name, config)


def decode_upload(upload):
    if upload.type not in {"image/jpeg", "image/png"}:
        return None, "Format non pris en charge. Utilisez une image JPG, JPEG ou PNG."
    try:
        upload.seek(0)
        image = Image.open(upload)
        image.load()
    except (UnidentifiedImageError, OSError, ValueError):
        return None, "Le fichier est vide, corrompu ou ne peut pas être décodé."
    return image.convert("RGB"), ""


def run_model(image_name, model_name, image, config, names):
    probabilities = predict(cached_model(model_name), image, model_name, config)
    class_id = int(probabilities.argmax())
    record = {
        "Image": image_name,
        "Modèle": model_name,
        "Classe": class_id,
        "Panneau": names[class_id],
        "Confiance": float(probabilities[class_id]),
        "Date (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    st.session_state.history.append(record)
    return {"record": record, "probabilities": probabilities}


def result_card(record):
    reliable = record["Confiance"] >= LOW_CONFIDENCE
    note = "" if reliable else " · ⚠️ confiance faible"
    st.markdown(
        f"""
        <div class="resultat {'fiable' if reliable else 'douteux'}">
            <div class="modele">{escape(record["Modèle"])}</div>
            <div class="panneau">{escape(str(record["Panneau"]))}</div>
            <div class="details">Classe {record["Classe"]} · Confiance
            <b>{record["Confiance"]:.1%}</b>{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def top5_table(probabilities, names):
    top = probabilities.argsort()[-5:][::-1]
    table = pd.DataFrame(
        {
            "Panneau": [f"{i} — {names[int(i)]}" for i in top],
            "Probabilité": [float(probabilities[i]) * 100 for i in top],
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Probabilité": st.column_config.ProgressColumn(
                format="%.1f%%", min_value=0, max_value=100
            )
        },
    )


def agreement_summary(results):
    votes = Counter(r["record"]["Classe"] for r in results)
    class_id, count = votes.most_common(1)[0]
    panel = next(r["record"]["Panneau"] for r in results if r["record"]["Classe"] == class_id)
    if count == len(results):
        st.success(f"✅ Les {count} modèles sont d’accord : **{panel}**")
    elif count > len(results) / 2:
        st.warning(f"Majorité ({count} sur {len(results)}) : **{panel}**")
    else:
        st.error("Aucune majorité : les modèles ne sont pas d’accord.")


def show_item(item, names):
    with st.container(border=True):
        st.subheader(item["name"])
        if item["error"]:
            st.error(item["error"])
            return
        left, right = st.columns([1, 2.5])
        with left:
            st.image(item["image"], use_container_width=True)
        with right:
            for message in item["failures"]:
                st.error(message)
            results = item["results"]
            if not results:
                return
            if len(results) > 1:
                agreement_summary(results)
            for result in results:
                result_card(result["record"])
                with st.expander(f'Top 5 — {result["record"]["Modèle"]}', expanded=len(results) == 1):
                    top5_table(result["probabilities"], names)


try:
    config, class_names = app_config()
except Exception as exc:
    st.error(f"Configuration invalide : {exc}")
    st.stop()

st.session_state.setdefault("history", [])

st.sidebar.title("🚦 Panneaux routiers")
page = st.sidebar.radio("Navigation", ["Classification", "Historique"])

st.sidebar.divider()
st.sidebar.subheader("Modèles à utiliser")
status = {name: checkpoint_status(name, config) for name in MODELS}
first_available = next((name for name, (ok, _) in status.items() if ok), None)
selected = []
for name, description in MODELS.items():
    available, message = status[name]
    checked = st.sidebar.checkbox(
        name,
        value=name == first_available,
        disabled=not available,
        help=description if available else message,
        key=f"model_{name}",
    )
    if not available:
        st.sidebar.caption(f"{name} : poids à fournir")
    elif checked:
        selected.append(name)
st.sidebar.caption("Cochez un modèle, ou plusieurs pour les comparer.")

if page == "Classification":
    st.title("Reconnaissance de panneaux routiers")
    st.write("1. Cochez les modèles à gauche. 2. Ajoutez vos images. 3. Lancez l’analyse.")

    uploads = st.file_uploader(
        "Images (JPG, JPEG ou PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )
    if not selected:
        st.warning("Cochez au moins un modèle disponible dans la barre latérale.")

    signature = (tuple((u.name, u.size) for u in uploads or []), tuple(selected))

    if st.button("Analyser", type="primary", disabled=not (uploads and selected)):
        items = []
        with st.spinner("Analyse en cours…"):
            for upload in uploads:
                image, error = decode_upload(upload)
                item = {"name": upload.name, "image": image, "error": error,
                        "results": [], "failures": []}
                if not error:
                    for name in selected:
                        try:
                            item["results"].append(
                                run_model(upload.name, name, image, config, class_names)
                            )
                        except Exception as exc:
                            item["failures"].append(f"Erreur d’inférence pour {name} : {exc}")
                items.append(item)
        st.session_state.analysis = {"signature": signature, "items": items}

    # Les résultats restent affichés tant que les images et les cases ne changent pas.
    analysis = st.session_state.get("analysis")
    if analysis and analysis["signature"] == signature:
        for item in analysis["items"]:
            show_item(item, class_names)
        st.caption(
            "La confiance est un score du modèle, pas une garantie. "
            "Une image hors des 43 classes GTSRB peut être mal classée."
        )

else:
    st.title("Historique de la session")
    if not st.session_state.history:
        st.info("Aucune prédiction pour le moment.")
    else:
        history = pd.DataFrame(st.session_state.history)
        display = history.assign(Confiance=history["Confiance"] * 100)
        st.dataframe(
            display,
            hide_index=True,
            use_container_width=True,
            column_config={"Confiance": st.column_config.NumberColumn(format="%.1f%%")},
        )
        st.download_button(
            "Télécharger en CSV",
            data=history.to_csv(index=False).encode("utf-8-sig"),
            file_name="predictions_gtsrb.csv",
            mime="text/csv",
            type="primary",
        )
