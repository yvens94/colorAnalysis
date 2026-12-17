from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import streamlit as st
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parent

KNOWN_LIMITATIONS = """
Tested on 20 Black women with professional 12-season analyses (Dec 2026):

- **Light seasons are missed.** With the true warm/cool entered, the Dec 6 models got all
  10 Autumn/Winter women right and none of the 10 Spring/Summer women; without it, the
  season model also gets warm/cool wrong for several. Predictions stay ~95-99% confident
  when wrong.
- **Not explained by skin depth.** Monk skin tone did not separate right from wrong answers,
  and some of the lightest-measured skin was still called a deep season.
- **Training data is thin here.** In Deep Armocromia only 13% of the darkest-skinned faces
  are Spring/Summer, vs 58% of the lightest.
- **Head-only fixes did not help** in a leave-one-person-out test: reweighting those images,
  adding ~100 synthetic variations, or both changed at most ~1 of 20 people.

Treat Spring/Summer vs Autumn/Winter results for darker skin as unreliable.
"""

SYNTHETIC_NOTE = """
This checkpoint was trained with ~100 synthetic variations of the 20 Black women in the test
set (`configs/plus_synthetic.yaml`). Scores on those 20 people are inflated (it recognises
their faces): Nicki Minaj, the only light-season person with no variations, stays wrong.
The honest leave-one-person-out estimate is about the same as without the synthetic images
(~10.7 vs 10 of 20 correct). Accuracy on the Deep Armocromia test set is unchanged.
"""


@st.cache_data(show_spinner=False)
def checkpoint_info(path: str) -> tuple[str, list[str], str]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint["config"]["task"], checkpoint["classes"], checkpoint["config"]["data"]["annotations"]


@st.cache_resource(show_spinner="Loading model and face preprocessor...")
def load_predictor(path: str, device: str, preprocess: bool):
    from armocromia.predict import Predictor

    return Predictor(path, None if device == "auto" else device, preprocess=preprocess)


def available_checkpoints() -> list[Path]:
    runs = ROOT / "runs"
    if not runs.exists():
        return []
    checkpoints = [p for p in runs.rglob("*.pt") if p.name in {"best.pt", "last.pt"}]
    return sorted(checkpoints, key=lambda p: p.stat().st_mtime, reverse=True)


def main() -> None:
    st.set_page_config(page_title="Color Analysis", layout="wide")
    st.title("Color Analysis")
    st.caption("Upload a portrait to run it through the trained seasonal color pipeline.")

    checkpoints = available_checkpoints()
    with st.sidebar:
        st.header("Model")
        if checkpoints:
            checkpoint = st.selectbox(
                "Checkpoint",
                checkpoints,
                format_func=lambda path: str(path.relative_to(ROOT)),
            )
            checkpoint_path = str(checkpoint)
        else:
            st.info("No best.pt or last.pt checkpoints found under runs/.")
            checkpoint_path = st.text_input("Checkpoint path", placeholder="runs/<run>/best.pt")

        device = st.selectbox("Device", ["auto", "mps", "cuda", "cpu"])
        preprocess = st.toggle("Preprocess raw photo", value=True)
        st.caption("Turn this off only for an image already prepared as an RGB-M masked input.")

        with st.expander("Known limitations"):
            st.markdown(KNOWN_LIMITATIONS)

    upload_column, results_column = st.columns([1, 1], gap="large")
    with upload_column:
        st.subheader("Portrait")
        uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
        image_bytes = uploaded.getvalue() if uploaded else None
        if image_bytes:
            st.image(image_bytes, use_container_width=True)

    with results_column:
        st.subheader("Analysis")
        if not checkpoint_path or not Path(checkpoint_path).is_file():
            st.warning("Select a valid model checkpoint to continue.")
            return

        try:
            task, classes, annotations = checkpoint_info(checkpoint_path)
        except Exception as error:
            st.error(f"Could not read checkpoint: {error}")
            return

        if "synthetic" in annotations:
            st.warning(SYNTHETIC_NOTE)
        if task == "value":
            st.caption("This model predicts light vs deep only; enter a temperature to get a season.")

        top_k = st.slider("Results to show", min_value=1, max_value=len(classes), value=min(3, len(classes)))
        temperature = None
        if task in {"season", "value"}:
            temperature_choice = st.selectbox(
                "Temperature (optional)",
                ["Not provided", "Warm", "Cool"],
                help="Your own gold-versus-silver preference; this narrows the season estimate.",
            )
            if temperature_choice != "Not provided":
                temperature = temperature_choice.lower()

        if st.button("Analyze image", type="primary", disabled=image_bytes is None):
            try:
                image = Image.open(BytesIO(image_bytes)).convert("RGB")
                predictor = load_predictor(checkpoint_path, device, preprocess)
                with st.spinner("Running face preprocessing and classification..."):
                    result = predictor(image, top_k=top_k, temperature=temperature)
                st.session_state["analysis"] = {
                    "key": (sha256(image_bytes).hexdigest(), checkpoint_path, device, preprocess, top_k, temperature),
                    "result": result,
                }
            except Exception as error:
                st.session_state.pop("analysis", None)
                st.error(f"Analysis failed: {error}")

        current_key = (
            sha256(image_bytes).hexdigest() if image_bytes else None,
            checkpoint_path,
            device,
            preprocess,
            top_k,
            temperature,
        )
        analysis = st.session_state.get("analysis")
        if analysis and analysis["key"] == current_key:
            result = analysis["result"]
            st.markdown("**Most likely classes**")
            for item in result["top"]:
                st.progress(item["prob"], text=f"{item['name']}  ·  {item['prob']:.1%}")
            if "season" in result:
                st.markdown("**Season ranking**")
                for item in result["season"]:
                    st.progress(item["prob"], text=f"{item['name']}  ·  {item['prob']:.1%}")
            if "season_given_temperature" in result:
                st.markdown("**Season with your temperature input**")
                for item in result["season_given_temperature"]:
                    st.progress(item["prob"], text=f"{item['name']}  ·  {item['prob']:.1%}")


if __name__ == "__main__":
    main()