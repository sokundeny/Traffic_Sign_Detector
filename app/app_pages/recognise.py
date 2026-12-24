import streamlit as st

from traffic_signs.catalog import BY_KEY, SIGNS
from traffic_signs.predictor import MODELS, crop_for_model
from ui.crop_box import crop_box
from ui.data import ASSETS, get_classifier, load_samples, read_photo, sign_picture

# On the validation photos, MLP predictions below 80% were right only about 4 times in 10.
LOW_CONFIDENCE = 0.8
START_BOX = (0.5, 0.5, 0.4, 0.3)  # for photos without a labelled sign


def percent(p):
    """A probability as text that never rounds to a false 0% or 100%."""
    if p >= 0.999:
        return "over 99.9%"
    return "under 0.1%" if p < 0.001 else f"{p:.1%}"


st.title("Recognise a traffic sign")
st.markdown("Pick a photo, then fit the box around one sign. The model names the sign inside the box.")

trained = [key for key, info in MODELS.items() if info.is_trained()]
photo, start_box, true_sign = None, START_BOX, None

photo_col, result_col = st.columns(2, gap="large")

with photo_col:
    source = st.segmented_control(
        "Photo", ["Samples", "Upload", "Camera"], default="Samples", required=True, key="source",
        label_visibility="collapsed",
    )
    raw = None
    if source == "Samples":
        samples = {s["title"]: s for s in load_samples()}
        title = st.pills("Sample photo", list(samples), default="Clear day", required=True, key="sample", wrap=True)
        sample = samples[title]
        raw = (ASSETS / "samples" / sample["file"]).read_bytes()
        start_box, true_sign = sample["box"], BY_KEY[sample["sign"]]
    elif source == "Upload":
        file = st.file_uploader("Photo with a traffic sign", type=["jpg", "jpeg", "png", "webp"], key="upload")
        raw = file.getvalue() if file else None
    else:
        file = st.camera_input("Take a photo of a traffic sign", key="camera")
        raw = file.getvalue() if file else None

    if raw:
        photo = read_photo(raw)
        if photo is None:
            st.error("Try another JPG, PNG or WebP photo.", title="This file could not be read as an image")
        else:
            box = crop_box(photo.src, "Photo with an adjustable crop box", photo.id, start_box)
            st.caption(
                "Drag the box to move it, or its corners to resize it. Click or tap the photo to move the box there."
            )

with result_col:
    if not trained:
        commands = "\n".join(info.train_command for info in MODELS.values())
        st.warning("Train at least one model, then reload this page.", title="No trained model found")
        st.code(commands, language="bash")
        st.stop()

    if len(trained) > 1:
        model_key = st.segmented_control(
            "Model", trained, default=trained[0], required=True, key="model",
            format_func=lambda key: MODELS[key].label,
        )
    else:
        model_key = trained[0]

    if photo is None:
        st.caption("The result appears here once there is a photo.")
        st.stop()

    crop = crop_for_model(photo.image, box)
    with st.skeleton(height=360):
        classifier = get_classifier(model_key)
        (label, score), *others = classifier.rank(crop)
        sign = SIGNS[label]
        with st.container(key="result"):
            st.header(sign.name)
            st.markdown(sign.meaning)
            if classifier.info.gives_probabilities:
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.markdown(f"Confidence: **{percent(score)}**")
                    if score < LOW_CONFIDENCE:
                        st.badge("Not sure", icon=":material/help:", color="orange")
            if true_sign:
                if sign == true_sign:
                    st.caption(":material/check: Matches the photo's label in the dataset.")
                else:
                    st.caption(f":material/close: The photo's label in the dataset is **{true_sign.name}**.")

            seen, reference = st.columns(2, wrap=False)
            seen.image(crop, channels="BGR", width="stretch", caption="What the model sees",
                       alt="The part of the photo inside the box, at 64 by 64 pixels")
            reference.image(sign_picture(sign), width="stretch", caption="The sign it recognised", alt=sign.name)

    st.subheader("Next best guesses")
    for other, other_score in others:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.image(sign_picture(SIGNS[other]), width=36, alt="")
            st.markdown(SIGNS[other].name, width="stretch")
            value = percent(other_score) if classifier.info.gives_probabilities else f"{other_score:+.2f}"
            st.markdown(value, width="content")
    if not classifier.info.gives_probabilities:
        st.caption(f"The SVM gives scores, not probabilities. The top sign scored {score:+.2f}.")

    st.caption(
        f"Model: {classifier.info.label}. It always picks one of the 42 signs it knows, "
        "even when the box holds something else."
    )
