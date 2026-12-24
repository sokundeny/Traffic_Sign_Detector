import pandas as pd
import streamlit as st

from traffic_signs.catalog import BY_KEY
from traffic_signs.predictor import MODELS
from ui.data import REPORTS, f1_by_sign, load_reports, sign_thumbnails, validation_accuracy

HARDEST = 12
MARKERS = ["circle", "diamond", "triangle"]  # so the models differ by more than colour
METHODS = {
    "cnn": "Learns its own features from the pixels",
    "hog_svm": "Linear classifier on shape and colour features",
    "mlp": "Neural network on the same features as the SVM",
}

reports = load_reports()

st.title("Test results")
if not reports:
    st.warning("Run the evaluation scripts to create them.", title="No test reports found")
    st.stop()

best = max(reports, key=lambda key: reports[key]["accuracy"])
crops = reports[best]["test_crops"]
st.markdown(
    f"The **{MODELS[best].label}** does best: it names **{reports[best]['accuracy']:.1%}** of "
    f"{crops:,} test signs correctly. No model saw these photos during training."
)

validation = validation_accuracy()
scores = pd.DataFrame(
    [
        {
            "Model": MODELS[key].label,
            "Validation accuracy": 100 * validation[key] if key in validation else None,
            "Test accuracy": 100 * report["accuracy"],
            "Test macro F1": report["macro_f1"],
            "How it works": METHODS[key],
        }
        for key, report in reports.items()
    ]
)
st.dataframe(
    scores, hide_index=True, alt="Scores of each model on the validation and test photos",
    column_config={
        "Validation accuracy": st.column_config.NumberColumn(format="%.1f%%"),
        "Test accuracy": st.column_config.NumberColumn(format="%.1f%%"),
        "Test macro F1": st.column_config.NumberColumn(
            format="%.3f", help="F1 combines precision and recall. Macro F1 is its average over the 42 signs."
        ),
    },
)
st.caption(
    "Signs were cut out with the dataset's own boxes. Photos taken moments apart were kept in the same "
    "split, so remembering a scene helps less. A sign filmed twice can still be in two splits, so the scores "
    "may be slightly optimistic."
)

chart_col, mistakes_col = st.columns(2, gap="large")

with chart_col:
    st.subheader(f"The {HARDEST} hardest signs")
    f1 = f1_by_sign(reports)
    labels = [MODELS[key].label for key in reports]
    hardest = f1.assign(worst=f1[labels].min(axis=1)).nsmallest(HARDEST, "worst").drop(columns="worst")
    hardest = hardest.iloc[::-1].reset_index(drop=True)  # the axis starts at the bottom
    lowest = int(hardest[labels].min().min() * 10) / 10
    st.echarts_chart(
        {
            "animation": False,
            "legend": {"top": 0, "left": 0},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.2f"},
            "grid": {"top": 40, "left": 0, "right": 16, "bottom": 24, "containLabel": True},
            "dataset": {"source": hardest},
            "xAxis": {"type": "value", "min": lowest, "max": 1, "name": "F1 score", "nameLocation": "middle",
                      "nameGap": 28},
            "yAxis": {"type": "category", "axisTick": {"show": False}, "splitLine": {"show": True}},
            "series": [
                {"type": "scatter", "name": label, "symbol": marker, "symbolSize": 12,
                 "encode": {"x": label, "y": "Sign", "tooltip": [label]}}
                for label, marker in zip(labels, MARKERS)
            ],
        },
        height=80 + 32 * HARDEST, key="hardest",
        alt=f"F1 score of each model on its hardest signs. {hardest['Sign'].iloc[-1]} is the hardest.",
    )
    st.caption("Signs with the lowest F1 score from any model. 1.0 is perfect.")

with mistakes_col:
    st.subheader("Most common mistakes")
    chosen = st.segmented_control(
        "Model", list(reports), default=best, required=True, key="mistakes_model",
        format_func=lambda key: MODELS[key].label, label_visibility="collapsed",
    )
    pictures = sign_thumbnails()
    mistakes = pd.DataFrame(
        [
            {"": pictures[true], "Sign": BY_KEY[true].name, " ": pictures[read], "Read as": BY_KEY[read].name,
             "Times": count}
            for true, read, count in reports[chosen]["top_confusions"]
        ]
    )
    st.dataframe(
        mistakes, hide_index=True, row_height=44, height="content",
        alt=f"Signs the {MODELS[chosen].label} confuses most often",
        column_config={
            "": st.column_config.ImageColumn(width=44),
            "Sign": st.column_config.TextColumn(width=180),
            " ": st.column_config.ImageColumn(width=44),
            "Read as": st.column_config.TextColumn(width=200),
            "Times": st.column_config.NumberColumn(width=60),
        },
    )

matrix = REPORTS / "figures" / f"{chosen}_scene_confusion.png"
if matrix.is_file():
    with st.expander(f"Full confusion matrix of the {MODELS[chosen].label}"):
        st.image(str(matrix), width="stretch",
                 alt=f"Confusion matrix of the {MODELS[chosen].label}; most signs lie on the diagonal")
