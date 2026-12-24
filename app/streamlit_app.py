"""Web app for the traffic sign classifiers.

Usage:  streamlit run app/streamlit_app.py
"""
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent

st.set_page_config(page_icon=str(HERE / "static" / "logo.svg"), layout="wide")
st.logo(str(HERE / "static" / "logo.svg"), size="large")

page = st.navigation(
    [
        st.Page(
            "app_pages/recognise.py", title="Recognise a sign", icon=":material/center_focus_strong:", default=True,
            help="Mark a sign in a photo and see what the model reads.",
        ),
        st.Page(
            "app_pages/results.py", title="Test results", icon=":material/bar_chart:",
            help="Test scores of the three models, their hardest signs and most common mistakes.",
        ),
        st.Page(
            "app_pages/signs.py", title="The 42 signs", icon=":material/grid_view:",
            help="Every sign the models can recognise, with its meaning.",
        ),
    ],
    position="top",
)
page.run()
