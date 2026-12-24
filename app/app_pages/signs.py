import streamlit as st

from traffic_signs.catalog import GROUPS, SIGNS
from ui.data import sign_picture

st.title("The 42 signs")
st.markdown("Every sign the models can recognise.")

with st.container(horizontal=True, vertical_alignment="center"):
    group = st.pills("Group", GROUPS, key="group", label_visibility="collapsed", wrap=True)
    query = st.text_input(
        "Search signs", key="query", placeholder="Search signs", icon=":material/search:",
        label_visibility="collapsed", width=260,
    )

found = [
    sign for sign in sorted(SIGNS, key=lambda s: GROUPS.index(s.group))
    if (not group or sign.group == group) and query.strip().lower() in f"{sign.name} {sign.meaning}".lower()
]
if not found:
    st.caption("No sign matches. Try another word or group.")

grid = st.grid("auto", min_column_width=190, gap="medium")
for sign in found:
    with grid.cell():
        st.image(sign_picture(sign), width=96, alt="")
        st.markdown(f"**{sign.name}**")
        st.caption(sign.meaning)
