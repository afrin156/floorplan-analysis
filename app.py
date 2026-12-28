from collections import Counter

import cv2
import streamlit as st

import detector

st.title("Architectural Drawing Analysis")
confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.4)
file = st.file_uploader("Upload a floor plan", type=["png", "jpg", "jpeg"])

if file:
    try:
        image, found = detector.detect(file.getvalue(), confidence)
    except (ValueError, FileNotFoundError) as error:
        st.error(str(error))
    else:
        st.image(cv2.cvtColor(detector.annotate(image, found), cv2.COLOR_BGR2RGB))
        st.subheader("Counts")
        st.json(dict(Counter(d["element"] for d in found)))
        st.dataframe(found)
