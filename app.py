# app.py

import streamlit as st
import pandas as pd
from transformers import pipeline

# ---- Page Config ----
st.set_page_config(page_title="Named Entity Recognition", page_icon="🏷️", layout="centered")

st.title("🏷️ Named Entity Recognition (NER)")
st.write("Extract entities like people, organizations, locations, and more from your text.")

# ---- Load Model (cached so it doesn't reload on every interaction) ----
@st.cache_resource
def load_ner_pipeline():
    return pipeline(
        "ner",
        model="dslim/bert-base-NER",
        aggregation_strategy="simple"  # merges sub-word tokens into full entities
    )

ner_pipeline = load_ner_pipeline()

# ---- User Input ----
text = st.text_area(
    "Enter text to analyze:",
    height=180,
    placeholder="e.g. Elon Musk founded SpaceX in California in 2002 and later moved to Texas."
)

# ---- Run NER ----
if st.button("Extract Entities"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Extracting entities..."):
            entities = ner_pipeline(text)

        if not entities:
            st.info("No entities found in this text.")
        else:
            st.subheader("Highlighted Text")

            # ---- Build highlighted HTML ----
            colors = {
                "PER": "#FFADAD",   # person - red
                "ORG": "#A0C4FF",   # organization - blue
                "LOC": "#B9FBC0",   # location - green
                "MISC": "#FFD6A5",  # misc - orange
            }

            highlighted = ""
            last_idx = 0
            for ent in entities:
                start, end = ent["start"], ent["end"]
                label = ent["entity_group"]
                color = colors.get(label, "#E0E0E0")

                highlighted += text[last_idx:start]
                highlighted += (
                    f'<span style="background-color:{color}; padding:2px 4px; '
                    f'border-radius:4px; margin:0 1px;">{text[start:end]} '
                    f'<b style="font-size:10px;">{label}</b></span>'
                )
                last_idx = end

            highlighted += text[last_idx:]
            st.markdown(highlighted, unsafe_allow_html=True)

            # ---- Table of entities ----
            st.subheader("Extracted Entities")
            df = pd.DataFrame([
                {
                    "Entity": ent["word"],
                    "Type": ent["entity_group"],
                    "Confidence": round(float(ent["score"]), 4),
                    "Start": ent["start"],
                    "End": ent["end"],
                }
                for ent in entities
            ])
            st.dataframe(df, use_container_width=True)

            # ---- Bar chart of entity type counts ----
            st.subheader("Entity Type Distribution")
            type_counts = df["Type"].value_counts()
            st.bar_chart(type_counts)

            # ---- Download as CSV ----
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Download Results as CSV",
                data=csv,
                file_name="ner_results.csv",
                mime="text/csv"
            )
