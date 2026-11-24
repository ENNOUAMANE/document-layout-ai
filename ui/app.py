import json
import os

import requests
import streamlit as st

DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
TIMEOUT_SECONDS = 120

st.set_page_config(page_title="Document Layout Detection", layout="wide")
st.title("Document Layout Detection")

api_url = st.sidebar.text_input("API URL", DEFAULT_API_URL).rstrip("/")

uploaded = st.file_uploader("Upload a document page", type=["png", "jpg", "jpeg"])
if uploaded is None:
    st.info("Upload a page image to start.")
    st.stop()

image_bytes = uploaded.getvalue()
files = {"file": (uploaded.name, image_bytes, uploaded.type or "image/png")}

if not st.button("Detect layout", type="primary"):
    st.image(image_bytes, caption="Preview. Click 'Detect layout' to run the model.")
    st.stop()

try:
    with st.spinner("Running detection..."):
        image_resp = requests.post(f"{api_url}/predict/image", files=files, timeout=TIMEOUT_SECONDS)
        json_resp = requests.post(f"{api_url}/predict", files=files, timeout=TIMEOUT_SECONDS)
except requests.exceptions.ConnectionError:
    st.error(f"Cannot reach the API at {api_url}. Is the server running?")
    st.stop()
except requests.exceptions.Timeout:
    st.error(f"The API did not answer within {TIMEOUT_SECONDS} seconds.")
    st.stop()

for resp in (image_resp, json_resp):
    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        st.error(f"API error {resp.status_code}: {detail}")
        st.stop()

data = json_resp.json()
st.image(image_resp.content, caption=f"{len(data['detections'])} detections")

st.subheader("API response")
st.code(json.dumps(data, indent=2), language="json")