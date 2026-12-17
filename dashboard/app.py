import os
from datetime import datetime, timezone

import requests
import streamlit as st


st.set_page_config(
    page_title="Financial Transaction Risk Monitor",
    page_icon="📊",
    layout="centered",
)

API_URL = os.getenv(
    "API_URL",
    "http://localhost:8000",
).rstrip("/")

st.title("Financial Transaction Risk Monitor")
st.caption("AI-powered transaction anomaly detection")

st.info(f"API endpoint: {API_URL}/predict")

with st.form("transaction_form"):
    st.subheader("Transaction Details")

    user_id = st.number_input(
        "User ID",
        min_value=1,
        step=1,
    )

    amount = st.number_input(
        "Transaction Amount",
        min_value=0.01,
        step=100.0,
        format="%.2f",
    )

    merchant = st.text_input(
        "Merchant",
        placeholder="Amazon",
    )

    country = st.text_input(
        "Country Code",
        value="IN",
        max_chars=2,
    )

    timestamp = st.text_input(
        "Timestamp (ISO 8601)",
        value=datetime.now(timezone.utc).isoformat(),
    )

    submitted = st.form_submit_button("Check Transaction Risk")

if submitted:
    country = country.strip().upper()

    if len(country) != 2 or not country.isalpha():
        st.error("Enter a valid two-letter country code, such as IN.")
    else:
        payload = {
            "user_id": int(user_id),
            "amount": float(amount),
            "merchant": merchant.strip() or None,
            "country": country,
            "timestamp": timestamp.strip(),
        }

        try:
            with st.spinner("Analyzing transaction..."):
                response = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    timeout=30,
                )

            if response.ok:
                result = response.json()

                if result.get("anomaly"):
                    st.error("Anomaly detected")
                else:
                    st.success("No anomaly detected")

                st.subheader("Prediction Result")
                st.json(result)

            else:
                st.error(
                    f"API returned HTTP {response.status_code}"
                )
                st.json(response.json())

        except requests.exceptions.Timeout:
            st.error("API request timed out. Please try again.")

        except requests.exceptions.ConnectionError:
            st.error(
                "Could not connect to the API. "
                "Check whether the FastAPI server is running."
            )

        except requests.exceptions.RequestException as exc:
            st.error(f"Request failed: {exc}")