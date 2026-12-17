import pandas as pd
import streamlit as st


def plot_shap(explanation):
    """
    Display feature contribution values as a horizontal bar chart.

    Args:
        explanation: Dictionary containing feature names and numeric values.
    """
    if not isinstance(explanation, dict) or not explanation:
        st.info("No feature explanation is available.")
        return

    try:
        df = pd.DataFrame(
            [
                {"feature": feature, "contribution": float(value)}
                for feature, value in explanation.items()
            ]
        )

        if not pd.notna(df["contribution"]).all():
            st.warning("Explanation contains invalid values.")
            return

        df = df.sort_values(
            by="contribution",
            key=lambda values: values.abs(),
            ascending=True,
        )

        st.subheader("Feature Contribution")
        st.bar_chart(
            df.set_index("feature"),
            horizontal=True,
        )

    except (TypeError, ValueError):
        st.error("Could not display the feature explanation.")