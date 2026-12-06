from __future__ import annotations

import pickle
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.baselines import predict_ridge_model
from src.config import FINAL_MODEL_PATH, TRAIN_PATH
from src.data_quality import clean_data


INPUT_COLUMNS = (
    "pickup",
    "delivery",
    "equipment",
    "distance",
    "weight",
    "date",
    "market_index",
    "quote_signal",
)
NUMERIC_INPUT_COLUMNS = (
    "distance",
    "weight",
    "market_index",
    "quote_signal",
)


st.set_page_config(
    page_title="Freight Rate Estimator",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def load_assets() -> tuple[pd.DataFrame, Pipeline]:
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(f"Training data was not found: {TRAIN_PATH}")
    if not FINAL_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model was not found: {FINAL_MODEL_PATH}. "
            "Run the project pipeline to create it."
        )
    train = pd.read_csv(TRAIN_PATH)
    with FINAL_MODEL_PATH.open("rb") as model_file:
        model = pickle.load(model_file)
    if not isinstance(model, Pipeline):
        raise TypeError("The saved freight-rate model is not a scikit-learn pipeline.")
    return train, model


def build_location_lookup(
    train: pd.DataFrame,
    city_column: str,
    latitude_column: str,
    longitude_column: str,
) -> pd.DataFrame:
    return (
        train.groupby(city_column, sort=True)[[latitude_column, longitude_column]]
        .median()
        .dropna()
    )


def prepare_inputs(
    frame: pd.DataFrame,
    pickup_locations: pd.DataFrame,
    delivery_locations: pd.DataFrame,
) -> pd.DataFrame:
    missing_columns = sorted(set(INPUT_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing_columns)}")

    candidates = frame.copy()
    if "load_id" not in candidates.columns:
        candidates.insert(
            0,
            "load_id",
            [f"UI-{index:06d}" for index in range(1, len(candidates) + 1)],
        )
    else:
        candidates["load_id"] = candidates["load_id"].astype("string").str.strip()
        if candidates["load_id"].isna().any() or candidates["load_id"].eq("").any():
            raise ValueError("load_id values must not be blank.")
        if candidates["load_id"].duplicated().any():
            raise ValueError("load_id values must be unique.")

    for column, locations in (
        ("pickup", pickup_locations),
        ("delivery", delivery_locations),
    ):
        candidates[column] = candidates[column].astype("string").str.strip()
        if candidates[column].isna().any() or candidates[column].eq("").any():
            raise ValueError(f"{column} values must not be blank.")
        unknown = sorted(set(candidates[column]) - set(locations.index))
        if unknown:
            examples = ", ".join(unknown[:5])
            raise ValueError(
                f"Unknown {column} city: {examples}. Choose a city from the training data."
            )

    candidates["equipment"] = candidates["equipment"].astype("string").str.strip()
    if candidates["equipment"].isna().any() or candidates["equipment"].eq("").any():
        raise ValueError("equipment values must not be blank.")

    candidates["date"] = pd.to_datetime(candidates["date"], errors="coerce")
    if candidates["date"].isna().any():
        raise ValueError("All dates must be valid.")

    for column in NUMERIC_INPUT_COLUMNS:
        numeric = pd.to_numeric(candidates[column], errors="coerce")
        values = numeric.to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(values).all():
            raise ValueError(f"{column} must contain finite numeric values.")
        candidates[column] = numeric.astype(float)

    if candidates["distance"].le(0).any():
        raise ValueError("distance must be greater than zero.")
    if candidates["weight"].lt(0).any():
        raise ValueError("weight cannot be negative.")

    candidates["pickup_lat"] = candidates["pickup"].map(
        pickup_locations["pickup_lat"]
    )
    candidates["pickup_lon"] = candidates["pickup"].map(
        pickup_locations["pickup_lon"]
    )
    candidates["delivery_lat"] = candidates["delivery"].map(
        delivery_locations["delivery_lat"]
    )
    candidates["delivery_lon"] = candidates["delivery"].map(
        delivery_locations["delivery_lon"]
    )

    return candidates.loc[
        :,
        [
            "load_id",
            "pickup",
            "delivery",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
            "distance",
            "equipment",
            "weight",
            "date",
            "market_index",
            "quote_signal",
        ],
    ]


def predict_rates(
    frame: pd.DataFrame,
    train: pd.DataFrame,
    model: Pipeline,
    pickup_locations: pd.DataFrame,
    delivery_locations: pd.DataFrame,
) -> pd.DataFrame:
    candidates = prepare_inputs(frame, pickup_locations, delivery_locations)
    _, cleaned_candidates, _ = clean_data(train.copy(), candidates)
    rates = predict_ridge_model(model, cleaned_candidates)
    if not np.isfinite(rates).all() or np.any(rates <= 0):
        raise ValueError("The model returned an invalid freight-rate estimate.")

    results = frame.loc[:, list(INPUT_COLUMNS)].copy().reset_index(drop=True)
    results.insert(0, "load_id", candidates["load_id"].astype(str).to_numpy())
    results["predicted_rate"] = rates
    return results


def render_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            color-scheme: light;
            --ink: #0F172A;
            --muted: #64748B;
            --line: #E2E8F0;
        }
        html, body, [data-testid="stAppViewContainer"] {
            min-height: 100vh;
            color: var(--ink);
            background:
                radial-gradient(ellipse at 10% 12%, rgba(37, 99, 235, 0.06), transparent 34vw),
                radial-gradient(ellipse at 92% 84%, rgba(37, 99, 235, 0.035), transparent 38vw),
                #F8FAFC;
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stMain"] { background: transparent; }
        .stDeployButton { display: none; }
        .block-container {
            width: 94vw;
            max-width: 94vw;
            min-height: 100vh;
            padding: 3vh 2vw 5vh;
        }
        h1, h2, h3, p, label {
            color: var(--ink) !important;
        }
        
        [data-testid="stCaptionContainer"],
        [data-testid="stMetricLabel"],
        .stMarkdown small {
            color: var(--muted) !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            padding: 1.25rem !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        }
        [data-testid="stMetricValue"] {
            color: #0F172A !important;
            font-weight: 700;
        }
        button[kind="primary"] {
            border: 1px solid #2563EB;
            border-radius: 8px;
            color: #FFFFFF !important;
            background: #2563EB !important;
        }
        button[kind="primary"] p {
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }
        button[kind="primary"]:hover {
            border-color: #1D4ED8 !important;
            color: #FFFFFF !important;
            background: #1D4ED8 !important;
        }
        [data-testid="stDownloadButton"] button {
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px;
            color: #0F172A !important;
            background: #FFFFFF !important;
        }
        [data-testid="stDownloadButton"] button:hover {
            border-color: #94A3B8 !important;
            color: #0F172A !important;
            background: #F1F5F9 !important;
        }
        [data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }
        @media (max-width: 700px) {
            .block-container { width: 96vw; max-width: 96vw; padding: 2vh 1vw 4vh; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    render_styles()
    try:
        train, model = load_assets()
    except (FileNotFoundError, OSError, pickle.UnpicklingError, TypeError) as error:
        st.error(f"Unable to load the freight-rate model: {error}")
        st.stop()

    pickup_locations = build_location_lookup(
        train, "pickup", "pickup_lat", "pickup_lon"
    )
    delivery_locations = build_location_lookup(
        train, "delivery", "delivery_lat", "delivery_lon"
    )
    pickup_options = pickup_locations.index.tolist()
    delivery_options = delivery_locations.index.tolist()
    equipment_options = sorted(train["equipment"].dropna().unique().tolist())
    medians = train[["weight", "market_index", "quote_signal", "distance"]].median()

    st.title("Freight rate estimator")
    st.caption(
        "A quick, clean way to estimate a load rate. Choose a route and enter the load details."
    )

    estimate_tab, batch_tab = st.tabs(["Quick estimate", "Batch CSV"])

    with estimate_tab:
        with st.container(border=True):
            st.subheader("Load details")
            with st.form("single_estimate_form", border=False):
                route_columns = st.columns(3)
                pickup = route_columns[0].selectbox("Pickup city", pickup_options)
                delivery = route_columns[1].selectbox("Delivery city", delivery_options)
                equipment = route_columns[2].selectbox(
                    "Equipment", equipment_options
                )

                detail_columns = st.columns(4)
                distance = detail_columns[0].number_input(
                    "Distance (miles)",
                    min_value=1.0,
                    value=float(medians["distance"]),
                    step=10.0,
                )
                weight = detail_columns[1].number_input(
                    "Load weight (lb)",
                    min_value=0.0,
                    value=float(medians["weight"]),
                    step=500.0,
                )
                market_index = detail_columns[2].number_input(
                    "Market index",
                    value=float(medians["market_index"]),
                    step=0.01,
                    format="%.4f",
                )
                quote_signal = detail_columns[3].number_input(
                    "Quote signal",
                    value=float(medians["quote_signal"]),
                    step=0.01,
                    format="%.4f",
                )
                load_date = st.date_input("Pickup date", value=date.today())
                submitted = st.form_submit_button(
                    "Estimate freight rate",
                    type="primary",
                    use_container_width=True,
                )

            if submitted:
                request = pd.DataFrame(
                    [
                        {
                            "load_id": "UI-000001",
                            "pickup": pickup,
                            "delivery": delivery,
                            "equipment": equipment,
                            "distance": distance,
                            "weight": weight,
                            "date": load_date.isoformat(),
                            "market_index": market_index,
                            "quote_signal": quote_signal,
                        }
                    ]
                )
                try:
                    result = predict_rates(
                        request,
                        train,
                        model,
                        pickup_locations,
                        delivery_locations,
                    )
                except ValueError as error:
                    st.error(f"Unable to estimate this load: {error}")
                else:
                    st.divider()
                    result_columns = st.columns([1, 2])
                    result_columns[0].metric(
                        "Estimated rate",
                        f"${result.loc[0, 'predicted_rate']:,.2f}",
                    )
                    result_columns[1].write(
                        f"**{pickup} → {delivery}**  \n"
                        f"{distance:,.0f} miles · {equipment} · {weight:,.0f} lb"
                    )
                    st.download_button(
                        "Download estimate",
                        data=result.to_csv(index=False).encode("utf-8"),
                        file_name="freight_rate_estimate.csv",
                        mime="text/csv",
                    )

    with batch_tab:
        st.subheader("Estimate several loads")
        st.write(
            "Upload a CSV with the same fields as the quick estimate. "
            "Route cities must be present in the training data."
        )
        template = pd.DataFrame(
            [
                {
                    "pickup": pickup_options[0],
                    "delivery": delivery_options[0],
                    "equipment": equipment_options[0],
                    "distance": float(medians["distance"]),
                    "weight": float(medians["weight"]),
                    "date": date.today().isoformat(),
                    "market_index": float(medians["market_index"]),
                    "quote_signal": float(medians["quote_signal"]),
                }
            ]
        )
        st.download_button(
            "Download CSV template",
            data=template.to_csv(index=False).encode("utf-8"),
            file_name="freight_rate_input_template.csv",
            mime="text/csv",
        )
        upload = st.file_uploader("Choose a CSV file", type=["csv"])
        if upload is not None:
            try:
                batch = pd.read_csv(upload)
                results = predict_rates(
                    batch,
                    train,
                    model,
                    pickup_locations,
                    delivery_locations,
                )
            except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
                st.error(f"Unable to process this CSV: {error}")
            else:
                st.success(f"Estimated rates for {len(results):,} loads.")
                st.dataframe(
                    results.style.format(
                        {"distance": "{:,.1f}", "weight": "{:,.0f}", "predicted_rate": "${:,.2f}"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                st.download_button(
                    "Download predictions",
                    data=results.to_csv(index=False).encode("utf-8"),
                    file_name="freight_rate_predictions.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
