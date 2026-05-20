"""Streamlit weather explorer for weather.csv."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor

try:
    from groq import Groq
except ImportError:  # pragma: no cover - optional until pip install
    Groq = None

# Hide GitHub icon
hide_github_icon = """
    <style>
    .stAppToolbar {visibility: hidden;}
    </style>
    """
st.markdown(hide_github_icon, unsafe_allow_html=True)

DATA_PATH = Path(__file__).resolve().parent / "weather.csv"

GROQ_DEFAULT_MODEL = "llama-3.1-8b-instant"

MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

PRED_MODEL_CHOICES = [
    "Linear regression",
    "Ridge regression (regularized AR lags)",
    "Random Forest",
    "Histogram Gradient Boosting",
]


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, parse_dates=["date"])


def apply_filters(df, date_min, date_max, weather_types):
    out = df[
        (df["date"] >= pd.Timestamp(date_min))
        & (df["date"] <= pd.Timestamp(date_max))
    ]
    if weather_types:
        out = out[out["weather"].isin(weather_types)]
    return out


def daily_series_for_prediction(df_all, date_min, date_max):
    """One row per calendar day in [date_min, date_max] for contiguous windows."""
    lo, hi = pd.Timestamp(date_min), pd.Timestamp(date_max)
    s = df_all[(df_all["date"] >= lo) & (df_all["date"] <= hi)].copy()
    s = s.sort_values("date").drop_duplicates(subset=["date"], keep="first")
    return s.reset_index(drop=True)


def _window_features(w: pd.DataFrame, feature_mode: str) -> np.ndarray:
    """Feature vector from x consecutive rows w (sorted by date)."""
    if feature_mode == "rolling":
        return np.array(
            [
                float(w["temp_min"].mean()),
                float(w["temp_max"].mean()),
                float(w["temp_min"].std(ddof=0)),
                float(w["temp_max"].std(ddof=0)),
            ],
            dtype=float,
        )
    return np.column_stack(
        [w["temp_min"].to_numpy(), w["temp_max"].to_numpy()]
    ).ravel()


def build_supervised_arrays(series_df, x, feature_mode: str):
    """Past x days predict next row: y = [temp_max, temp_min]. feature_mode: raw | rolling."""
    n = len(series_df)
    if n < x + 1:
        return None, None
    X, y = [], []
    for i in range(x, n):
        w = series_df.iloc[i - x : i]
        feat = _window_features(w, feature_mode)
        row = series_df.iloc[i]
        X.append(feat)
        y.append([row["temp_max"], row["temp_min"]])
    return np.asarray(X, dtype=float), np.asarray(y, dtype=float)


def feature_for_anchor_day(series_df, d, x, feature_mode: str):
    """
    x consecutive calendar days ending on d (inclusive); predict d+1.
    Returns (features, pred_date, error) where error is None on success.
    """
    d_end = pd.Timestamp(d).normalize()
    d_start = d_end - pd.Timedelta(days=x - 1)
    d_pred = d_end + pd.Timedelta(days=1)
    mask = (series_df["date"] >= d_start) & (series_df["date"] <= d_end)
    w = series_df.loc[mask].sort_values("date").reset_index(drop=True)
    if len(w) != x:
        return None, None, (
            f"Need exactly {x} daily rows from {d_start.date()} through {d_end.date()} "
            f"(found {len(w)}). Check the sidebar date range and CSV coverage."
        )
    diffs = w["date"].diff().dropna()
    if not (diffs == pd.Timedelta(days=1)).all():
        return None, None, (
            "Those rows are not consecutive calendar days; cannot form a clean window."
        )
    feat = _window_features(w, feature_mode)
    return feat, d_pred, None


def make_next_day_estimator(model_name: str):
    """Sklearn estimators for next-day (max, min) from lag features."""
    if model_name == "Linear regression":
        return LinearRegression()
    if model_name == "Ridge regression (regularized AR lags)":
        return Ridge(alpha=1.0)
    if model_name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
    if model_name == "Histogram Gradient Boosting":
        return MultiOutputRegressor(
            HistGradientBoostingRegressor(
                max_depth=6,
                max_iter=200,
                learning_rate=0.08,
                random_state=42,
            )
        )
    raise ValueError(f"Unknown model: {model_name}")


def holdout_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, R² for next-day max (index 0) and min (index 1)."""
    out: dict[str, float] = {}
    for j, name in enumerate(["max", "min"]):
        yt = y_true[:, j]
        yp = y_pred[:, j]
        out[f"mae_{name}"] = float(mean_absolute_error(yt, yp))
        out[f"rmse_{name}"] = float(np.sqrt(mean_squared_error(yt, yp)))
        out[f"r2_{name}"] = float(r2_score(yt, yp)) if len(yt) > 2 else float("nan")
    return out


def groq_api_key() -> str:
    k = os.environ.get("GROQ_API_KEY", "").strip()
    if k:
        return k
    try:
        return str(st.secrets["GROQ_API_KEY"]).strip()
    except (FileNotFoundError, KeyError, TypeError, AttributeError):
        return ""


def _compact_daily_csv(df: pd.DataFrame, max_chars: int) -> str:
    """Small sample of rows for the LLM (full export is too many tokens for Groq free tier)."""
    cols = ["date", "precipitation", "temp_max", "temp_min", "wind", "weather"]
    d = df.sort_values("date")[cols]
    if len(d) <= 40:
        s = d.to_csv(index=False, date_format="%Y-%m-%d")
        if len(s) <= max_chars:
            return s
        return s[:max_chars] + "\n... [truncated]"
    head = d.head(20).to_csv(index=False, date_format="%Y-%m-%d")
    tail = d.tail(20).to_csv(index=False, date_format="%Y-%m-%d")
    omitted = len(d) - 40
    s = head + f"\n... ({omitted} rows omitted) ...\n" + tail
    if len(s) > max_chars:
        s = s[:max_chars] + "\n... [truncated]"
    return s


def build_ai_context(df: pd.DataFrame) -> str:
    """Compact text for the LLM — kept small for Groq on-demand token limits."""
    max_total = 3200
    max_csv = 1400
    parts: list[str] = []
    parts.append(f"Rows: {len(df)}")
    d0, d1 = df["date"].min(), df["date"].max()
    parts.append(f"Date range: {d0.date()} to {d1.date()} (daily rows)")
    parts.append("\n### Numeric summary")
    parts.append(
        df[["precipitation", "temp_max", "temp_min", "wind"]].describe().to_string()
    )
    parts.append("\n### Hottest days by temp_max (top 3)")
    top_hi = df.nlargest(3, "temp_max")[
        ["date", "temp_max", "temp_min", "wind", "precipitation", "weather"]
    ]
    parts.append(top_hi.to_string(index=False))
    parts.append("\n### Coldest days by temp_min (top 3)")
    top_lo = df.nsmallest(3, "temp_min")[
        ["date", "temp_max", "temp_min", "wind", "precipitation", "weather"]
    ]
    parts.append(top_lo.to_string(index=False))
    windiest = df.loc[df["wind"].idxmax()]
    parts.append("\n### Windiest single day")
    parts.append(
        f"date={windiest['date'].date()} wind_m_s={windiest['wind']} "
        f"temp_max={windiest['temp_max']} temp_min={windiest['temp_min']} weather={windiest['weather']}"
    )
    wettest = df.loc[df["precipitation"].idxmax()]
    parts.append("\n### Wettest single day (precipitation mm)")
    parts.append(
        f"date={wettest['date'].date()} precipitation={wettest['precipitation']} "
        f"temp_max={wettest['temp_max']} temp_min={wettest['temp_min']} weather={wettest['weather']}"
    )
    parts.append("\n### Row counts by weather label")
    parts.append(df["weather"].value_counts().to_string())
    parts.append("\n### Daily rows sample (CSV; middle omitted if long)")
    parts.append(_compact_daily_csv(df, max_csv))
    text = "\n".join(parts)
    if len(text) > max_total:
        text = text[:max_total] + "\n\n[Context truncated to fit API size limits]"
    return text


def ask_groq(question: str, data_context: str, api_key: str, model: str) -> str:
    if Groq is None:
        raise RuntimeError("groq package is not installed. Run: pip install groq")
    system = (
        "You are a concise assistant answering questions about a daily weather table. "
        "Temperatures are in °C, precipitation in mm, wind in m/s. "
        "Use only information supported by the DATA CONTEXT below. "
        "If the context does not contain enough information, say so briefly. "
        "When citing a day, include the date. Do not invent numbers."
    )
    user_msg = f"DATA CONTEXT:\n{data_context}\n\nUSER QUESTION:\n{question}"
    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
        max_tokens=1024,
    )
    return (resp.choices[0].message.content or "").strip()


def main():
    st.set_page_config(page_title="Weather", layout="wide")
    st.title("Weather Dashboard")

    df_all = load_data()
    min_d = df_all["date"].min().date()
    max_d = df_all["date"].max().date()
    all_weather = sorted(df_all["weather"].unique())

    with st.sidebar:
        st.header("Filters")
        date_range = st.date_input(
            "Date range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
        )
        # Range picker can return a 1-tuple (start only) before the end date is chosen.
        if isinstance(date_range, tuple):
            if len(date_range) == 2:
                d0, d1 = date_range
            elif len(date_range) == 1:
                d0 = d1 = date_range[0]
            else:
                d0, d1 = min_d, max_d
        else:
            d0 = d1 = date_range
        weather_pick = st.multiselect(
            "Weather type",
            options=all_weather,
            default=all_weather,
        )

    df = apply_filters(df_all, d0, d1, weather_pick)
    if df.empty:
        st.warning("No rows match the current filters.")
        return

    tab_preview, tab_metrics, tab_anim, tab_pred, tab_ai, tab_infer = st.tabs(
        [
            "Data Preview",
            "Data Metrics",
            "Data Visualization",
            "Data Prediction",
            "Ask AI",
            "Data Inference",
        ]
    )

    with tab_preview:
        # st.subheader("Data preview")
        max_rows = min(500, max(len(df), 1))
        # Streamlit requires min_value < max_value; a 1-row frame gives max_rows == 1.
        slider_max = max(max_rows, 2)
        n = st.slider(
            "Number of rows to show",
            min_value=1,
            max_value=slider_max,
            value=min(20, len(df)),
        )
        preview = df.head(n).copy()
        preview.index = preview["date"].dt.strftime("%Y-%m-%d")
        preview.index.name = None
        preview = preview.drop(columns=["date"])
        st.dataframe(preview, use_container_width=True)

    with tab_metrics:
        # st.subheader("Summary metrics")
        mean_daily = (df["temp_max"] + df["temp_min"]) / 2
        r1 = st.columns(4)
        r1[0].metric("Days in selection", f"{len(df):,}")
        r1[1].metric("Avg high (°C)", f"{df['temp_max'].mean():.1f}")
        r1[2].metric("Avg low (°C)", f"{df['temp_min'].mean():.1f}")
        r1[3].metric("Avg daily mean (°C)", f"{mean_daily.mean():.1f}")
        r2 = st.columns(4)
        r2[0].metric("Total precipitation (mm)", f"{df['precipitation'].sum():.1f}")
        r2[1].metric("Avg precipitation / day (mm)", f"{df['precipitation'].mean():.2f}")
        r2[2].metric("Avg wind (m/s)", f"{df['wind'].mean():.2f}")
        r2[3].metric("Max wind (m/s)", f"{df['wind'].max():.1f}")

    with tab_anim:
        st.subheader("1. Animation of the temperature patterns by month")
        anim_df = df.assign(
            month=df["date"].dt.month.map(lambda m: MONTH_LABELS[m - 1])
        )
        fig = px.scatter(
            anim_df,
            x="temp_min",
            y="temp_max",
            color="weather",
            animation_frame="month",
            labels={
                "temp_min": "Minimum Temperature",
                "temp_max": "Maximum Temperature",
                "weather": "Weather Type",
            },
            category_orders={"month": MONTH_LABELS},
        )
        x0, x1 = float(anim_df["temp_min"].min()), float(anim_df["temp_min"].max())
        y0, y1 = float(anim_df["temp_max"].min()), float(anim_df["temp_max"].max())
        pad_x = max(1.0, (x1 - x0) * 0.08) if x1 > x0 else 2.0
        pad_y = max(1.0, (y1 - y0) * 0.08) if y1 > y0 else 2.0
        xr = [x0 - pad_x, x1 + pad_x]
        yr = [y0 - pad_y, y1 + pad_y]
        fig.update_xaxes(range=xr, autorange=False)
        fig.update_yaxes(range=yr, autorange=False)
        for frame in fig.frames or []:
            frame.layout = go.Layout(
                xaxis=dict(range=xr, autorange=False),
                yaxis=dict(range=yr, autorange=False),
            )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("2. Daily min, mean, and max for one month")
        years_avail = sorted(df["date"].dt.year.unique().tolist())
        col_m, col_y = st.columns(2)
        with col_m:
            month_pick = st.selectbox(
                "Month",
                MONTH_LABELS,
                index=0,
                key="temp_month_line_pick",
            )
        with col_y:
            year_pick = st.selectbox(
                "Year",
                years_avail,
                index=len(years_avail) - 1,
                key="temp_year_line_pick",
            )
        m = MONTH_LABELS.index(month_pick) + 1
        m_df = df[
            (df["date"].dt.month == m) & (df["date"].dt.year == int(year_pick))
        ].sort_values("date")
        if m_df.empty:
            st.info("No rows for this month and year in the filtered data.")
        else:
            line_df = m_df.assign(
                daily_mean=(m_df["temp_min"] + m_df["temp_max"]) / 2
            )
            line_long = line_df.melt(
                id_vars=["date"],
                value_vars=["temp_min", "daily_mean", "temp_max"],
                var_name="series",
                value_name="temperature_c",
            )
            series_labels = {
                "temp_min": "Minimum (°C)",
                "daily_mean": "Daily mean (°C)",
                "temp_max": "Maximum (°C)",
            }
            line_long["series"] = line_long["series"].map(series_labels)
            fig_lines = px.line(
                line_long,
                x="date",
                y="temperature_c",
                color="series",
                title=f"Temperatures in {month_pick} {year_pick}",
                labels={
                    "date": "Date",
                    "temperature_c": "Temperature (°C)",
                    "series": "",
                },
            )
            fig_lines.update_layout(hovermode="x unified")
            st.plotly_chart(fig_lines, use_container_width=True)

        st.subheader("3. Precipitation histogram")
        bins = st.slider("Number of bins", 10, 60, 30, key="precip_bins")
        fig_hist = px.histogram(
            df,
            x="precipitation",
            nbins=bins,
            labels={"precipitation": "Precipitation (mm)", "count": "Days"},
            title="Distribution of daily precipitation",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        st.subheader("4. Weather type comparison")
        counts = df["weather"].value_counts().reset_index()
        counts.columns = ["weather", "days"]
        fig_bar = px.bar(
            counts,
            x="weather",
            y="days",
            color="weather",
            labels={"days": "Number of days", "weather": "Weather type"},
            title="Days recorded by weather type",
        )
        fig_bar.update_layout(showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    with tab_pred:
        st.subheader("TODO:")
        st.write("The content of this tab is intentionally commented out. It is your repsponsibility \
        to build your prediction model(s) and design the layout for this tab.  Please read the handout \
        to learn the actual prediction task for this tab.")
        #--------------------------------
        # Following code is intentionally commented out. I will write ToDos for students. 
        #--------------------------------
        # st.subheader("Next-day min / max from past x days")
        # st.caption(
        #     "Trains on **one row per calendar day** in the sidebar **date range** (weather filter ignored). "
        #     "Each sample uses the **x** days **d − x + 1 … d** to predict **max** and **min** on **d + 1**. "
        #     "**Raw** features stack daily lows/highs; **rolling summary** uses mean and std of lows/highs over the window "
        #     "(compact signal, common in short-lead temperature baselines). "
        #     "**Ridge** shrinks correlated lag coefficients (autoregressive linear model). "
        #     "**Random Forest** and **histogram gradient boosting** capture nonlinear lag effects without full ARIMA/Prophet."
        # )
        # series_df = daily_series_for_prediction(df_all, d0, d1)
        # if len(series_df) < 2:
        #     st.warning("Not enough daily rows in the selected date range.")
        # else:
        #     c_feat, c_mod = st.columns(2)
        #     with c_feat:
        #         feature_mode_label = st.selectbox(
        #             "Past-x features",
        #             [
        #                 "Raw — daily min & max for each of the x days (long vector)",
        #                 "Rolling summary — mean & std of min and max over the x days",
        #             ],
        #             index=0,
        #             key="pred_feature_mode",
        #         )
        #     with c_mod:
        #         model_name = st.selectbox(
        #             "Model",
        #             PRED_MODEL_CHOICES,
        #             index=1,
        #             key="pred_model_name",
        #         )
        #     feature_mode = (
        #         "rolling"
        #         if "Rolling summary" in feature_mode_label
        #         else "raw"
        #     )

        #     x_pred = st.number_input(
        #         "x — number of past days ending on d",
        #         min_value=1,
        #         max_value=120,
        #         value=7,
        #         step=1,
        #         key="pred_x_days",
        #     )
        #     x_int = int(x_pred)
        #     t_min = series_df["date"].min()
        #     t_max = series_df["date"].max()
        #     min_anchor = (t_min + pd.Timedelta(days=x_int - 1)).date()
        #     max_anchor = (t_max - pd.Timedelta(days=1)).date()
        #     if min_anchor > max_anchor:
        #         st.warning(
        #             "The sidebar date range is too short for this x (need room for x days before d and one day after d)."
        #         )
        #     else:
        #         default_d = max_anchor
        #         d_pick = st.date_input(
        #             "Reference day d (predict temperatures on d + 1 day)",
        #             value=default_d,
        #             min_value=min_anchor,
        #             max_value=max_anchor,
        #             key="pred_anchor_d",
        #         )

        #         X_all, y_all = build_supervised_arrays(series_df, x_int, feature_mode)
        #         min_train = max(20, x_int + 3)
        #         if X_all is None or len(X_all) < min_train:
        #             st.info(
        #                 "Not enough history in this date range to train the model "
        #                 f"(need at least {min_train} supervised rows for x = {x_int})."
        #             )
        #         else:
        #             split = max(1, int(len(X_all) * 0.8))
        #             X_train, X_test = X_all[:split], X_all[split:]
        #             y_train, y_test = y_all[:split], y_all[split:]
        #             reg = make_next_day_estimator(model_name)
        #             reg.fit(X_train, y_train)
        #             y_hat = reg.predict(X_test)
        #             met = holdout_metrics(y_test, y_hat)

        #             st.subheader("Evaluation — this combination (chronological hold-out, last 20%)")
        #             st.caption(
        #                 "Metrics are on **unseen future days** in the range (no shuffling). "
        #                 "Lower **MAE** / **RMSE** is better; **R²** closer to 1 explains more variance (can be negative if the split is hard)."
        #             )
        #             ev1, ev2, ev3, ev4 = st.columns(4)
        #             ev1.metric("MAE next-day max (°C)", f"{met['mae_max']:.3f}")
        #             ev2.metric("RMSE next-day max (°C)", f"{met['rmse_max']:.3f}")
        #             ev3.metric("MAE next-day min (°C)", f"{met['mae_min']:.3f}")
        #             ev4.metric("RMSE next-day min (°C)", f"{met['rmse_min']:.3f}")
        #             r2a, r2b = st.columns(2)
        #             r2a.metric("R² next-day max", f"{met['r2_max']:.3f}")
        #             r2b.metric("R² next-day min", f"{met['r2_min']:.3f}")
        #             err_sum = met["mae_max"] + met["mae_min"]
        #             st.info(
        #                 f"**Summary:** {model_name} with **{feature_mode_label.split(' —')[0].strip()}** features "
        #                 f"and **x = {x_int}** → combined hold-out MAE (max+min) = **{err_sum:.3f} °C**. "
        #                 "Compare this number across models or feature modes with the same x and date range."
        #             )

        #             feat, d_next, err = feature_for_anchor_day(
        #                 series_df, d_pick, x_int, feature_mode
        #             )
        #             if err:
        #                 st.error(err)
        #             else:
        #                 pred = reg.predict(feat.reshape(1, -1))[0]
        #                 pred_max, pred_min = float(pred[0]), float(pred[1])
        #                 st.markdown(
        #                     f"**Predicted for {d_next.date()}** (day after **{d_pick}**)"
        #                 )
        #                 p1, p2, p3 = st.columns(3)
        #                 p1.metric("Predicted max (°C)", f"{pred_max:.1f}")
        #                 p2.metric("Predicted min (°C)", f"{pred_min:.1f}")
        #                 d_next_n = pd.Timestamp(d_next).normalize()
        #                 row_next = series_df[
        #                     series_df["date"].dt.normalize() == d_next_n
        #                 ]
        #                 if not row_next.empty:
        #                     act = row_next.iloc[0]
        #                     p3.metric(
        #                         "Actual max / min (°C)",
        #                         f"{act['temp_max']:.1f} / {act['temp_min']:.1f}",
        #                     )
        #                 else:
        #                     p3.caption("No actual row for that day in the range (future or missing day).")

    with tab_ai:
        st.subheader("TODO:")
        st.write("You can type questions and test the AI function below. Please read the handout for \
        more details on how to build this AI feature. Please note that due to the token limits of the free tier of Groq API, \
        the AI function may only work for simple questions.")

        st.subheader("Ask AI about this weather data")
        # st.caption(
        #     "Uses the **Groq** API. Context comes from the **sidebar filters** "
        #     "(summary, extremes, weather counts, and a **compact** daily sample so requests stay within token limits)."
        # )
        key = groq_api_key()
        if not key:
            st.warning("Add `GROQ_API_KEY` in `.streamlit/secrets.toml` or the environment to use Ask AI.")
        elif Groq is None:
            st.error("Install the Groq SDK: `pip install groq`")
        else:
            model = st.selectbox(
                "Groq model",
                [
                    GROQ_DEFAULT_MODEL,
                    "llama-3.3-70b-versatile",
                    "mixtral-8x7b-32768",
                ],
                index=0,
                key="groq_model_pick",
            )
            q = st.text_area(
                "Your question",
                placeholder="e.g. When was the hottest day? When was the windiest day? Which month had the most rain?",
                height=100,
                key="groq_question",
            )
            if st.button("Ask", type="primary", key="groq_ask_btn"):
                if not (q or "").strip():
                    st.info("Type a question first.")
                else:
                    with st.spinner("Calling Groq…"):
                        try:
                            ctx = build_ai_context(df)
                            answer = ask_groq(q.strip(), ctx, key, model)
                            st.markdown(answer)
                        except Exception as e:
                            st.error(f"Request failed: {e}")

    with tab_infer:
        st.subheader("TODO:")
        st.write("In this tab, please design at least one inference task such as testing if the average \
        temperature is the same between June and July in 2012. It is your repsponsibility \
        to build your inference model and design the layout for this tab.")

if __name__ == "__main__":
    main()