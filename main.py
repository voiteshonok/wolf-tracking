
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
import plotly.express as px
import plotly.graph_objects as go
from pyproj import Transformer
from pathlib import Path

APP_TITLE = "🐺 Wolf Shelter Discovery Tool"
PAGE_TITLE = "Wolf Shelter Tracker"

UTM_CRS = "epsg:32634"
WGS84_CRS = "epsg:4326"
EASTING_ZONE_MOD = 1_000_000

MAPBOX_STYLE = "open-street-map"

DEFAULT_XLSX_PATH = Path("/home/slava/Public/UNI/Gagat 1-15 05 2025.xlsx")


def _add_lat_lon_from_utm(df: pd.DataFrame) -> pd.DataFrame:
    transformer = Transformer.from_crs(UTM_CRS, WGS84_CRS, always_xy=True)
    clean_easting = df["Easting"] % EASTING_ZONE_MOD
    lon, lat = transformer.transform(clean_easting.values, df["Northing"].values)

    out = df.copy()
    out["_EastingClean"] = clean_easting
    out["Lon"] = lon
    out["Lat"] = lat
    return out


def _filter_outliers_by_quantiles(df: pd.DataFrame) -> pd.DataFrame:
    lat_q01 = df["Lat"].quantile(0.0001)
    lat_q99 = df["Lat"].quantile(0.9999)
    lon_q01 = df["Lon"].quantile(0.0001)
    lon_q99 = df["Lon"].quantile(0.9999)

    return df[
        (df["Lat"] >= lat_q01)
        & (df["Lat"] <= lat_q99)
        & (df["Lon"] >= lon_q01)
        & (df["Lon"] <= lon_q99)
    ]


def _add_time_distance_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # 1. Создаем RoundedTs — округляем Timestamp до ближайшего часа
    out["RoundedTs"] = out["Timestamp"].dt.round("h")

    # 2. Сортируем по Timestamp, чтобы расчеты разницы (diff) были корректными
    out = out.sort_values("Timestamp").reset_index(drop=True)

    # 3. Считаем расстояние между текущей и ПРЕДЫДУЩЕЙ точкой (в метрах)
    # Используем формулу Пифагора для Easting и Northing
    out["Step_Dist"] = np.sqrt(out["Easting"].diff() ** 2 + out["Northing"].diff() ** 2)

    # 4. Считаем разницу во времени в часах (Hour_diff)
    # .dt.total_seconds() / 3600 переводит разницу из формата timedelta в число (часы)
    out["Hour_diff"] = out["RoundedTs"].diff().dt.total_seconds() / 3600

    return out


def _add_potential_flag(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hour"] = out["Timestamp"].dt.hour
    out["potential"] = 0
    out.loc[out["hour"].isin([10, 12, 14, 16]), "potential"] = 1
    return out


def _build_shelter_df(df: pd.DataFrame) -> pd.DataFrame:
    # 3. Prepare for DBSCAN (only on low-movement points)
    # Assuming you've already calculated 'potential' or speed
    # If not, let's just use all points for the demo:
    return df[df["potential"] == 1].copy() if "potential" in df.columns else df.copy()


def _plot_shelters(shelter_df: pd.DataFrame, eps_dist: int) -> None:
    # 4. Interactive Map Plotting
    st.subheader(f"Discovered Shelters (EPS: {eps_dist}m)")

    # Clean lat/lon to avoid Plotly silently dropping non-numeric points.
    map_df = shelter_df.copy()
    map_df["Lat"] = pd.to_numeric(map_df["Lat"], errors="coerce")
    map_df["Lon"] = pd.to_numeric(map_df["Lon"], errors="coerce")
    map_df = map_df.dropna(subset=["Lat", "Lon"])

    # Compute a zoom level that fits all points (approximate).
    lat_min = float(map_df["Lat"].min()) if not map_df.empty else 0.0
    lat_max = float(map_df["Lat"].max()) if not map_df.empty else 0.0
    lon_min = float(map_df["Lon"].min()) if not map_df.empty else 0.0
    lon_max = float(map_df["Lon"].max()) if not map_df.empty else 0.0
    lat_span = max(lat_max - lat_min, 1e-9)
    lon_span = max(lon_max - lon_min, 1e-9)
    # Slight margin so points aren’t on the edge; too much padding makes the first view too wide.
    span = max(lat_span, lon_span) * 1.06
    # Mapbox: higher zoom = closer. Heuristic was a bit low; nudge up so startup isn’t overly zoomed out.
    zoom = float(np.clip(np.log2(360.0 / span) + 0.55, 2.0, 18.0))
    center_lat = (lat_min + lat_max) / 2.0
    center_lon = (lon_min + lon_max) / 2.0

    fig = px.scatter_mapbox(
        map_df,
        lat="Lat",
        lon="Lon",
        color="Shelter_ID",
        hover_data=["Timestamp", "Easting", "Northing"],
        color_discrete_map={"-1": "black"},
        center={"lat": center_lat, "lon": center_lon},
        zoom=zoom,
        height=700,
    )
    fig.update_traces(marker=dict(size=14, opacity=0.9), marker_allowoverlap=True)

    # Add centroid cross for each cluster (excluding -1), matching the cluster color.
    color_by_label: dict[str, str] = {}
    for trace in fig.data:
        if getattr(trace, "name", None) is None:
            continue
        label = str(trace.name)
        color = getattr(getattr(trace, "marker", None), "color", None)
        if isinstance(color, str):
            color_by_label[label] = color

    clusters_only = map_df[map_df["Shelter_ID"] != "-1"]
    if not clusters_only.empty:
        clusters_only = clusters_only.copy()
        clusters_only["Lat"] = pd.to_numeric(clusters_only["Lat"], errors="coerce")
        clusters_only["Lon"] = pd.to_numeric(clusters_only["Lon"], errors="coerce")

        centroids = (
            clusters_only.groupby("Shelter_ID")[["Lat", "Lon"]].mean().reset_index()
        )

        n_bad = int(centroids["Lat"].isna().sum() + centroids["Lon"].isna().sum())
        st.caption(
            f"Cluster centroids computed: {len(centroids):,}. "
            f"Centroids with NaN lat/lon values: {n_bad:,}."
        )
        for _, row in centroids.iterrows():
            label = str(row["Shelter_ID"])
            if pd.isna(row["Lat"]) or pd.isna(row["Lon"]):
                continue
            fig.add_trace(
                go.Scattermapbox(
                    lat=[row["Lat"]],
                    lon=[row["Lon"]],
                    mode="text",
                    name=f"Center {label}",
                    text=[f"✕ {label}"],
                    textposition="middle center",
                    textfont=dict(size=28, color="black"),
                    hovertext=[f"Center: {label}"],
                    hoverinfo="text",
                    showlegend=False,
                )
            )
        st.dataframe(
            centroids.rename(columns={"Lat": "centroid_lat", "Lon": "centroid_lon"}),
            use_container_width=True,
        )

    # Do not set mapbox.bounds: it locks the viewport and prevents zooming out.
    # Initial framing is already done via center + zoom above.
    fig.update_layout(mapbox_style=MAPBOX_STYLE)
    fig.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0})
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"scrollZoom": True, "displayModeBar": True},
    )

    st.subheader("Movement direction overlay (timestamp order, UTM arrows)")

    path_df = shelter_df.copy()
    if "Timestamp" in path_df.columns:
        path_df["Timestamp"] = pd.to_datetime(path_df["Timestamp"], errors="coerce")
        path_df = path_df.sort_values("Timestamp")

    path_df["Northing"] = pd.to_numeric(path_df["Northing"], errors="coerce")
    if "_EastingClean" in path_df.columns:
        path_df["_EastingClean"] = pd.to_numeric(path_df["_EastingClean"], errors="coerce")
        x_col = "_EastingClean"
    else:
        path_df["Easting"] = pd.to_numeric(path_df["Easting"], errors="coerce")
        x_col = "Easting"

    path_df = path_df.dropna(subset=[x_col, "Northing"])

    fig2 = px.scatter(
        path_df,
        x=x_col,
        y="Northing",
        color="Shelter_ID",
        hover_data=["Timestamp", "Easting", "Northing"],
        color_discrete_map={"-1": "black"},
        height=700,
    )
    fig2.update_traces(marker=dict(size=10, opacity=0.9))
    fig2.update_yaxes(scaleanchor="x", scaleratio=1)
    fig2.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0})

    # Ensure all samples are in view (equal aspect can otherwise crop).
    if not path_df.empty:
        x_min = float(path_df[x_col].min())
        x_max = float(path_df[x_col].max())
        y_min = float(path_df["Northing"].min())
        y_max = float(path_df["Northing"].max())
        x_pad = (x_max - x_min) * 0.05 if x_max > x_min else 1.0
        y_pad = (y_max - y_min) * 0.05 if y_max > y_min else 1.0
        fig2.update_xaxes(range=[x_min - x_pad, x_max + x_pad])
        fig2.update_yaxes(range=[y_min - y_pad, y_max + y_pad])

    clusters_xy = path_df[path_df["Shelter_ID"] != "-1"]
    if not clusters_xy.empty:
        centers_xy = clusters_xy.groupby("Shelter_ID")[[x_col, "Northing"]].mean().reset_index()
        fig2.add_trace(
            go.Scatter(
                x=centers_xy[x_col],
                y=centers_xy["Northing"],
                mode="text",
                text=[str(x) for x in centers_xy["Shelter_ID"]],
                textposition="top center",
                textfont=dict(size=14, color="black"),
                name="Cluster labels",
                showlegend=False,
                hoverinfo="skip",
            )
        )

    for i in range(len(path_df) - 1):
        fig2.add_annotation(
            ax=float(path_df[x_col].iloc[i]),
            ay=float(path_df["Northing"].iloc[i]),
            x=float(path_df[x_col].iloc[i + 1]),
            y=float(path_df["Northing"].iloc[i + 1]),
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor="darkblue",
        )

    st.plotly_chart(fig2, use_container_width=True)


st.set_page_config(layout="wide", page_title=PAGE_TITLE)
st.title(APP_TITLE)
st.markdown(
    """
We try to find **periods when the wolf is not moving actively** (likely shelter/den time).

- This app is currently built to work with **one wolf at a time** (one uploaded track).
- The DBSCAN clusters are computed on **potential** points, but we plot **all points**.
  Anything that is **non-potential** or **not assigned to any cluster** is shown as **black (-1)**.
"""
)

# 1. Sidebar - File Upload & Parameters
st.sidebar.header("Settings")
uploaded_file = st.sidebar.file_uploader("Upload Wolf Data (XLSX)", type=["xlsx"])
eps_dist = st.sidebar.slider("DBSCAN EPS (Meters)", min_value=10, max_value=1000, value=500)
min_samples = st.sidebar.number_input("Min Samples (Pings)", min_value=1, value=8)

default_file_exists = DEFAULT_XLSX_PATH.exists()
if uploaded_file is None and default_file_exists:
    st.sidebar.caption(f"Using default file: `{DEFAULT_XLSX_PATH}`")
elif uploaded_file is None and not default_file_exists:
    st.sidebar.caption(f"Default file not found: `{DEFAULT_XLSX_PATH}`")

data_source = uploaded_file if uploaded_file is not None else (DEFAULT_XLSX_PATH if default_file_exists else None)

if data_source is not None:
    # Load Data
    df = pd.read_excel(data_source)

    # 2. Coordinate Conversion (UTM to Lat/Lon)
    # Assuming UTM 34N - Adjust EPSG if necessary
    df = _add_lat_lon_from_utm(df)

    df['Timestamp'] = pd.to_datetime(
        df['UTC_DATE'].dt.strftime('%Y-%m-%d') + ' ' + df['UTC_TIME']
    )

    for collar_id, wolf_df in df.groupby("CollarID"):

        st.subheader(f"Wolf {collar_id}")

        # 3. Filter the dataframe
        # We keep only the rows that fall WITHIN the [0.01, 0.99] range for BOTH columns
        clean_df = _filter_outliers_by_quantiles(wolf_df).copy()

        clean_df = _add_time_distance_features(clean_df)

        # 5. Ищем аномалии (где разница не равна 2 часам)
        # Мы игнорируем первую строку (index 0), так как там всегда будет NaN
        working_df = clean_df[(clean_df["Hour_diff"] == 2) | (clean_df["Hour_diff"].notna())].copy()
        working_df = _add_potential_flag(working_df)
        working_df["hour_bin"] = (working_df["hour"] // 2) * 2

        # Run DBSCAN on potential points, but plot *all* points.
        clustered_points_df = _build_shelter_df(working_df)
        working_df = working_df.copy()
        working_df["Shelter_ID"] = "-1"

        if not clustered_points_df.empty:
            coords = np.column_stack(
                [
                    (
                        clustered_points_df["_EastingClean"]
                        if "_EastingClean" in clustered_points_df.columns
                        else clustered_points_df["Easting"]
                    )
                    % EASTING_ZONE_MOD,
                    clustered_points_df["Northing"].values,
                ]
            )
            db = DBSCAN(eps=eps_dist, min_samples=min_samples).fit(coords)
            working_df.loc[clustered_points_df.index, "Shelter_ID"] = db.labels_.astype(str)

            st.caption(
                f"Points plotted: {len(working_df):,}. "
                f"Potential points clustered: {len(clustered_points_df):,}. "
                f"Black (-1 / non-potential): {(working_df['Shelter_ID'] == '-1').sum():,}."
            )
            _plot_shelters(working_df, eps_dist)

            # Summary Statistics
            n_clusters = len([c for c in set(db.labels_) if c != -1])
            st.write(f"**Found {n_clusters} distinct shelters.**")

            st.subheader("Step distance summary by hour")
            st.caption(
                "Each row is a 2-hour window: hour=0 means 0–2, hour=2 means 2–4, etc. "
                "`Step_Dist` is the distance (meters) between consecutive points."
            )
            hour_summary = working_df.groupby("hour_bin").Step_Dist.agg(["mean", "std", "count"])
            st.dataframe(hour_summary, use_container_width=False)
        else:
            st.warning("No potential shelter points found. Adjust your speed/potential logic!")
else:
    st.info("Please upload an Excel file to begin.")