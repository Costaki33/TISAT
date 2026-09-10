"""Query RRC UIC wells and H10 monthly injection from data.texas.gov (Socrata).

Adapted for TISAT from RRC_B3_TXNET_DQC/src/injection/rrc.py: fetch wells,
keep those inside a search radius of an earthquake, then pull H10 monthly
volume/pressure only for those UIC numbers. The merged result uses the same
column schema as TISAT's B3 monthly pipeline.
"""

import os
import time
import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SOCRATA_DOMAIN = "data.texas.gov"
RRC_WELLS_DATASET = "givw-z9t4"
RRC_INJ_DATASET = "qq2j-f2zm"
SOCRATA_PAGE_SIZE = 10_000
UIC_IN_CHUNK = 40
DEPTH_CUTOFF_FT = 7000.0
POST_EVENT_BUFFER_DAYS = 180

WELL_SELECT = (
    "uic_number, api_no, lease_name, well_no_display, latitude_nad83, "
    "longitude_nad83, h1_date, top_inj_zone, bot_inj_zone"
)
INJ_SELECT = "uic_no, formatted_date, vol_liq, inj_press_avg"


def _log(message):
    print(f"[{datetime.datetime.now().replace(microsecond=0)}] {message}")


def _normalize_id(value):
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none"}:
        return ""
    try:
        number = float(text)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return text


def haversine_distance_series(lat1_series, lon1_series, lat2_series, lon2_series):
    lat1_rad = np.radians(lat1_series)
    lon1_rad = np.radians(lon1_series)
    lat2_rad = np.radians(lat2_series)
    lon2_rad = np.radians(lon2_series)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return 6371.0 * c


def load_rrc_credentials():
    """Load Socrata credentials from env vars, then optional credentials.py."""
    username = os.environ.get("RRC_USERNAME", "")
    password = os.environ.get("RRC_PASSWORD", "")
    app_token = os.environ.get("RRC_APP_TOKEN", "") or None

    try:
        import credentials as cred
    except ImportError:
        cred = None

    if cred is not None:
        username = username or getattr(cred, "RRC_USERNAME", "") or ""
        password = password or getattr(cred, "RRC_PASSWORD", "") or ""
        if not app_token:
            app_token = getattr(cred, "RRC_APP_TOKEN", None) or None

    placeholder_markers = ("your_socrata", "your_texnet")
    if any(marker in str(username).lower() for marker in placeholder_markers):
        username = ""
    if any(marker in str(password).lower() for marker in placeholder_markers):
        password = ""
    if app_token and "your_socrata" in str(app_token).lower():
        app_token = None

    return username, password, app_token


def build_socrata_client():
    try:
        from sodapy import Socrata
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency sodapy. Install TISAT requirements with: pip install -r requirements.txt"
        ) from exc

    username, password, app_token = load_rrc_credentials()
    client_kwargs = {"timeout": 200}
    if username and password:
        client_kwargs["username"] = username
        client_kwargs["password"] = password
        _log("Connecting to data.texas.gov with Socrata username/password.")
    else:
        _log("Connecting to data.texas.gov anonymously (set RRC_APP_TOKEN or credentials.py if rate-limited).")

    return Socrata(SOCRATA_DOMAIN, app_token, **client_kwargs)


def _fetch_pages(client, dataset, *, select, where, order=None):
    frames = []
    offset = 0
    while True:
        last_error = None
        page = None
        for attempt in range(1, 4):
            try:
                request_kwargs = {
                    "select": select,
                    "where": where,
                    "limit": SOCRATA_PAGE_SIZE,
                    "offset": offset,
                }
                if order:
                    request_kwargs["order"] = order
                records = client.get(dataset, **request_kwargs)
                page = pd.DataFrame.from_records(records)
                break
            except Exception as exc:
                last_error = exc
                _log(f"RRC page offset {offset} failed on attempt {attempt}/3: {exc}")
                time.sleep(5 * attempt)
        if page is None:
            raise RuntimeError(f"RRC fetch failed after 3 attempts: {last_error}")
        if page.empty:
            break
        frames.append(page)
        if len(page) < SOCRATA_PAGE_SIZE:
            break
        offset += SOCRATA_PAGE_SIZE
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def fetch_rrc_wells(client):
    _log(f"Querying RRC UIC wells ({RRC_WELLS_DATASET}) for injection types 1 and 2...")
    where = "uic_type_injection = 1 OR uic_type_injection = 2"
    wells = _fetch_pages(client, RRC_WELLS_DATASET, select=WELL_SELECT, where=where)
    if wells.empty:
        _log("ERROR: RRC well query returned no records.")
        return wells

    wells["latitude_nad83"] = pd.to_numeric(wells.get("latitude_nad83"), errors="coerce")
    wells["longitude_nad83"] = pd.to_numeric(wells.get("longitude_nad83"), errors="coerce")
    wells = wells[wells["latitude_nad83"].notna() & wells["longitude_nad83"].notna()].copy()
    wells = wells[(wells["latitude_nad83"] != 0) & (wells["longitude_nad83"] != 0)].copy()
    wells["uic_number"] = wells["uic_number"].map(_normalize_id)
    wells = wells[wells["uic_number"].ne("")].copy()
    _log(f"Fetched {len(wells)} RRC wells with valid coordinates.")
    return wells


def filter_wells_by_radius(wells, earthquake_lat, earthquake_lon, range_km):
    distance = haversine_distance_series(
        earthquake_lat, earthquake_lon, wells["latitude_nad83"], wells["longitude_nad83"]
    )
    nearby = wells.copy()
    nearby["Distance from Earthquake (km)"] = distance.round(2)
    nearby = nearby[nearby["Distance from Earthquake (km)"] <= range_km].copy()
    _log(f"Kept {len(nearby)} RRC wells within {range_km} km of the epicenter.")
    return nearby


def fetch_h10_for_uics(client, uic_numbers, start_date, end_date):
    uics = [uic for uic in (_normalize_id(value) for value in uic_numbers) if uic]
    if not uics:
        return pd.DataFrame()

    start_text = start_date.strftime("%Y-%m-%dT%H:%M:%S")
    end_text = end_date.strftime("%Y-%m-%dT%H:%M:%S")
    frames = []
    n_chunks = (len(uics) + UIC_IN_CHUNK - 1) // UIC_IN_CHUNK
    _log(
        f"Querying RRC H10 monthly injection ({RRC_INJ_DATASET}) for {len(uics)} UIC numbers "
        f"from {start_date.date()} to {end_date.date()}..."
    )

    for chunk_idx in range(n_chunks):
        chunk = uics[chunk_idx * UIC_IN_CHUNK : (chunk_idx + 1) * UIC_IN_CHUNK]
        in_list = ",".join(f"'{uic}'" for uic in chunk)
        where = (
            f"uic_no in ({in_list}) AND formatted_date >= '{start_text}' "
            f"AND formatted_date < '{end_text}'"
        )
        page = _fetch_pages(
            client,
            RRC_INJ_DATASET,
            select=INJ_SELECT,
            where=where,
            order="formatted_date, uic_no",
        )
        if not page.empty:
            frames.append(page)
        _log(f"H10 chunk {chunk_idx + 1}/{n_chunks}: {len(page)} records")

    if not frames:
        return pd.DataFrame()
    injection = pd.concat(frames, ignore_index=True)
    injection["uic_no"] = injection["uic_no"].map(_normalize_id)
    _log(f"Fetched {len(injection)} RRC monthly injection records.")
    return injection


def map_rrc_to_tisat_monthly(wells, injection):
    """Join RRC wells + H10 rows into TISAT's B3 merged monthly schema."""
    well_out = pd.DataFrame()
    well_out["InjectionWellId"] = wells["uic_number"].map(_normalize_id)
    well_out["APINumber"] = wells.get("api_no", pd.Series(dtype=str)).astype(str).str.strip()
    well_out["SurfaceHoleLatitude"] = pd.to_numeric(wells["latitude_nad83"], errors="coerce")
    well_out["SurfaceHoleLongitude"] = pd.to_numeric(wells["longitude_nad83"], errors="coerce")

    bottom = pd.to_numeric(wells.get("bot_inj_zone"), errors="coerce")
    top = pd.to_numeric(wells.get("top_inj_zone"), errors="coerce")
    well_out["MeasuredDepthFt"] = bottom.fillna(top)
    well_out["PermittedIntervalBottomFt"] = bottom
    well_out["PermittedIntervalTopFt"] = top
    well_out["PermittedWellDepthClassification"] = well_out["MeasuredDepthFt"].apply(
        lambda depth: "Deep" if pd.notna(depth) and depth >= DEPTH_CUTOFF_FT else "Shallow"
    )
    well_out["CompletedWellDepthClassification"] = well_out["PermittedWellDepthClassification"]

    inj_out = pd.DataFrame()
    inj_out["InjectionWellId"] = injection["uic_no"].map(_normalize_id)
    inj_out["StartOfMonthDate"] = pd.to_datetime(injection.get("formatted_date"), errors="coerce").dt.strftime("%Y-%m-%d")
    inj_out["InjectedLiquidBBL"] = pd.to_numeric(injection.get("vol_liq"), errors="coerce")
    inj_out["InjectedPSIG"] = pd.to_numeric(injection.get("inj_press_avg"), errors="coerce")
    inj_out = inj_out[inj_out["InjectionWellId"].ne("")].copy()

    merged = pd.merge(well_out, inj_out, on="InjectionWellId", how="inner")
    _log(f"Merged RRC wells and H10 injection into {len(merged)} monthly rows.")
    return merged


def closest_rrc_wells_to_earthquake(
    earthquake_info,
    range_km,
    year_cutoff,
    output_dir,
):
    """Fetch RRC monthly injection near an earthquake and write a B3-style merged CSV.

    Returns the merged CSV path, or None if no wells/records were found.
    """
    earthquake_lat = earthquake_info["Latitude"]
    earthquake_lon = earthquake_info["Longitude"]
    origin = datetime.datetime.strptime(earthquake_info["Origin Date"], "%Y-%m-%d")
    start_date = origin - datetime.timedelta(days=365 * int(year_cutoff))
    end_date = origin + datetime.timedelta(days=POST_EVENT_BUFFER_DAYS)

    client = build_socrata_client()
    try:
        wells = fetch_rrc_wells(client)
        if wells.empty:
            return None
        nearby_wells = filter_wells_by_radius(wells, earthquake_lat, earthquake_lon, range_km)
        if nearby_wells.empty:
            _log(f"ERROR: No RRC wells found within {range_km} km of the epicenter.")
            return None
        injection = fetch_h10_for_uics(
            client,
            nearby_wells["uic_number"].unique(),
            start_date,
            end_date + datetime.timedelta(days=1),
        )
    finally:
        try:
            client.close()
        except Exception:
            pass

    if injection is None or injection.empty:
        _log("ERROR: RRC H10 query returned no monthly injection records for nearby wells.")
        return None

    merged = map_rrc_to_tisat_monthly(nearby_wells, injection)
    if merged.empty:
        _log("ERROR: RRC well/injection merge produced no rows.")
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    merged_path = output_dir / "merged_RRC_Monthly_Data_with_Well_Information.csv"
    merged.to_csv(merged_path, index=False)
    _log(f"Saved merged RRC monthly data to {merged_path}")
    return str(merged_path)
