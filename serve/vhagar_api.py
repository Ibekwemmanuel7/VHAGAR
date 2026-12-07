"""VHAGAR fire API: serves the real GOES FDC detections and clustered events.

Self-hosted, no external services. It reads the cached FDC detection parquet
(data/detections), clusters detections into fire events with VHAGAR's own
parallax-aware fusion (harmonize.fusion.cluster_detections), and serves the
result as GeoJSON in the shape vhagar_console.html expects:

    GET /api/detections?region=&days=   point features (FDC pixels)
    GET /api/events?region=&days=       polygon features (clustered events)
    GET /api/export/geojson?region=&days=   events as a download
    GET /console                        the operations console
    GET /api/health

Honesty note. GOES FDC gives us position, FRP, brightness temperature,
confidence, view zenith and time. It does NOT give spread risk, fire weather,
or a validated burned area, so those fields are absent here rather than
invented. The event polygon is the convex hull of a cluster's detection
pixels: a DETECTION FOOTPRINT, not a burned-area measurement. The console is
told schema="fdc" so it labels every number for what it is.

Run:
    pip install fastapi uvicorn pandas pyarrow numpy
    uvicorn serve.vhagar_api:app --reload
    open http://127.0.0.1:8000/console
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

# We reuse VHAGAR's own parallax-aware GEO/LEO tolerance (the measured
# footprint-quantisation + terrain-parallax radius) and the same single-link
# rule as harmonize.fusion.cluster_detections; only the neighbour search is
# swapped for a KD-tree so it scales to the full CONUS week.
from vhagar.harmonize.fusion import SENSOR_TOLERANCE_M, geo_leo_tolerance_m  # noqa: E402

MAX_GAP_S = 12 * 3600  # same 12 h temporal link as cluster_detections

DET_DIR = Path(os.environ.get("VHAGAR_DET_DIR", _ROOT / "data" / "detections" / "detections"))
CONSOLE = _ROOT / "vhagar_console.html"
EVIDENCE = _ROOT / "vhagar_evidence.html"
PARCEL = _ROOT / "vhagar_parcel.html"
CACHE_DIR = _ROOT / "serve" / ".cache"
# A prebuilt, self-contained snapshot committed to the repo so a hosted deploy
# (Render, a container) starts instantly with no raw parquet and no clustering.
# Set VHAGAR_FROZEN=1 to force it; it is also used automatically when the raw
# detection dataset is absent (the usual case on a fresh clone / a slim image).
FROZEN_DIR = Path(os.environ.get("VHAGAR_FROZEN_DIR", _ROOT / "serve" / "demo"))
# Near-real-time deploy: a scheduled job publishes a fresh snapshot tarball
# (detections.parquet + events.pkl) at this URL, e.g. a rolling GitHub Release
# asset. When set, the API pulls it on load and on every background refresh, so
# a free (sleeping) host still serves the latest feed on each wake without any
# always-on ingester. Falls back to the committed demo if the fetch fails.
SNAPSHOT_URL = os.environ.get("VHAGAR_SNAPSHOT_URL", "").strip()

# Region windows in lon/lat, matching the console's region picker.
REGIONS: dict[str, dict] = {
    "california": {"label": "California / US West", "bbox": (-124.6, 32.0, -114.0, 42.3)},
    "us_west":    {"label": "US West",             "bbox": (-125.0, 31.0, -102.0, 49.2)},
    "conus":      {"label": "Continental US",      "bbox": (-125.0, 24.0, -66.5, 49.0)},
    # Texas to Virginia: the Lillie Earth Intelligence US market (docs/25).
    "us_south":   {"label": "US South",            "bbox": (-106.7, 24.4, -75.2, 37.0)},
    "canada":     {"label": "Canada",              "bbox": (-141.0, 49.0, -52.0, 83.5)},
    "europe":     {"label": "Europe",              "bbox": (-25.0, 34.0, 45.0, 72.0)},
}

# Minimum detections before a cluster is drawn as an event polygon; smaller
# clusters stay as individual detection points only.
MIN_EVENT_DETECTIONS = 4
# Cap on points returned per request so the browser stays responsive; the
# strongest FRP pixels are kept.
MAX_POINTS = 5000
# Bound the O(n^2) clustering per tile.
MAX_DET_PER_TILE = 3000


def _conf_pct(v):
    """Normalize a detection confidence to a 0-100 percent, or None.

    The sources disagree: GOES ABI FDC gives a 0-1 fraction, MODIS FIRMS a
    0-100 integer, and VIIRS FIRMS a category ('l'/'n'/'h' = low/nominal/high).
    A blind float() on the VIIRS category raises and 500s the endpoint, which
    dropped every source (GOES included) from the console. Handle all three."""
    try:
        if v is None or pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    s = str(v).strip().lower()
    if s in ("", "nan", "<na>", "none"):
        return None
    try:
        x = float(s)
        return round(x * 100) if x <= 1.0 else round(x)
    except ValueError:
        return {"l": 30, "n": 70, "h": 95, "low": 30, "nominal": 70, "high": 95}.get(s)


def _sensor_from_granule(key: str) -> str:
    if not isinstance(key, str):
        return "GOES"
    if "_G19_" in key:
        return "GOES-19"
    if "_G18_" in key:
        return "GOES-18"
    if "_G16_" in key:
        return "GOES-16"
    return "GOES"


def _dataset_sig() -> list:
    """Cheap fingerprint of the detection dataset: mtime + size of its manifest
    and config, not a walk of all 1600+ partition files."""
    marks = []
    for name in ("_manifest.jsonl", "_config.json"):
        p = DET_DIR.parent / name
        if p.exists():
            st = p.stat()
            marks.append([name, round(st.st_mtime, 3), st.st_size])
    if not marks:
        st = DET_DIR.stat()
        marks.append(["dir", round(st.st_mtime, 3)])
    return marks


def _events_to_json(events: list[dict]) -> bytes:
    """Serialise event records as JSON. Used instead of pickle so a snapshot
    fetched over the network can never execute code on load. The private
    ``_t0``/``_t1`` timestamps are dropped and reconstructed from
    ``first_seen``/``last_seen`` on read."""
    def enc(o):
        if isinstance(o, pd.Timestamp):
            return o.isoformat()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(f"not JSON serialisable: {type(o)}")

    slim = []
    for e in events:
        d = {k: v for k, v in e.items() if k not in ("_t0", "_t1")}
        if "bbox" in d:
            d["bbox"] = list(d["bbox"])
        slim.append(d)
    return json.dumps(slim, default=enc).encode("utf-8")


def _events_from_json(raw: bytes) -> list[dict]:
    """Inverse of ``_events_to_json``; rebuilds the private timestamp fields and
    the bbox tuple the serving code expects."""
    events = json.loads(raw)
    for e in events:
        e["_t0"] = pd.Timestamp(e["first_seen"])
        e["_t1"] = pd.Timestamp(e["last_seen"])
        if "bbox" in e:
            e["bbox"] = tuple(e["bbox"])
    return events


def _read_events_file(path: Path) -> list[dict]:
    """Load an events sidecar, preferring JSON. A legacy ``events.pkl`` is only
    read from a local, trusted path (frozen demo / on-disk cache), never from a
    network download."""
    js = path.with_suffix(".json")
    if js.exists():
        return _events_from_json(js.read_bytes())
    if path.exists():  # legacy local pickle; trusted local file only
        import pickle
        return pickle.loads(path.read_bytes())
    raise FileNotFoundError(f"no events sidecar at {js} or {path}")


def _load_snapshot_url(url: str) -> tuple[pd.DataFrame, list[dict]]:
    """Download a snapshot tarball and load it. The tarball holds a
    ``detections.parquet`` and an ``events.json`` at any depth; we extract by
    basename only (no path traversal) into a temp dir. The source is our own
    published asset, but the extraction is sanitised regardless."""
    import io
    import tarfile
    import tempfile
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "vhagar-api"})
    with urllib.request.urlopen(req, timeout=90) as resp:  # noqa: S310 (our asset)
        raw = resp.read()
    dest = Path(tempfile.mkdtemp(prefix="vhagar_snap_"))
    wanted = {"detections.parquet", "events.json"}
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            for member in tf.getmembers():
                base = os.path.basename(member.name)
                if member.isfile() and base in wanted:
                    member.name = base  # flatten, drop any directory component
                    tf.extract(member, dest)
        df_p, ev_p = dest / "detections.parquet", dest / "events.json"
        if not (df_p.exists() and ev_p.exists()):
            raise FileNotFoundError("snapshot tarball missing detections.parquet or events.json")
        # JSON, never pickle: a network-fetched asset must not be able to run code.
        return pd.read_parquet(df_p), _events_from_json(ev_p.read_bytes())
    finally:
        shutil.rmtree(dest, ignore_errors=True)


def _build_state() -> tuple[pd.DataFrame, list[dict]]:
    """Load all FDC detections once and precompute clustered events per tile.

    Returns (detections dataframe, event records). Cached for process lifetime.
    """
    # Near-real-time deploy: pull the freshest published snapshot. Tried first so
    # a background refresh keeps the feed current; any failure falls through to
    # the committed demo (below) rather than taking the service down.
    if SNAPSHOT_URL:
        try:
            return _tag("snapshot", *_load_snapshot_url(SNAPSHOT_URL))
        except Exception as exc:  # network / format problem: keep serving
            print(f"[vhagar-api] snapshot fetch failed ({exc}); using fallback",
                  file=sys.stderr)

    # Frozen deploy: load the committed snapshot directly and skip the raw read
    # + clustering entirely. Explicit via VHAGAR_FROZEN, or automatic when the
    # raw dataset is missing but a bundled snapshot is present.
    fz_df, fz_ev = FROZEN_DIR / "detections.parquet", FROZEN_DIR / "events.pkl"
    fz_has_events = fz_ev.exists() or fz_ev.with_suffix(".json").exists()
    if (os.environ.get("VHAGAR_FROZEN") or not DET_DIR.exists()) and fz_df.exists() and fz_has_events:
        return _tag("frozen", pd.read_parquet(fz_df), _read_events_file(fz_ev))

    if not DET_DIR.exists():
        raise FileNotFoundError(f"no FDC parquet under {DET_DIR}")

    # Disk cache: skip the read + cluster (about 45 s) when the dataset is
    # unchanged. Fingerprint from the dataset manifest (cheap) rather than
    # walking every partition file (~7 s over a network mount). Set
    # VHAGAR_NO_CACHE=1 to force a rebuild; any cache problem falls through to a
    # clean recompute.
    sig = _dataset_sig()
    df_cache, ev_cache, sig_cache = (CACHE_DIR / "detections.parquet",
                                     CACHE_DIR / "events.json", CACHE_DIR / "sig.json")
    if not os.environ.get("VHAGAR_NO_CACHE") and df_cache.exists() and ev_cache.exists() and sig_cache.exists():
        try:
            if json.loads(sig_cache.read_text()) == sig:
                return _tag("cache", pd.read_parquet(df_cache),
                            _events_from_json(ev_cache.read_bytes()))
        except (OSError, ValueError) as exc:
            print(f"[vhagar-api] cache read failed ({exc}); rebuilding", file=sys.stderr)

    df = pd.read_parquet(DET_DIR)
    df["t"] = _to_naive_utc(df["t"])
    df["sensor"] = df["granule_key"].map(_sensor_from_granule)
    events = _cluster_all(df)
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(df_cache)
        ev_cache.write_bytes(_events_to_json(events))
        sig_cache.write_text(json.dumps(sig))
    except OSError:
        pass
    return _tag("raw", df, events)


def _sensor_family(name) -> str:
    """Map a display sensor name (GOES-18, VIIRS-SNPP, MODIS) to the family key
    used in SENSOR_TOLERANCE_M."""
    n = str(name).lower()
    if "viirs" in n:
        return "viirs"
    if "modis" in n:
        return "modis"
    return "goes"


def _tol_vector(vza: np.ndarray, sensor: np.ndarray | None = None) -> np.ndarray:
    """Per-detection matching radius (m). Where a GEO view zenith is known, use
    VHAGAR's parallax-aware tolerance; otherwise fall back to the detection's own
    sensor footprint (VIIRS ~1.1 km, MODIS ~3 km, GOES ~6 km), so a polar (LEO)
    detection is not matched with the coarse GEO buffer."""
    par = geo_leo_tolerance_m(np.nan_to_num(vza, nan=45.0), 1000.0)
    if sensor is None:
        base = np.full(np.shape(vza), SENSOR_TOLERANCE_M["goes"], dtype=float)
    else:
        base = np.array([SENSOR_TOLERANCE_M[_sensor_family(s)] for s in sensor], dtype=float)
    out = np.where(np.isnan(vza), base, par)
    return np.maximum(out.astype(float), 1000.0)


def _fast_groups(x, y, tsec, tol):
    """Single-link clusters (same rule as cluster_detections: join when planar
    separation <= max of the two tolerances AND time gap <= 12 h), via a
    KD-tree so it is O(n log n) not O(n^2)."""
    n = len(x)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    if n > 1:
        pairs = cKDTree(np.column_stack([x, y])).query_pairs(float(tol.max()), output_type="ndarray")
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]
            d2 = (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2
            tmax = np.maximum(tol[i], tol[j])
            ok = (d2 <= tmax * tmax) & (np.abs(tsec[i] - tsec[j]) <= MAX_GAP_S)
            for a, b in pairs[ok]:
                ra, rb = find(int(a)), find(int(b))
                if ra != rb:
                    parent[rb] = ra
    groups: dict[int, list[int]] = {}
    for k in range(n):
        groups.setdefault(find(k), []).append(k)
    return list(groups.values())


def _cluster_all(df: pd.DataFrame) -> list[dict]:
    """Cluster per tile across the whole window using VHAGAR fusion, then
    reduce each cluster to a compact, honest event record."""
    records: list[dict] = []
    for _tile, g in df.groupby("tile_id", sort=False):
        if len(g) > MAX_DET_PER_TILE:
            g = g.sort_values("frp_mw", ascending=False).head(MAX_DET_PER_TILE)
        x = g["x"].to_numpy(float)
        y = g["y"].to_numpy(float)
        tsec = (g["t"].astype("int64").to_numpy()) / 1e9
        sens = g["sensor"].to_numpy() if "sensor" in g else None
        tol = _tol_vector(g["view_zenith_deg"].to_numpy(float), sens)
        for members in _fast_groups(x, y, tsec, tol):
            if len(members) < MIN_EVENT_DETECTIONS:
                continue
            rec = _event_record(g.iloc[members])
            if rec is not None:
                records.append(rec)
    # stable, strongest first
    records.sort(key=lambda r: (r["_frp_sort"]), reverse=True)
    for i, r in enumerate(records, 1):
        r["event_id"] = i
        r["label"] = f"Cluster {i}"
    return records


def _convex_hull(pts: np.ndarray) -> np.ndarray:
    """Monotonic-chain convex hull of an (n,2) lon/lat array. Returns closed ring."""
    p = np.unique(pts, axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for q in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    upper = []
    for q in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    ring = np.array(lower[:-1] + upper[:-1])
    return np.vstack([ring, ring[0]])


def _hull_area_perimeter(ring: np.ndarray, lat0: float) -> tuple[float, float]:
    """Footprint area (ha) and perimeter (km) of a lon/lat ring via a local
    equirectangular projection about lat0."""
    mx = 111_320.0 * math.cos(math.radians(lat0))
    my = 110_540.0
    xs = (ring[:, 0] - ring[0, 0]) * mx
    ys = (ring[:, 1] - ring[0, 1]) * my
    area = 0.5 * abs(np.sum(xs[:-1] * ys[1:] - xs[1:] * ys[:-1]))
    seg = np.sqrt(np.diff(xs) ** 2 + np.diff(ys) ** 2)
    return area / 10_000.0, float(seg.sum()) / 1000.0


def _event_record(rows: pd.DataFrame) -> dict | None:
    lon = rows["lon"].to_numpy(dtype=float)
    lat = rows["lat"].to_numpy(dtype=float)
    ring = _convex_hull(np.column_stack([lon, lat]))
    if len(ring) < 4:
        return None
    clat, clon = float(lat.mean()), float(lon.mean())
    area_ha, perim_km = _hull_area_perimeter(ring, clat)
    frp = rows["frp_mw"].to_numpy(dtype=float)
    frp_valid = frp[~np.isnan(frp)]
    total = float(np.nansum(frp)) if frp_valid.size else None
    mx = float(np.nanmax(frp)) if frp_valid.size else None
    mean = float(np.nanmean(frp)) if frp_valid.size else None
    t0, t1 = rows["t"].min(), rows["t"].max()
    return {
        "geometry": [[[round(float(x), 4), round(float(y), 4)] for x, y in ring]],
        "centroid_lat": round(clat, 4), "centroid_lon": round(clon, 4),
        "n_detections": int(len(rows)),
        "total_frp_mw": None if total is None else round(total, 1),
        "max_frp_mw": None if mx is None else round(mx, 1),
        "mean_frp_mw": None if mean is None else round(mean, 1),
        "footprint_ha": round(area_ha, 1), "perimeter_km": round(perim_km, 1),
        "first_seen": t0.isoformat(), "last_seen": t1.isoformat(),
        "sensors": ", ".join(sorted(rows["sensor"].unique())),
        "bbox": (float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())),
        "_t0": t0, "_t1": t1,
        "_frp_sort": (mx if mx is not None else 0.0),
    }


def _window(df: pd.DataFrame, days: int) -> pd.Timestamp:
    return df["t"].max() - timedelta(days=days)


def _in_bbox(lon, lat, bbox) -> bool:
    w, s, e, n = bbox
    return (w <= lon <= e) and (s <= lat <= n)


# ------------------------------------------------------------------ live state
# One in-memory (df, events) snapshot, swapped atomically. A background thread
# rebuilds it on a schedule so a running server picks up newly ingested granules
# without a restart, and requests never block on the ~30 s clustering: they read
# the last-good snapshot until the new one is ready.
_STATE: tuple[pd.DataFrame, list[dict]] | None = None
_BUILD_LOCK = threading.Lock()
_REFRESH_COUNT = 0
_LAST_REFRESH: float | None = None
# Provenance of the current _STATE: "snapshot" (live network pull), "cache"/"raw"
# (local live rebuild), or "frozen" (the committed demo bundle). Used to label the
# feed honestly and to refuse downgrading a live feed to the demo on a blip.
_STATE_SOURCE: str | None = None
# A live feed whose newest detection is older than this is reported "stale"
# (e.g. the snapshot cron died). GOES FDC is near-real-time, so a healthy feed is
# minutes old; FIRMS NRT can lag, hence a generous bound.
STALE_HOURS = float(os.environ.get("VHAGAR_STALE_HOURS", "12") or 12)


_build_ctx = threading.local()


def _tag(source: str, df: pd.DataFrame, events: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    """Stash the just-built state's provenance on a thread-local, then return it
    unchanged. The global ``_STATE_SOURCE`` is written only when the freshly built
    state is swapped in (under ``_BUILD_LOCK``), so a concurrent reader never sees
    the new provenance attached to the old data during a slow rebuild."""
    _build_ctx.source = source
    return df, events


def _to_naive_utc(t):
    """Timestamps (Series or scalar) -> timezone-naive UTC.

    Naive input is taken to be UTC already (GOES/VIIRS times are UTC);
    timezone-aware input is converted to UTC, then the zone is dropped, so
    naive and aware snapshots compare on the same clock.
    """
    if isinstance(t, pd.Series):
        return pd.to_datetime(t, utc=True).dt.tz_convert(None)
    ts = pd.Timestamp(t)
    return ts.tz_convert("UTC").tz_localize(None) if ts.tzinfo is not None else ts


def _data_age_hours() -> float | None:
    """Hours between now (UTC) and the newest detection in the current state.
    None when there is no state or no valid timestamp (freshness unknown)."""
    if _STATE is None:
        return None
    try:
        newest = _to_naive_utc(_STATE[0]["t"].max())
        if pd.isna(newest):
            return None
        now = pd.Timestamp.now(tz="UTC").tz_localize(None)
        return float((now - newest) / pd.Timedelta(hours=1))
    except Exception:  # noqa: BLE001 - never let a label crash a response
        return None


def _state_mode() -> str:
    """Honest feed label: 'sample' for the committed demo, else 'live' or 'stale'
    judged by how old the newest detection is (not a hardcoded string).
    'unknown' when the age cannot be computed: never claim 'live' without proof."""
    if _STATE_SOURCE == "frozen":
        return "sample"
    age = _data_age_hours()
    if age is None:
        return "unknown"
    return "stale" if age > STALE_HOURS else "live"


def get_state() -> tuple[pd.DataFrame, list[dict]]:
    global _STATE, _STATE_SOURCE
    if _STATE is None:
        with _BUILD_LOCK:
            if _STATE is None:
                new = _build_state()
                _STATE_SOURCE = getattr(_build_ctx, "source", None)  # swap together
                _STATE = new
    return _STATE


def refresh_state() -> None:
    """Rebuild the snapshot (cheap when the dataset fingerprint is unchanged) and
    swap it in. Built outside the lock so reads are never blocked. A refresh that
    can only fall back to the committed demo (e.g. a transient snapshot-fetch
    failure) must NOT clobber a good live feed: for a fire product, stale-but-real
    beats silently swapping in months-old demo data."""
    global _STATE, _STATE_SOURCE, _REFRESH_COUNT, _LAST_REFRESH
    new = _build_state()                          # slow: build outside the lock
    new_source = getattr(_build_ctx, "source", None)
    with _BUILD_LOCK:                             # swap state + source atomically
        prev_state, prev_source = _STATE, _STATE_SOURCE
        if (prev_state is not None and prev_source in ("snapshot", "cache", "raw")
                and new_source == "frozen"):
            print("[vhagar-api] refresh could only reach the demo bundle; "
                  "keeping last-good live state", file=sys.stderr)
            return                                # keep last-good live state + source
        _STATE = new
        _STATE_SOURCE = new_source
        _REFRESH_COUNT += 1
        _LAST_REFRESH = time.time()


def _refresh_loop(interval_s: float) -> None:
    while True:
        time.sleep(interval_s)
        try:
            refresh_state()
        except Exception as exc:  # keep the server up even if a refresh fails
            print(f"[vhagar-api] refresh failed: {exc}", file=sys.stderr)


# --------------------------------------------------------------------------- API
from fastapi import Body, FastAPI, Query, Response  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402

# ---------------------------------------------------------- Public showcase mode
# VHAGAR_PUBLIC=1 turns this service into the public showcase hosted for
# lillieearthintelligence.com (vhagar.lillieearthintelligence.com). It is OFF by
# default, so Render and local runs are unchanged. In public mode:
#   * diagnostic, interactive-docs and non-wildfire demo routes return 404;
#   * portfolio uploads are capped (VHAGAR_PUBLIC_MAX_PORTFOLIO, default 500),
#     so an anonymous visitor cannot load a shared server;
#   * the console opens on the US South and shows only observed products
#     (experimental and research tiers stay in the internal console).
_PUBLIC_BLOCKED_PREFIXES = ("/api/debug", "/api/parcel", "/parcel", "/docs", "/redoc",
                            "/openapi.json")


def _public() -> bool:
    return os.environ.get("VHAGAR_PUBLIC", "").strip().lower() in ("1", "true", "yes")


def _portfolio_cap() -> int:
    if not _public():
        return 20000
    try:
        return max(1, int(os.environ.get("VHAGAR_PUBLIC_MAX_PORTFOLIO", "500")))
    except ValueError:
        return 500


app = FastAPI(title="VHAGAR fire API", version="0.1",
              description="Real GOES FDC detections and clustered fire events.",
              docs_url=None if _public() else "/docs",
              redoc_url=None if _public() else "/redoc",
              openapi_url=None if _public() else "/openapi.json")


@app.middleware("http")
async def _public_guard(request, call_next):
    """In public mode, hide routes that are not part of the wildfire showcase."""
    if _public() and request.url.path.startswith(_PUBLIC_BLOCKED_PREFIXES):
        return JSONResponse({"status": "not_found"}, status_code=404)
    return await call_next(request)


@app.exception_handler(FileNotFoundError)
def _missing_state_handler(request, exc: FileNotFoundError):
    """No snapshot available yet (cold start, or the state file is missing): return
    503 with the same no-data JSON shape as /api/health, rather than a bare 500, so
    /api/detections, /api/events, /api/candidates, and /api/export/* degrade
    gracefully instead of crashing."""
    return JSONResponse({"status": "no_data", "detail": str(exc)}, status_code=503)


@app.on_event("startup")
def _start_refresher() -> None:
    """When VHAGAR_REFRESH_SEC>0 (live mode), rebuild the snapshot on that cadence
    so newly ingested granules appear without a restart. Off by default so the
    static demo does not re-cluster pointlessly."""
    # Warm the snapshot at boot so the first request after a (free-tier) cold
    # start does not race the snapshot download; the client would otherwise time
    # out and fall back to the bundled sample.
    def _warm() -> None:
        try:
            get_state()
        except Exception as exc:  # noqa: BLE001 - keep the server up
            print(f"[vhagar-api] warm failed: {exc}", file=sys.stderr)
    threading.Thread(target=_warm, daemon=True).start()

    sec = float(os.environ.get("VHAGAR_REFRESH_SEC", "0") or 0)
    if sec > 0:
        threading.Thread(target=_refresh_loop, args=(sec,), daemon=True).start()
        print(f"[vhagar-api] live: background refresh every {sec:.0f}s", file=sys.stderr)


@app.get("/api/debug/weather")
def debug_weather():
    """Ground-truth probe: hit Open-Meteo once from the server and report the raw
    outcome, so a live weather failure is diagnosable without server logs."""
    import urllib.parse
    import urllib.request

    from vhagar.weather.open_meteo import _CURRENT_VARS, OPEN_METEO_URL
    enabled = bool(os.environ.get("VHAGAR_WEATHER"))
    q = urllib.parse.urlencode({"latitude": "34.05", "longitude": "-118.24",
                                "current": _CURRENT_VARS, "wind_speed_unit": "ms",
                                "timezone": "UTC"})
    url = f"{OPEN_METEO_URL}?{q}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "vhagar-fire/0.1"})
        with urllib.request.urlopen(req, timeout=10) as r:  # noqa: S310
            body = r.read(300).decode("utf-8", "replace")
        return {"weather_enabled": enabled, "ok": True, "status": r.status,
                "body_head": body}
    except Exception as exc:  # noqa: BLE001
        return {"weather_enabled": enabled, "ok": False,
                "error": f"{type(exc).__name__}: {exc}", "url": url}


@app.get("/api/health")
def health():
    try:
        df, ev = get_state()
        age = _data_age_hours()
        return {"status": "ok", "detections": int(len(df)), "events": len(ev),
                "window": [str(df["t"].min()), str(df["t"].max())],
                "regions": list(REGIONS),
                "mode": _state_mode(), "source": _STATE_SOURCE,
                "data_age_hours": None if age is None else round(age, 2),
                "refreshes": _REFRESH_COUNT,
                "last_refresh": _LAST_REFRESH}
    except FileNotFoundError as e:
        return JSONResponse({"status": "no_data", "detail": str(e)}, status_code=503)


@app.get("/api/detections")
def detections(region: str = Query("california"), days: int = Query(3, ge=1, le=14)):
    df, _ = get_state()
    bbox = REGIONS.get(region, REGIONS["california"])["bbox"]
    w, s, e, n = bbox
    cut = _window(df, days)
    m = ((df["t"] >= cut) & (df["lon"] >= w) & (df["lon"] <= e)
         & (df["lat"] >= s) & (df["lat"] <= n))
    sub = df.loc[m]
    if len(sub) > MAX_POINTS:
        sub = sub.assign(_f=sub["frp_mw"].fillna(0.0)).sort_values("_f", ascending=False).head(MAX_POINTS)
    feats = []
    for r in sub.itertuples():
        feats.append({"type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(float(r.lon), 4), round(float(r.lat), 4)]},
            "properties": {
                "frp_mw": None if pd.isna(r.frp_mw) else round(float(r.frp_mw), 1),
                "brightness_k": None if pd.isna(r.temp_k) else round(float(r.temp_k), 1),
                "confidence": _conf_pct(r.confidence),
                "sensor": r.sensor, "acq_datetime": r.t.isoformat(),
                "view_zenith_deg": None if pd.isna(r.view_zenith_deg) else round(float(r.view_zenith_deg), 1),
                "is_false_alarm": False}})
    return JSONResponse({"type": "FeatureCollection", "features": feats,
        "metadata": {"mode": _state_mode(), "schema": "fdc", "region": region,
                     "source": "GOES-18/19 ABI FDC (VHAGAR)", "count": len(feats)}})


def _enrich_weather(feats):
    """Attach current wind/RH/temp + an operational spread-risk score/class to
    each event, when VHAGAR_WEATHER is set. Weather is CURRENT conditions at the
    location (coincident with a live NRT feed; present-day for archived data).
    Degrades gracefully and returns a status string for the response metadata so
    a failure is visible rather than silently blank."""
    if not feats:
        return "no-events"
    if not os.environ.get("VHAGAR_WEATHER"):
        return "off"
    try:
        from vhagar.features.spread_risk import risk_class, spread_risk_score
        from vhagar.weather import fetch_weather
        pts = [(f["properties"]["centroid_lat"], f["properties"]["centroid_lon"]) for f in feats]
        wx = fetch_weather(pts)
        got = 0
        for f, w in zip(feats, wx, strict=False):
            if not w:
                continue
            got += 1
            p = f["properties"]
            p.update({k: w.get(k) for k in
                      ("temp_c", "rh_pct", "wind_speed_ms", "wind_dir_deg", "wind_gust_ms")})
            score = spread_risk_score(w.get("temp_c"), w.get("rh_pct"), w.get("wind_speed_ms"))
            p["risk_score"] = score
            p["risk_class"] = risk_class(score)
        return f"current:{got}/{len(feats)}" if got else "unavailable"
    except Exception as exc:            # noqa: BLE001
        return f"error:{type(exc).__name__}"


def _events_fc(region: str, days: int) -> dict:
    df, evs = get_state()
    bbox = REGIONS.get(region, REGIONS["california"])["bbox"]
    cut = _window(df, days)
    feats = []
    for r in evs:
        if not _in_bbox(r["centroid_lon"], r["centroid_lat"], bbox):
            continue
        if r["_t1"] < cut:
            continue
        p = {k: r[k] for k in ("event_id", "label", "centroid_lat", "centroid_lon",
             "n_detections", "total_frp_mw", "max_frp_mw", "mean_frp_mw",
             "perimeter_km", "footprint_ha", "first_seen", "last_seen", "sensors")}
        p["area_ha"] = r["footprint_ha"]          # console reads area_ha; labelled "footprint"
        # Weather baked into the snapshot at build time (see serve/build_snapshot),
        # if present; otherwise absent and optionally filled live below.
        for wk in ("temp_c", "rh_pct", "wind_speed_ms", "wind_dir_deg",
                   "wind_gust_ms", "risk_score"):
            if r.get(wk) is not None:
                p[wk] = r[wk]
        p["risk_class"] = r.get("risk_class") or "Unknown"
        p["perimeter_method"] = "detection convex hull"
        # The event is SELECTED by the window (last_seen >= window_start), but its
        # counts, FRP and footprint cover the whole event from first_seen to
        # last_seen, which can start before the window. Say so explicitly.
        p["stats_scope"] = "event_lifetime"
        p["starts_before_window"] = bool(r["_t0"] < cut)
        feats.append({"type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": r["geometry"]},
            "properties": p})
    feats.sort(key=lambda f: (f["properties"]["max_frp_mw"] or 0), reverse=True)
    baked = sum(1 for f in feats if f["properties"].get("wind_speed_ms") is not None)
    # Serve baked weather when the snapshot already carries it; only fetch live
    # (self-hosted path) when it does not, since a shared cloud IP gets rate-limited.
    wx_status = f"baked:{baked}/{len(feats)}" if baked else _enrich_weather(feats)
    # Per-sensor detection counts inside this region + window, so multi-sensor
    # coverage is visible (which sensors actually contribute here, not just which
    # cluster into events).
    w, s, e, n = bbox
    win = df[df["t"] >= cut]
    inr = win[(win["lon"] >= w) & (win["lon"] <= e) & (win["lat"] >= s) & (win["lat"] <= n)]
    sensor_counts = {str(k): int(v) for k, v in inr["sensor"].value_counts().items()} \
        if "sensor" in inr else {}
    sensor_totals = {str(k): int(v) for k, v in win["sensor"].value_counts().items()} \
        if "sensor" in win else {}
    return {"type": "FeatureCollection", "features": feats,
            "metadata": {"mode": _state_mode(), "schema": "fdc", "region": region,
                         "source": "GOES-18/19 ABI FDC (VHAGAR)", "event_count": len(feats),
                         "window_start_utc": cut.isoformat(), "window_end_utc": df["t"].max().isoformat(),
                         "event_selection": "last_seen within window",
                         "event_stats_scope": "event_lifetime (first_seen to last_seen); "
                                              "detection_count and sensor_detections are window-only",
                         "detection_count": int((df["t"] >= cut).sum()),
                         "sensor_detections": sensor_counts,   # this region + window
                         "sensor_totals": sensor_totals,       # whole snapshot, this window
                         "weather": wx_status}}


@app.get("/api/events")
def events(region: str = Query("california"), days: int = Query(3, ge=1, le=14)):
    return JSONResponse(_events_fc(region, days))


@app.post("/api/intersect")
def intersect(payload: dict = Body(...)):
    """Wildfire Event Evidence Pack: intersect a customer portfolio against the live
    events. Body: {"portfolio": [{"id","lat","lon"}, ...], "region", "days", "buffer_m"}.
    Returns affected and clear locations with provenance, confidence, and a disclosure
    that a footprint is a detection hull, not an agency perimeter."""
    from vhagar.intersect import intersect_portfolio
    portfolio = payload.get("portfolio") or []
    if not isinstance(portfolio, list) or not portfolio:
        return JSONResponse({"status": "bad_request",
                             "detail": "portfolio must be a non-empty list of {lat, lon}"},
                            status_code=400)
    if len(portfolio) > _portfolio_cap():
        return JSONResponse({"status": "too_large",
                             "detail": f"portfolio capped at {_portfolio_cap()} locations"},
                            status_code=413)
    region = payload.get("region", "california")
    days = int(payload.get("days", 3))
    buffer_m = float(payload.get("buffer_m", 1000.0))
    fc = _events_fc(region, days)
    res = intersect_portfolio(portfolio, fc, buffer_m=buffer_m)
    meta = fc.get("metadata", {})
    res["metadata"] = {"region": region, "days": days, "mode": meta.get("mode"),
                       "event_count": meta.get("event_count"),
                       "window_end_utc": meta.get("window_end_utc")}
    return JSONResponse(res)


def _attach_severity_live(res: dict) -> int:
    """Post-fire damage screen for the live Evidence Pack, active only when a
    burn-severity product is configured via VHAGAR_SEVERITY_TIF (VHAGAR's own T2 RBR
    raster with VHAGAR_SEVERITY_SCHEME=rbr, or an MTBS reference). Env-gated and
    exception-safe so it never breaks the live service; returns the count screened."""
    tif = os.environ.get("VHAGAR_SEVERITY_TIF")
    if not tif or not Path(tif).exists():
        return 0
    try:
        import datetime as _dt  # noqa: F401

        import numpy as _np
        import rasterio
        from pyproj import Transformer
        from rasterio.windows import from_bounds

        from vhagar.eval.damage_screen import (
            SEVERITY_CLASS_NAMES,
            rbr_to_class_index,
            severity_to_class_index,
        )
        aff = res.get("affected", [])
        if not aff:
            return 0
        scheme = os.environ.get("VHAGAR_SEVERITY_SCHEME", "rbr")
        lon = _np.array([r["lon"] for r in aff], float)
        lat = _np.array([r["lat"] for r in aff], float)
        ds = rasterio.open(tif)
        xs, ys = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True).transform(lon, lat)
        pad = 5 * max(abs(ds.transform.a), abs(ds.transform.e))
        win = from_bounds(min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad,
                          ds.transform).round_offsets().round_lengths()
        arr = ds.read(1, window=win)
        inv = ~ds.window_transform(win)
        cols, rows = inv * (_np.asarray(xs), _np.asarray(ys))
        rows = _np.clip(_np.round(rows).astype(int), 0, arr.shape[0] - 1)
        cols = _np.clip(_np.round(cols).astype(int), 0, arr.shape[1] - 1)
        sev = arr[rows, cols]
        idx = rbr_to_class_index(sev) if scheme == "rbr" else severity_to_class_index(sev.astype(int))
        for r, sv, ix in zip(aff, sev, idx, strict=False):
            r["burn_severity"] = round(float(sv), 1)
            r["damage_class"] = SEVERITY_CLASS_NAMES[int(ix)]
        res["damage_source"] = os.environ.get(
            "VHAGAR_SEVERITY_SOURCE", "VHAGAR T2 RBR" if scheme == "rbr" else Path(tif).name)
        return len(aff)
    except Exception:                       # noqa: BLE001 (never break the live service)
        return 0


@app.post("/api/evidence_pack")
def evidence_pack(payload: dict = Body(...)):
    """Full customer Evidence Pack: intersect a portfolio against the live feed, add a
    post-fire damage screen when one is configured, render the dated HTML report, and
    return {result, html, damage_available}. Body: {portfolio, region, days, buffer_m,
    name}. Portfolio entries are {id, lat, lon} points or {id, footprint} polygons."""
    import datetime as _dt

    from vhagar.intersect import intersect_portfolio
    from vhagar.report import render_evidence_pack
    portfolio = payload.get("portfolio") or []
    if not isinstance(portfolio, list) or not portfolio:
        return JSONResponse({"status": "bad_request",
                             "detail": "portfolio must be a non-empty list of locations"},
                            status_code=400)
    if len(portfolio) > _portfolio_cap():
        return JSONResponse({"status": "too_large",
                             "detail": f"portfolio capped at {_portfolio_cap()} locations"},
                            status_code=413)
    region = payload.get("region", "california")
    days = int(payload.get("days", 3))
    buffer_m = float(payload.get("buffer_m", 1000.0))
    name = payload.get("name")
    fc = _events_fc(region, days)
    res = intersect_portfolio(portfolio, fc, buffer_m=buffer_m)
    meta = fc.get("metadata", {})
    res["metadata"] = {"region": region, "days": days, "mode": meta.get("mode"),
                       "event_count": meta.get("event_count"),
                       "window_end_utc": meta.get("window_end_utc")}
    dmg = _attach_severity_live(res)
    gen = _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
    html = render_evidence_pack(res, fc, portfolio_name=name, generated=gen)
    return JSONResponse({"result": res, "html": html, "damage_available": bool(dmg)})


_GOES_SENSORS = ("GOES-18", "GOES-19")
_CAND_CELL = 0.05          # ~5.5 km grid: corroboration search radius + dedupe
_CAND_MAX = 1500


@app.get("/api/candidates")
def candidates(region: str = Query("california"), days: int = Query(1, ge=1, le=7)):
    """Fast early-warning layer: single-sensor GOES fire pixels that are NOT yet
    corroborated by a polar sensor (VIIRS/MODIS) and NOT inside a confirmed event.

    These surface a fire the moment GOES sees it, ahead of the corroboration gate,
    at the cost of more false alarms, so every point is flagged status=unconfirmed.
    Deduped onto a ~5.5 km grid, keeping the strongest FRP per cell."""
    df, evs = get_state()
    bbox = REGIONS.get(region, REGIONS["california"])["bbox"]
    w, s, e, n = bbox
    if df is None or len(df) == 0 or "sensor" not in df:
        return JSONResponse({"type": "FeatureCollection", "features": [],
            "metadata": {"mode": _state_mode(), "region": region, "count": 0}})
    cut = _window(df, days)
    win = df.loc[(df["t"] >= cut) & (df["lon"] >= w) & (df["lon"] <= e)
                 & (df["lat"] >= s) & (df["lat"] <= n)]
    goes = win[win["sensor"].isin(_GOES_SENSORS)]
    polar = win[win["sensor"].astype(str).str.contains("VIIRS|MODIS", na=False, regex=True)]
    pcells = set(zip((polar["lon"] / _CAND_CELL).round().astype(int),
                     (polar["lat"] / _CAND_CELL).round().astype(int), strict=False)) if len(polar) else set()
    ev_boxes = []
    for r in evs:
        if not _in_bbox(r["centroid_lon"], r["centroid_lat"], bbox):
            continue
        if r.get("_t1") is not None and r["_t1"] < cut:
            continue                                   # event not active in the query window
        # Suppression radius is the event's radius, not half its perimeter: for a
        # roughly circular hull, radius = perimeter / (2*pi). Using perimeter / 2
        # over-suppressed by ~pi (~3x) around large events. Convert km to degrees.
        perim_km = float(r.get("perimeter_km") or 12.0)
        rad = max(0.06, perim_km / 6.283185307179586 / 111.0 + 0.02)
        ev_boxes.append((r["centroid_lon"], r["centroid_lat"], rad))
    best: dict = {}
    for r in goes.itertuples():
        ci = (int(round(r.lon / _CAND_CELL)), int(round(r.lat / _CAND_CELL)))
        if any((ci[0] + dx, ci[1] + dy) in pcells for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
            continue                                   # corroborated by a polar sensor nearby
        if any(abs(r.lon - elon) <= rad and abs(r.lat - elat) <= rad
               for (elon, elat, rad) in ev_boxes):
            continue                                   # already inside a confirmed event
        frp = 0.0 if pd.isna(r.frp_mw) else float(r.frp_mw)
        cur = best.get(ci)
        if cur is None or frp > cur["_f"]:
            best[ci] = {"lon": round(float(r.lon), 4), "lat": round(float(r.lat), 4),
                        "frp_mw": None if pd.isna(r.frp_mw) else round(frp, 1),
                        "brightness_k": None if pd.isna(r.temp_k) else round(float(r.temp_k), 1),
                        "sensor": r.sensor, "acq_datetime": r.t.isoformat(), "_f": frp}
    cands = sorted(best.values(), key=lambda d: d["_f"], reverse=True)[:_CAND_MAX]
    feats = [{"type": "Feature",
              "geometry": {"type": "Point", "coordinates": [c["lon"], c["lat"]]},
              "properties": {"frp_mw": c["frp_mw"], "brightness_k": c["brightness_k"],
                             "sensor": c["sensor"], "acq_datetime": c["acq_datetime"],
                             "status": "unconfirmed"}} for c in cands]
    return JSONResponse({"type": "FeatureCollection", "features": feats,
        "metadata": {"mode": _state_mode(), "region": region, "count": len(feats),
                     "note": "single-sensor GOES fire pixels not yet corroborated by a "
                             "polar sensor or clustered into an event (unconfirmed)"}})


@app.get("/api/export/geojson")
def export_geojson(region: str = Query("california"), days: int = Query(3, ge=1, le=14)):
    return Response(content=json.dumps(_events_fc(region, days)),
        media_type="application/geo+json",
        headers={"Content-Disposition": f"attachment; filename=vhagar_events_{region}.geojson"})


@app.get("/api/export/kmz")
def export_kmz(region: str = Query("california"), days: int = Query(3, ge=1, le=14)):
    """Agency-ready KMZ (Google Earth / GIS): risk-styled event perimeters."""
    from vhagar.export import events_to_kmz
    kmz = events_to_kmz(_events_fc(region, days))
    return Response(content=kmz, media_type="application/vnd.google-earth.kmz",
        headers={"Content-Disposition": f"attachment; filename=vhagar_events_{region}.kmz"})


@app.get("/api/forecast")
def forecast(lat: float, lon: float, wind_ms: float = 4.0, wind_deg: float = 0.0,
             hours: str = "6,12,24"):
    """EXPERIMENTAL directional spread forecast for one fire: arrival-time isochrones.

    Seeds the T4 anisotropic arrival-time front at (lat, lon), runs it under a nominal
    uniform rate-of-spread prior and the supplied wind, and returns the +6/+12/+24 h
    isochrones as convex-hull polygons (GeoJSON). This is a DIRECTIONAL PROJECTION, not
    a validated perimeter: on real VIIRS validation the front over-predicts extent
    (mean held-out Sorensen ~0.30, high false-alarm ratio). Fuels are nominal here
    (no server-side LANDFIRE), so only wind shapes the ellipse. Labelled accordingly."""
    from vhagar.eval.wui_calibrate import wind_from_deg_to_grid
    from vhagar.models.spread import anisotropic_arrival

    hrs = sorted({float(h) for h in hours.split(",") if h.strip()}, reverse=True) or [24.0]
    cell, half = 300.0, 18000.0
    mx = math.cos(math.radians(lat)) * 111_320.0
    my = 110_540.0
    xs = np.arange(-half, half, cell)
    ys = np.arange(-half, half, cell)
    n = len(xs)
    ros = np.full((n, n), 6.0)                       # nominal head ROS (m/min); wind shapes it
    seed = np.zeros((n, n), dtype=bool)
    seed[n // 2, n // 2] = True
    tfield = anisotropic_arrival(ros, wind_ms, wind_from_deg_to_grid(wind_deg),
                                 seed, dx=cell, lb_max=2.5) / 60.0
    feats = []
    for h in hrs:
        ii, jj = np.where(tfield <= h)
        if ii.size < 3:
            continue
        plon = lon + xs[jj] / mx
        plat = lat + ys[ii] / my
        ring = _convex_hull(np.column_stack([plon, plat]))
        if len(ring) < 4:
            continue
        feats.append({"type": "Feature", "properties": {"hour": int(h), "label": f"forecast +{int(h)} h"},
                      "geometry": {"type": "Polygon",
                                   "coordinates": [[[round(float(x), 4), round(float(y), 4)] for x, y in ring]]}})
    return {"type": "FeatureCollection", "features": feats,
            "properties": {"kind": "experimental_forecast",
                           "disclaimer": ("Experimental directional spread forecast: nominal fuels, current "
                                          "wind, convex-hull isochrones. It over-predicts extent and is NOT a "
                                          "validated perimeter (real held-out Sorensen ~0.30).")}}


@app.get("/console")
def console():
    """Serve the console, injecting the Mapbox token from VHAGAR_MAPBOX_TOKEN."""
    from fastapi.responses import HTMLResponse
    html = CONSOLE.read_text(encoding="utf-8")
    html = html.replace("__MAPBOX_TOKEN__", os.environ.get("VHAGAR_MAPBOX_TOKEN", ""))
    if _public():
        flag = '<script>window.VHAGAR_PUBLIC=true;window.VHAGAR_DEFAULT_REGION="us_south";</script>'
        html = html.replace("</head>", flag + "</head>", 1)
    return HTMLResponse(html)


@app.get("/evidence")
def evidence_page():
    """Serve the customer-facing Evidence Pack page."""
    from fastapi.responses import HTMLResponse
    if not EVIDENCE.exists():
        return JSONResponse({"status": "not_found", "detail": "evidence page not deployed"}, status_code=404)
    return HTMLResponse(EVIDENCE.read_text(encoding="utf-8"))


# ---------------------------------------------------------- Parcel suitability (demo slice)
# A separate, explicitly-demo vertical that scores a parcel for a proposed use with fully
# transparent component scores, per-input provenance, and a completeness statement. It is
# kept apart from the live wildfire console on purpose and runs on SYNTHETIC fixtures; it is
# not a land valuation (AVM), a bankable number, or a measured community-sentiment product.
_PARCEL_SVC = None
_PARCEL_LOCK = threading.Lock()


def _parcel_service():
    """Lazily build the in-memory parcel service over the synthetic demo parcels."""
    global _PARCEL_SVC
    if _PARCEL_SVC is None:
        with _PARCEL_LOCK:
            if _PARCEL_SVC is None:
                from vhagar.parcel.fixtures import demo_parcels
                from vhagar.parcel.service import ParcelSuitabilityService
                from vhagar.parcel.store import InMemoryParcelStore
                _PARCEL_SVC = ParcelSuitabilityService(InMemoryParcelStore(demo_parcels()))
    return _PARCEL_SVC


@app.get("/api/parcel/demo")
def parcel_demo():
    """List the synthetic demo parcels and the proposed use + feature set bundled for each,
    so the console can offer a one-click demo without the caller supplying geometry."""
    from vhagar.parcel.fixtures import demo_feature_sets, demo_parcels
    parcels = demo_parcels()
    sets = demo_feature_sets()
    out = []
    for pid, parcel in parcels.items():
        use, _feats = sets[pid]
        out.append({"parcel_id": pid, "name": parcel.name, "use": use.value,
                    "area_ha": parcel.area_ha, "centroid": parcel.centroid})
    return JSONResponse({"parcels": out, "disclaimer": _PARCEL_DISCLAIMER})


_PARCEL_DISCLAIMER = (
    "Demo slice on synthetic fixtures. Transparent suitability screening, not a validated "
    "land valuation (AVM), a bankable number, or a measured community-sentiment product.")


@app.post("/api/parcel/suitability")
def parcel_suitability(payload: dict = Body(...)):
    """Score a parcel for a proposed use. Two modes:

    * demo: ``{parcel_id[, use]}`` scores a bundled synthetic demo parcel with its bundled
      synthetic feature set (optionally against a different use);
    * caller polygon: ``{geometry, use, features?, parcel_id?}`` where ``geometry`` is a
      GeoJSON Polygon or a ``[[lon, lat], ...]`` ring and ``features`` maps feature names to
      ``{value, status, source?, vintage?}``. No feature pipeline is connected, so nothing is
      looked up or filled: without supplied features the result is insufficient_evidence.

    Returns the full auditable result: separate component scores, evidence grade,
    exclusions, provenance, completeness, reason codes, and a plain-language explanation.
    """
    from vhagar.parcel.fixtures import demo_feature_sets
    if "geometry" in payload:
        use = payload.get("use")
        if not use:
            return JSONResponse({"status": "bad_request",
                                 "detail": "use is required with a geometry"}, status_code=400)
        try:
            result = _parcel_service().score_geometry(
                payload["geometry"], use, payload.get("features"),
                parcel_id=str(payload.get("parcel_id") or "custom"))
        except ValueError as exc:
            return JSONResponse({"status": "bad_request", "detail": str(exc)}, status_code=400)
        return JSONResponse(result)
    parcel_id = payload.get("parcel_id")
    if not parcel_id:
        return JSONResponse({"status": "bad_request",
                             "detail": "parcel_id or geometry is required"}, status_code=400)
    sets = demo_feature_sets()
    if parcel_id not in sets:
        return JSONResponse({"status": "not_found",
                             "detail": f"unknown demo parcel_id: {parcel_id}"}, status_code=404)
    default_use, features = sets[parcel_id]
    use = payload.get("use") or default_use.value
    try:
        result = _parcel_service().score(parcel_id, use, features)
    except KeyError:
        return JSONResponse({"status": "not_found",
                             "detail": f"unknown parcel_id: {parcel_id}"}, status_code=404)
    except ValueError as exc:
        return JSONResponse({"status": "bad_request", "detail": str(exc)}, status_code=400)
    result["input_mode"] = "demo_fixture"
    return JSONResponse(result)


@app.get("/parcel")
def parcel_page():
    """Serve the standalone parcel-suitability demo panel (kept separate from the console)."""
    from fastapi.responses import HTMLResponse
    if not PARCEL.exists():
        return JSONResponse({"status": "not_found", "detail": "parcel page not deployed"},
                            status_code=404)
    return HTMLResponse(PARCEL.read_text(encoding="utf-8"))


@app.get("/favicon.ico")
def favicon():
    ico = _ROOT / "brand" / "favicon.png"
    if ico.exists():
        return FileResponse(ico, media_type="image/png")
    return Response(status_code=204)


# ---------------------------------------------------------- T3 danger (/v1)
# The three fire-danger quantities the architecture refuses to collapse into one
# number: FWI (conditional danger), P(ignition), and E[BA]. Models are trained
# lazily on VHAGAR's synthetic danger scenarios and cached; wire real fuels /
# weather / occurrence for operational values. This is a demo of the contract,
# labelled as such, never a claim of calibrated real danger.
_DANGER = None
_DANGER_LOCK = threading.Lock()

# Real T3 artifacts (produced by scripts/t3_train_real.py from FPA-FOD). When
# present these replace the synthetic ignition/E[BA] numbers with values learned
# from real fire records; FWI stays live-weather either way. Sentinel False means
# "looked, not found" so we do not re-stat the disk on every request.
_T3_REAL = None


def _t3_real_state():
    global _T3_REAL
    if _T3_REAL is None:
        import json as _json

        base = Path(__file__).resolve().parents[1] / "data" / "t3_real"
        sj, mj = base / "t3_real_serving.json", base / "ba_model.joblib"
        if sj.exists() and mj.exists():
            try:
                _T3_REAL = _json.loads(sj.read_text(encoding="utf-8"))
            except Exception:
                _T3_REAL = False
        else:
            _T3_REAL = False
    return _T3_REAL


def _danger_state():
    global _DANGER
    if _DANGER is None:
        with _DANGER_LOCK:
            if _DANGER is None:
                import numpy as _np
                from sklearn.ensemble import HistGradientBoostingClassifier

                from vhagar.datasets.danger import (
                    assemble_ignition_samples,
                    rare_event_correction,
                    synthetic_reporting_scenario,
                )
                from vhagar.eval.burned_area import (
                    BurnedAreaModel,
                    synthetic_burned_area_scenario,
                )
                rng = _np.random.default_rng(0)
                pres, cand, ign_fn, tau = synthetic_reporting_scenario(rng, n_cells=2500)
                s = assemble_ignition_samples(pres, cand, ign_fn, rng, tau=tau,
                                              use_target_group=True, stratify=False)
                ign = HistGradientBoostingClassifier(max_depth=4, max_iter=200,
                                                     random_state=0).fit(s.X, s.y)
                Xb, area, *_ = synthetic_burned_area_scenario(_np.random.default_rng(1), n=3000)
                eba = BurnedAreaModel(seed=0).fit(Xb, area)
                _DANGER = {"ign": ign, "ign_fn": ign_fn, "tau": s.tau, "ybar": s.ybar,
                           "eba": eba, "rec": rare_event_correction}
    return _DANGER


def _fwi_point(temp, rh, wind, rain, month):
    from vhagar.features import fwi as F
    ff = float(F.ffmc(temp, rh, wind, rain, 85.0))
    dm = float(F.dmc(temp, rh, rain, 6.0, month))
    dc = float(F.dc(temp, rain, 15.0, month))
    return float(F.fwi(F.isi(ff, wind), F.bui(dm, dc)))


def _fwi_class(v):
    for thr, name in ((38, "Extreme"), (21, "Very high"), (12, "High"), (5, "Moderate")):
        if v >= thr:
            return name
    return "Low"


@app.get("/v1/danger")
def danger(dryness: float = Query(0.6, ge=0, le=1), fuel: float = Query(0.6, ge=0, le=1),
           wind: float = Query(0.5, ge=0, le=1), slope: float = Query(0.3, ge=0, le=1),
           temp: float = Query(28.0), rh: float = Query(25.0), rainfall: float = Query(0.0),
           month: int = Query(8, ge=1, le=12)):
    """The three T3 danger quantities for one cell-day, kept separate."""
    import numpy as _np
    try:
        st = _danger_state()
    except ImportError:
        return JSONResponse({"error": "danger models need scikit-learn"}, status_code=503)
    # ignition features: [dryness, fuel, wind, people, roads]; people/roads neutral
    xig = _np.array([[dryness, fuel, wind, 0.3, 0.3]])
    p_raw = float(st["ign"].predict_proba(xig)[:, 1][0])
    p_ig = float(st["rec"](p_raw, st["tau"], st["ybar"]))
    # E[BA | ignition] from the quantile model, then E[BA]
    q = st["eba"].predict_quantiles(_np.array([[dryness, fuel, wind, slope]]))
    eba_cond = float(_np.mean(q))
    fwi_v = _fwi_point(temp, rh, wind * 40.0, rainfall, month)

    # Real FPA-FOD ignition climatology + conditional burned-area model, when the
    # trained artifacts are committed; otherwise the synthetic-scenario numbers.
    real = _t3_real_state()
    if real:
        mk = str(int(month))
        p_ig = float(real["ignition_prob_by_month"].get(mk, real.get("base_rate", p_ig)))
        eba_cond = float(real["eba_given_ignition_ha_by_month"].get(mk, eba_cond))
        provenance = real.get("provenance", "Ignition and burned area trained on real FPA-FOD.")
        source = real.get("data_source", "real-fpa-fod")
    else:
        provenance = ("Ignition and burned-area models are demo (VHAGAR synthetic scenarios), "
                      "pending real-data artifacts.")
        source = "synthetic-demo"
    note = ("Three separate quantities (never one 'risk' number). FWI is the Canadian Fire "
            "Weather Index from live weather. " + provenance)
    return JSONResponse({
        "schema": "t3-danger",
        "data_source": source,
        "provenance": provenance,
        "validation": (real.get("validation") if real else None),
        "fire_danger": {"fwi": round(fwi_v, 1), "class": _fwi_class(fwi_v)},
        "ignition_probability": round(p_ig, 5),
        "expected_burned_area_ha": round(p_ig * eba_cond, 2),
        "e_ba_given_ignition_ha": round(eba_cond, 1),
        "note": note,
    })


@app.get("/")
def root():
    if _public():
        from fastapi.responses import RedirectResponse
        return RedirectResponse("/console", status_code=302)
    return {"service": "VHAGAR fire API", "console": "/console",
            "health": "/api/health", "danger": "/v1/danger", "docs": "/docs"}
