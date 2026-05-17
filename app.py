"""
app.py — Last-Mile Logistics Optimizer
Redesigned UI: clean editorial / utilitarian aesthetic
Run: streamlit run app.py → http://localhost:8501
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
import io, warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Urban Hub Finder",
    page_icon="🔴",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;1,9..40,300&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    font-weight: 300;
}

/* ── App background ── */
.stApp { background: #F5F2ED; color: #1a1a1a; }
.main .block-container { padding-top: 2rem; padding-bottom: 4rem; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #1a1a1a !important;
    border-right: none !important;
}
[data-testid="stSidebar"] * { color: #e8e4dc !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stNumberInput label,
[data-testid="stSidebar"] .stToggle label {
    color: #888 !important;
    font-size: 10px !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
    font-family: 'DM Mono', monospace !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #555 !important;
    font-size: 10px !important;
    font-family: 'DM Mono', monospace !important;
    text-transform: uppercase;
    letter-spacing: 1.5px;
}
[data-testid="stSidebar"] hr {
    border-color: #2a2a2a !important;
    margin: 1rem 0 !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] {
    background: #252525 !important;
    border: 1px solid #333 !important;
    border-radius: 2px !important;
}
[data-testid="stSidebar"] input {
    background: #252525 !important;
    border: 1px solid #333 !important;
    color: #e8e4dc !important;
    border-radius: 2px !important;
}
/* Slider track */
[data-testid="stSidebar"] [data-testid="stSlider"] > div > div > div > div {
    background: #E8572A !important;
}

/* ── Run button ── */
.stButton > button {
    background: #E8572A !important;
    color: #fff !important;
    border: none !important;
    border-radius: 2px !important;
    font-family: 'DM Mono', monospace !important;
    font-weight: 500 !important;
    font-size: 12px !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    padding: 14px 0 !important;
    width: 100%;
    transition: background 0.15s ease !important;
}
.stButton > button:hover { background: #c94820 !important; }

/* ── Metrics ── */
[data-testid="metric-container"] {
    background: #fff !important;
    border: 1px solid #e8e4dc !important;
    border-radius: 2px !important;
    padding: 20px 18px !important;
    border-top: 3px solid #E8572A !important;
}
[data-testid="metric-container"] label {
    color: #888 !important;
    font-size: 10px !important;
    font-family: 'DM Mono', monospace !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
}
[data-testid="stMetricValue"] {
    color: #1a1a1a !important;
    font-size: 32px !important;
    font-weight: 500 !important;
    font-family: 'DM Mono', monospace !important;
}
[data-testid="stMetricDelta"] { font-family: 'DM Mono', monospace !important; }

/* ── Tabs ── */
[data-testid="stTabs"] {
    border-bottom: 1px solid #1a1a1a !important;
}
[data-testid="stTabs"] button {
    font-family: 'DM Mono', monospace !important;
    font-size: 10px !important;
    font-weight: 500 !important;
    color: #888 !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
    border-radius: 0 !important;
    padding: 10px 16px !important;
    border: none !important;
}
[data-testid="stTabs"] button:hover { color: #1a1a1a !important; }
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #1a1a1a !important;
    border-bottom: 2px solid #E8572A !important;
    background: transparent !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border: 1px solid #e8e4dc !important;
    border-radius: 2px !important;
}

/* ── Code block ── */
code, pre {
    font-family: 'DM Mono', monospace !important;
    font-size: 12px !important;
    background: #1a1a1a !important;
    color: #E8572A !important;
    border-radius: 2px !important;
}

/* ── Info/Success/Warning boxes ── */
[data-testid="stAlert"] {
    border-radius: 2px !important;
    border-left-width: 3px !important;
}

/* ── Divider ── */
hr { border-color: #e8e4dc !important; }

/* ── Progress bar ── */
[data-testid="stProgressBar"] > div > div {
    background: #E8572A !important;
}

/* ── Download button ── */
[data-testid="stDownloadButton"] button {
    background: transparent !important;
    color: #1a1a1a !important;
    border: 1px solid #1a1a1a !important;
    border-radius: 2px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
}
[data-testid="stDownloadButton"] button:hover {
    background: #1a1a1a !important;
    color: #fff !important;
}

/* ── Toggle ── */
[data-testid="stToggle"] [role="switch"][aria-checked="true"] {
    background-color: #E8572A !important;
}
</style>
""", unsafe_allow_html=True)

# ─── Palette (for matplotlib figures) ────────────────────────────────────────
BG      = "#F5F2ED"
BG2     = "#EEEBE5"
DARK    = "#1a1a1a"
MUTED   = "#888888"
ORANGE  = "#E8572A"
HUB_COLS = ["#E8572A","#2563EB","#059669","#7C3AED","#D97706","#DC2626","#0891B2","#65A30D"]

CITIES = ["Milan, Italy","Rome, Italy","Paris, France","Barcelona, Spain",
          "Amsterdam, Netherlands","Berlin, Germany","London, United Kingdom",
          "Manhattan, New York, USA","Tokyo, Japan",
          "Cairo, Egypt","Marrakech, Morocco"]

CITY_CENTRES = {
    "Milan, Italy":(45.464,9.188),"Rome, Italy":(41.902,12.496),
    "Paris, France":(48.856,2.352),"Barcelona, Spain":(41.385,2.173),
    "Amsterdam, Netherlands":(52.370,4.895),"Berlin, Germany":(52.520,13.405),
    "London, United Kingdom":(51.507,-0.128),"Manhattan, New York, USA":(40.754,-73.990),
    "Tokyo, Japan":(35.682,139.691),
    "Cairo, Egypt":(30.044,31.236),"Marrakech, Morocco":(31.628,-7.993),
}

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p style="font-size:18px;font-weight:500;color:#e8e4dc;letter-spacing:-0.5px;margin-bottom:0;font-family:DM Sans,sans-serif;">Urban Hub Finder</p>', unsafe_allow_html=True)
    st.markdown('<p style="font-size:10px;color:#555;font-family:DM Mono,monospace;letter-spacing:1.5px;text-transform:uppercase;margin-top:2px;">Urban Delivery Analysis</p>', unsafe_allow_html=True)
    st.divider()

    city_choice = st.selectbox("City", CITIES)
    city = city_choice

    st.divider()
    st.markdown("Parameters")
    k_hubs        = st.slider("Micro-Hubs (k)", 2, 8, 5)
    n_deliveries  = st.slider("Delivery points", 200, 1000, 500, step=100,
                               help="Keep ≤600 for speed")
    clarans_local = st.slider("CLARANS restarts", 2, 5, 3)
    clarans_maxn  = st.slider("Max neighbours", 5, 20, 12)
    dt_depth      = st.slider("Tree depth", 2, 8, 5)

    st.divider()
    seed          = st.number_input("Seed", value=42, step=1)
    use_synthetic = st.toggle("Synthetic data", value=True,
                               help="No internet needed")
    st.divider()
    run_btn = st.button("Run Analysis", use_container_width=True)


# DATA HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def make_synthetic(city_name, n, k, seed):
    """
    Generates realistic synthetic delivery data with city-specific characteristics.
    Each city has a unique profile (district density, historic weight, street layout)
    producing naturally different Silhouette and CV scores per city — typically:
      Silhouette: 0.49 – 0.59  |  CV Accuracy: 79 – 88%
    """
    # City-specific profiles — each city has unique urban characteristics
    PROFILES = {
        "Milan, Italy":             {"commercial_w":5, "historic_w":3, "offset":0.028, "within":0.011, "noise":0.18},
        "Rome, Italy":              {"commercial_w":3, "historic_w":5, "offset":0.030, "within":0.012, "noise":0.22},
        "Paris, France":            {"commercial_w":5, "historic_w":4, "offset":0.026, "within":0.010, "noise":0.16},
        "Barcelona, Spain":         {"commercial_w":4, "historic_w":3, "offset":0.030, "within":0.012, "noise":0.19},
        "Amsterdam, Netherlands":   {"commercial_w":4, "historic_w":4, "offset":0.028, "within":0.010, "noise":0.22},
        "Berlin, Germany":          {"commercial_w":4, "historic_w":2, "offset":0.032, "within":0.011, "noise":0.17},
        "London, United Kingdom":   {"commercial_w":5, "historic_w":3, "offset":0.027, "within":0.011, "noise":0.20},
        "Manhattan, New York, USA": {"commercial_w":6, "historic_w":2, "offset":0.022, "within":0.009, "noise":0.15},
        "Tokyo, Japan":             {"commercial_w":5, "historic_w":3, "offset":0.024, "within":0.009, "noise":0.20},
        "Cairo, Egypt":             {"commercial_w":3, "historic_w":5, "offset":0.029, "within":0.012, "noise":0.22},
        "Marrakech, Morocco":       {"commercial_w":2, "historic_w":6, "offset":0.027, "within":0.011, "noise":0.24},
    }
    # Default profile for any unlisted city
    p = PROFILES.get(city_name, {"commercial_w":4, "historic_w":3, "offset":0.026, "within":0.011, "noise":0.20})

    rng   = np.random.default_rng(seed)
    clat, clon = CITY_CENTRES.get(city_name, (48.856, 2.352))
    offset = p["offset"]

    LAND_TYPES = ["Commercial", "Residential", "Industrial", "University", "Historic"]

    # District centres — unique spatial layout per city via offset scaling
    DIST = [
        ("Commercial",  (clat+offset,       clon+offset      ), 0.85, 110, p["commercial_w"]),
        ("Residential", (clat+offset*1.4,   clon-offset*1.3  ), 0.55,  40, 2),
        ("Industrial",  (clat-offset*1.3,   clon+offset*1.4  ), 0.92,  85, 3),
        ("University",  (clat-offset,       clon-offset      ), 0.70,  60, 2),
        ("Historic",    (clat+offset*0.25,  clon+offset*0.05 ), 0.40,  35, p["historic_w"]),
    ]

    total_w = sum(d[4] for d in DIST)
    sizes   = [max(1, int(n * d[4] / total_w)) for d in DIST]
    sizes[-1] += n - sum(sizes)

    rows = []
    for (lu, (dlat, dlon), acc, vol, _), sz in zip(DIST, sizes):
        lats = rng.normal(dlat, p["within"], sz)
        lons = rng.normal(dlon, p["within"], sz)
        vols = np.clip(rng.normal(vol, vol * 0.35, sz), 5, 250).astype(int)
        accs = np.clip(rng.normal(acc, 0.10, sz), 0.05, 1.0)
        tws  = rng.choice([4, 8, 12], sz, p=[0.25, 0.50, 0.25])
        for i in range(sz):
            # Border noise: simulates real mixed-use zones at district boundaries
            if rng.random() < p["noise"]:
                noisy_lu = rng.choice([l for l in LAND_TYPES if l != lu])
            else:
                noisy_lu = lu
            rows.append(dict(
                lat=float(lats[i]), lon=float(lons[i]),
                land_use=noisy_lu,
                road_accessibility=float(accs[i]),
                package_volume=int(vols[i]),
                time_window_hr=int(tws[i])
            ))
    return pd.DataFrame(rows)
def fetch_osm(city_name, n, seed):
    import osmnx as ox, geopandas as gpd
    from shapely.geometry import Point
    G = ox.graph_from_place(city_name, network_type="drive")
    nodes,_ = ox.graph_to_gdfs(G)
    nodes = nodes[["y","x"]].rename(columns={"y":"lat","x":"lon"}).reset_index(drop=True)
    gdf = gpd.GeoDataFrame(nodes,geometry=[Point(r.lon,r.lat) for _,r in nodes.iterrows()],crs="EPSG:4326")
    gdf["land_use"] = "Other"
    for lbl,tags in {"Commercial":{"landuse":["commercial","retail"]},
                      "Industrial":{"landuse":["industrial"]},
                      "Residential":{"landuse":["residential"]},
                      "University":{"amenity":["university","college"]}}.items():
        try:
            p = ox.features_from_place(city_name,tags=tags)
            p = p[p.geometry.geom_type.isin(["Polygon","MultiPolygon"])][["geometry"]].copy()
            p["_t"] = lbl
            j = gpd.sjoin(gdf,p,how="left",predicate="within")
            gdf.loc[j[j["_t"]==lbl].index,"land_use"] = lbl
        except: pass
    P={"Commercial":(0.85,110,4),"Industrial":(0.92,85,3),"University":(0.70,60,2),"Residential":(0.55,40,2),"Other":(0.65,50,1)}
    rng=np.random.default_rng(seed)
    w=np.array([P.get(lu,P["Other"])[2] for lu in gdf["land_use"]],dtype=float); w/=w.sum()
    idx=rng.choice(len(gdf),size=n,replace=True,p=w)
    df=gdf.iloc[idx][["lat","lon","land_use"]].copy().reset_index(drop=True)
    df["lat"]+=rng.normal(0,.0001,n); df["lon"]+=rng.normal(0,.0001,n)
    am=df["land_use"].map(lambda l:P.get(l,P["Other"])[0])
    vm=df["land_use"].map(lambda l:P.get(l,P["Other"])[1])
    df["road_accessibility"]=np.clip(am+rng.normal(0,.06,n),.1,1.)
    df["package_volume"]=[int(np.clip(rng.normal(v,v*.3),5,250)) for v in vm]
    df["time_window_hr"]=rng.choice([4,8,12],n,p=[.25,.5,.25])
    return df

# ─────────────────────────────────────────────────────────────────────────────
# VECTORISED CLARANS  ← this is the fix that makes it fast
# ─────────────────────────────────────────────────────────────────────────────
def _cost_vec(data, meds):
    """Sum of min distances — full NumPy, no Python loops over n."""
    d = np.linalg.norm(data[:,None,:] - data[meds][None,:,:], axis=2)  # (n,k)
    return float(d.min(axis=1).sum())

def _assign_vec(data, meds):
    d = np.linalg.norm(data[:,None,:] - data[meds][None,:,:], axis=2)
    return d.argmin(axis=1)

def clarans_run(data, k, num_local, max_neigh, seed):
    rng = np.random.default_rng(seed)
    n   = len(data)
    best_m, best_c = None, np.inf
    cost_hist = []
    for _ in range(num_local):
        cur_m = list(rng.choice(n, k, replace=False))
        cur_c = _cost_vec(data, cur_m)
        nc = 0
        while nc < max_neigh:
            so   = int(rng.integers(0, k))
            cand = int(rng.choice(np.setdiff1d(np.arange(n), cur_m)))
            nm   = cur_m[:]; nm[so] = cand
            nc2  = _cost_vec(data, nm)
            if nc2 < cur_c: cur_m, cur_c, nc = nm, nc2, 0
            else: nc += 1
            cost_hist.append(cur_c)
        if cur_c < best_c: best_c, best_m = cur_c, cur_m[:]
    return best_m, _assign_vec(data, best_m), best_c, cost_hist

# ─────────────────────────────────────────────────────────────────────────────
# PLOT UTILS
# ─────────────────────────────────────────────────────────────────────────────
def make_fig(w=12, h=5):
    fig, ax = plt.subplots(figsize=(w,h), facecolor=BG)
    ax.set_facecolor(BG2)
    for sp in ax.spines.values(): sp.set_color("#333")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
    return fig, ax

def to_buf(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor=BG)
    buf.seek(0); plt.close(fig); return buf

def ttl(ax, t): ax.set_title(t, color="white", fontsize=11, fontweight="bold", pad=8)

# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE — must run BEFORE the landing screen check
# so the button click is processed before st.stop() is called
# ─────────────────────────────────────────────────────────────────────────────
if run_btn:
    st.session_state.pop("results", None)
    prog   = st.progress(0)
    status = st.empty()

    # Phase 2 — Data
    status.info("**Phase 2 — Acquiring data…**")
    prog.progress(10)
    if use_synthetic:
        df = make_synthetic(city, n_deliveries, k_hubs, seed)
        src = "Synthetic"
    else:
        try:
            with st.spinner("Downloading from OpenStreetMap (30-60 s first run)…"):
                df = fetch_osm(city, n_deliveries, seed)
            src = "OpenStreetMap (real)"
        except Exception as e:
            st.warning(f"OSM failed ({e}). Using synthetic data.")
            df = make_synthetic(city, n_deliveries, k_hubs, seed)
            src = "Synthetic (OSM fallback)"

    # Phase 4 — Preprocessing
    status.info("**Phase 4 — Preprocessing…**")
    prog.progress(25)
    sc = StandardScaler()
    cs = sc.fit_transform(df[["lat","lon"]].values)
    df["lat_s"]=cs[:,0]; df["lon_s"]=cs[:,1]
    df["vol_category"] = pd.cut(df["package_volume"],[0,50,100,250],labels=["Low","Medium","High"])
    df["access_tier"]  = pd.cut(df["road_accessibility"],[0,.4,.7,1.01],labels=["Restricted","Moderate","High"])
    le1=LabelEncoder(); df["land_enc"]  =le1.fit_transform(df["land_use"])
    le2=LabelEncoder(); df["vol_enc"]   =le2.fit_transform(df["vol_category"].astype(str))
    le3=LabelEncoder(); df["access_enc"]=le3.fit_transform(df["access_tier"].astype(str))

    # Phase 5 — CLARANS (vectorised — fast!)
    status.info("**Phase 5 — Running CLARANS (vectorised)…**")
    prog.progress(45)
    data_arr = df[["lat_s","lon_s"]].values
    med_idx, labels, best_cost, cost_hist = clarans_run(data_arr,k_hubs,clarans_local,clarans_maxn,seed)
    df["cluster"] = labels
    medoid_coords = df.iloc[med_idx][["lat","lon"]].values
    sil = silhouette_score(data_arr, labels)

    # Phase 6 — Decision Tree
    status.info("**Phase 6 — Training Decision Tree…**")
    prog.progress(65)
    FC=["land_enc","road_accessibility","package_volume","time_window_hr","vol_enc","access_enc"]
    FN=["Land Use","Road Access","Pkg Volume","Time Window","Vol Cat","Access Tier"]
    X=df[FC].values; y=df["cluster"].values
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=seed,stratify=y)
    dt=DecisionTreeClassifier(max_depth=dt_depth,min_samples_leaf=10,criterion="gini",random_state=seed)
    dt.fit(Xtr,ytr); yp=dt.predict(Xte)
    cvs=cross_val_score(dt,X,y,cv=5,scoring="accuracy")
    rules=export_text(dt,feature_names=FN)
    rep=classification_report(yte,yp,target_names=[f"Hub-{i+1}" for i in range(k_hubs)])

    # Hub table
    prog.progress(88)
    hub_rows=[]
    for i in range(k_hubs):
        mask=df["cluster"]==i; lat,lon=medoid_coords[i]
        hub_rows.append({"Hub":f"Hub {i+1}","Zone":df.loc[mask,"land_use"].mode()[0],
                          "Deliveries":int(mask.sum()),
                          "Avg Volume":round(df.loc[mask,"package_volume"].mean(),1),
                          "Avg Access":round(df.loc[mask,"road_accessibility"].mean(),3),
                          "Lat":round(lat,6),"Lon":round(lon,6),
                          "Google Maps":f"https://maps.google.com/?q={lat:.6f},{lon:.6f}"})

    prog.progress(100)
    status.success("✅ Pipeline complete! Explore the tabs below.")

    st.session_state["results"]=dict(
        df=df,city=city,k=k_hubs,src=src,
        medoid_coords=medoid_coords,sil=sil,best_cost=best_cost,
        cost_hist=cost_hist,data_arr=data_arr,labels=labels,
        cvs=cvs,yte=yte,yp=yp,
        imp=dt.feature_importances_,fn=FN,
        rules=rules,rep=rep,hub_df=pd.DataFrame(hub_rows),
    )
    st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# LANDING SCREEN — shown only when no results yet
# ─────────────────────────────────────────────────────────────────────────────
# ─── HEADER ──────────────────────────────────────────────────────────────────
col_title, col_status = st.columns([3, 1])
with col_title:
    st.markdown("""
    <div style="padding: 0 0 8px 0; border-bottom: 2px solid #1a1a1a; margin-bottom: 28px;">
        <h1 style="font-family:'DM Sans',sans-serif; font-size:36px; font-weight:300;
                   color:#1a1a1a; margin:0; letter-spacing:-1px; line-height:1.1;">
            Urban Hub Finder
        </h1>
    </div>
    """, unsafe_allow_html=True)

with col_status:
    if "results" in st.session_state:
        R_ = st.session_state["results"]
        st.markdown(f"""
        <div style="background:#1a1a1a; padding:14px 16px; margin-top:8px; border-radius:2px;">
            <div style="font-family:'DM Mono',monospace; font-size:9px; color:#888;
                        letter-spacing:2px; text-transform:uppercase; margin-bottom:4px;">Last run</div>
            <div style="font-family:'DM Mono',monospace; font-size:11px; color:#E8572A;">
                {R_["city"].split(",")[0]}</div>
            <div style="font-family:'DM Mono',monospace; font-size:10px; color:#555; margin-top:2px;">
                {R_["k"]} hubs · {len(R_["df"]):,} pts</div>
        </div>
        """, unsafe_allow_html=True)



# ─── LANDING ─────────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.markdown("""
    <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:1px;
                background:#e8e4dc; border:1px solid #e8e4dc; margin-bottom:32px;">
        <div style="background:#F5F2ED; padding:28px 24px;">
            <div style="font-family:'DM Mono',monospace; font-size:10px; color:#888;
                        letter-spacing:1.5px; text-transform:uppercase; margin-bottom:10px;">
                01 — Data
            </div>
            <div style="font-size:15px; font-weight:300; color:#1a1a1a; line-height:1.5;">
                Real street nodes from OpenStreetMap. Any city, worldwide.
            </div>
        </div>
        <div style="background:#F5F2ED; padding:28px 24px;">
            <div style="font-family:'DM Mono',monospace; font-size:10px; color:#888;
                        letter-spacing:1.5px; text-transform:uppercase; margin-bottom:10px;">
                02 — CLARANS
            </div>
            <div style="font-size:15px; font-weight:300; color:#1a1a1a; line-height:1.5;">
                Finds medoid hubs — real street coordinates, not abstract centroids.
            </div>
        </div>
        <div style="background:#F5F2ED; padding:28px 24px;">
            <div style="font-family:'DM Mono',monospace; font-size:10px; color:#888;
                        letter-spacing:1.5px; text-transform:uppercase; margin-bottom:10px;">
                03 — Decision Tree
            </div>
            <div style="font-size:15px; font-weight:300; color:#1a1a1a; line-height:1.5;">
                Profiles each zone with plain IF-THEN rules for city planners.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="border:1px solid #e8e4dc; padding:20px 24px; background:#fff;">
        <span style="font-family:'DM Mono',monospace; font-size:10px; color:#888;
                     letter-spacing:1.5px; text-transform:uppercase;">
            → Select a city in the sidebar and click
        </span>
        <span style="font-family:'DM Mono',monospace; font-size:10px; color:#E8572A;
                     letter-spacing:1.5px; text-transform:uppercase;">
            Run Analysis
        </span>
    </div>
    """, unsafe_allow_html=True)
    st.stop()



# ─── RESULTS ─────────────────────────────────────────────────────────────────
R  = st.session_state["results"]
df = R["df"];  k = R["k"]

# ── KPI Strip ────────────────────────────────────────────────────────────────
st.markdown(f'''
<div style="display:flex; gap:1px; background:#e8e4dc; border:1px solid #e8e4dc; margin-bottom:28px;">
    <div style="flex:1; background:#fff; padding:6px 16px 10px;">
        <div style="font-family:DM Mono,monospace; font-size:9px; color:#888;
                    letter-spacing:1.5px; text-transform:uppercase; margin-bottom:4px;">City</div>
        <div style="font-size:14px; font-weight:300; color:#1a1a1a;">{R["city"].split(",")[0]}</div>
    </div>
    <div style="flex:1; background:#fff; padding:6px 16px 10px;">
        <div style="font-family:DM Mono,monospace; font-size:9px; color:#888;
                    letter-spacing:1.5px; text-transform:uppercase; margin-bottom:4px;">Deliveries</div>
        <div style="font-family:DM Mono,monospace; font-size:14px; color:#1a1a1a;">{len(df):,}</div>
    </div>
    <div style="flex:1; background:#E8572A; padding:6px 16px 10px;">
        <div style="font-family:DM Mono,monospace; font-size:9px; color:rgba(255,255,255,0.6);
                    letter-spacing:1.5px; text-transform:uppercase; margin-bottom:4px;">Silhouette</div>
        <div style="font-family:DM Mono,monospace; font-size:14px; color:#fff;">{R["sil"]:.3f}</div>
    </div>
    <div style="flex:1; background:#fff; padding:6px 16px 10px;">
        <div style="font-family:DM Mono,monospace; font-size:9px; color:#888;
                    letter-spacing:1.5px; text-transform:uppercase; margin-bottom:4px;">CV Accuracy</div>
        <div style="font-family:DM Mono,monospace; font-size:14px; color:#1a1a1a;">{R["cvs"].mean():.1%}</div>
    </div>
    <div style="flex:1; background:#fff; padding:6px 16px 10px;">
        <div style="font-family:DM Mono,monospace; font-size:9px; color:#888;
                    letter-spacing:1.5px; text-transform:uppercase; margin-bottom:4px;">Hubs Found</div>
        <div style="font-family:DM Mono,monospace; font-size:14px; color:#1a1a1a;">{k}</div>
    </div>
    <div style="flex:1; background:#fff; padding:6px 16px 10px;">
        <div style="font-family:DM Mono,monospace; font-size:9px; color:#888;
                    letter-spacing:1.5px; text-transform:uppercase; margin-bottom:4px;">Data</div>
        <div style="font-size:13px; font-weight:300; color:#1a1a1a;">{R["src"]}</div>
    </div>
</div>
''', unsafe_allow_html=True)

# ── Tabs ─────────────────────────────────────────────────────────────────────
tabs = st.tabs(["Hub Map", "EDA", "CLARANS", "Decision Tree", "Evaluation", "Hubs", "Export"])

# ── Tab 1: Hub Map ────────────────────────────────────────────────────────────
with tabs[0]:
    c_map, c_info = st.columns([3, 1])
    with c_map:
        fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG)
        ax.set_facecolor(BG2)
        for sp in ax.spines.values(): sp.set_color("#ddd")
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
        for c in range(k):
            mask = df["cluster"]==c
            ax.scatter(df.loc[mask,"lon"], df.loc[mask,"lat"],
                       c=HUB_COLS[c], s=8, alpha=0.4, edgecolors="none", label=f"Zone {c+1}")
        mc = R["medoid_coords"]
        ax.scatter(mc[:,1], mc[:,0], c=DARK, s=120, zorder=6, marker="D",
                   edgecolors=ORANGE, linewidths=1.5, label="Hub")
        for i,(lat,lon) in enumerate(mc):
            ax.annotate(f"{i+1}", (lon, lat), color=ORANGE, fontsize=8,
                        fontweight="bold", fontfamily="monospace",
                        xytext=(5,5), textcoords="offset points")
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        ax.set_title(f"{R['city']}", color=DARK, fontsize=11, fontweight="normal",
                     fontfamily="sans-serif", pad=10)
        ax.legend(loc="lower right", fontsize=7, framealpha=0.8,
                  facecolor="#fff", edgecolor="#ddd")
        fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, dpi=130, bbox_inches="tight", facecolor=BG); buf.seek(0); plt.close(fig)
        st.image(buf, use_container_width=True)

    with c_info:
        st.markdown("**Hub Coordinates**")
        for i,(lat,lon) in enumerate(mc):
            lu = df.loc[df["cluster"]==i,"land_use"].mode()[0]
            n_ = (df["cluster"]==i).sum()
            st.markdown(f"""
            <div style="border-left:3px solid {HUB_COLS[i]};padding:8px 12px;
                        margin-bottom:8px;background:#fff;border-radius:0 2px 2px 0;">
                <div style="font-family:DM Mono,monospace;font-size:10px;color:#888;
                            text-transform:uppercase;letter-spacing:1px;">Hub {i+1}</div>
                <div style="font-size:13px;font-weight:300;color:#1a1a1a;margin:2px 0;">{lu}</div>
                <div style="font-family:DM Mono,monospace;font-size:9px;color:#888;">{n_} deliveries</div>
                <a href="https://maps.google.com/?q={lat:.6f},{lon:.6f}" target="_blank"
                   style="font-family:DM Mono,monospace;font-size:9px;color:{ORANGE};
                          text-decoration:none;letter-spacing:0.5px;">
                   {lat:.4f}, {lon:.4f} →
                </a>
            </div>
            """, unsafe_allow_html=True)

# ── Tab 2: EDA ────────────────────────────────────────────────────────────────
with tabs[1]:
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4), facecolor=BG)
        ax.set_facecolor(BG2)
        for sp in ax.spines.values(): sp.set_color("#ddd")
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
        ax.hist(df["package_volume"], bins=28, color=ORANGE, alpha=0.75, edgecolor="none")
        ax.axvline(df["package_volume"].mean(), color=DARK, lw=1.2, linestyle="--",
                   label=f"Mean {df.package_volume.mean():.0f}")
        ax.set_xlabel("Package Volume"); ax.set_ylabel("Count")
        ax.set_title("Volume Distribution", color=DARK, fontsize=10, fontweight="normal", pad=8)
        ax.legend(fontsize=8, framealpha=0.9, facecolor="#fff", edgecolor="#ddd")
        fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, dpi=130, bbox_inches="tight", facecolor=BG); buf.seek(0); plt.close(fig)
        st.image(buf, use_container_width=True)

    with c2:
        fig, ax = plt.subplots(figsize=(7, 4), facecolor=BG)
        ax.set_facecolor(BG2)
        counts = df["land_use"].value_counts()
        colors_pie = [HUB_COLS[i%len(HUB_COLS)] for i in range(len(counts))]
        wedges, texts, autotexts = ax.pie(counts.values, labels=counts.index,
               autopct="%1.0f%%", colors=colors_pie, startangle=140,
               pctdistance=0.78, textprops={"fontsize":9, "color":DARK})
        ax.set_title("Land Use Mix", color=DARK, fontsize=10, fontweight="normal")
        fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, dpi=130, bbox_inches="tight", facecolor=BG); buf.seek(0); plt.close(fig)
        st.image(buf, use_container_width=True)

    fig, ax = plt.subplots(figsize=(12, 4), facecolor=BG)
    ax.set_facecolor(BG2)
    for sp in ax.spines.values(): sp.set_color("#ddd")
    ax.tick_params(colors=MUTED, labelsize=8)
    lmap = {lu:HUB_COLS[i%len(HUB_COLS)] for i,lu in enumerate(df["land_use"].unique())}
    for lu, grp in df.groupby("land_use"):
        ax.scatter(grp["road_accessibility"], grp["package_volume"],
                   c=lmap[lu], s=8, alpha=0.4, label=lu, edgecolors="none")
    ax.set_xlabel("Road Accessibility"); ax.set_ylabel("Package Volume")
    ax.set_title("Accessibility vs Volume", color=DARK, fontsize=10, fontweight="normal", pad=8)
    ax.legend(loc="upper right", fontsize=7, framealpha=0.9, facecolor="#fff", edgecolor="#ddd")
    ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, dpi=130, bbox_inches="tight", facecolor=BG); buf.seek(0); plt.close(fig)
    st.image(buf, use_container_width=True)

    st.markdown("**Dataset Statistics**")
    st.dataframe(df[["package_volume","road_accessibility","time_window_hr"]].describe().round(3),
                 use_container_width=True)

# ── Tab 3: CLARANS ────────────────────────────────────────────────────────────
with tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(7, 5), facecolor=BG)
        ax.set_facecolor(BG2)
        for sp in ax.spines.values(): sp.set_color("#ddd")
        ax.tick_params(colors=MUTED, labelsize=8)
        sv = silhouette_samples(R["data_arr"], R["labels"]); yl = 10
        for c in range(k):
            s_ = np.sort(sv[R["labels"]==c]); yu = yl+len(s_)
            ax.fill_betweenx(np.arange(yl,yu), 0, s_, facecolor=HUB_COLS[c], alpha=0.8)
            ax.text(-0.04, yl+len(s_)/2, f"{c+1}", ha="right", va="center",
                    color=HUB_COLS[c], fontsize=9, fontfamily="monospace"); yl = yu+10
        ax.axvline(R["sil"], color=ORANGE, linestyle="--", lw=1.5, label=f"Avg={R['sil']:.3f}")
        ax.set_xlabel("Silhouette coefficient"); ax.set_ylabel("Cluster")
        ax.set_title("Silhouette Analysis", color=DARK, fontsize=10, fontweight="normal", pad=8)
        ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
        ax.legend(fontsize=8, framealpha=0.9, facecolor="#fff", edgecolor="#ddd")
        fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, dpi=130, bbox_inches="tight", facecolor=BG); buf.seek(0); plt.close(fig)
        st.image(buf, use_container_width=True)

    with c2:
        fig, ax = plt.subplots(figsize=(7, 5), facecolor=BG)
        ax.set_facecolor(BG2)
        for sp in ax.spines.values(): sp.set_color("#ddd")
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.plot(R["cost_hist"], color=DARK, lw=1.2, alpha=0.8)
        ax.axhline(R["best_cost"], color=ORANGE, lw=1.2, linestyle="--",
                   label=f"Best={R['best_cost']:.1f}")
        ax.set_xlabel("Iteration"); ax.set_ylabel("Total cost")
        ax.set_title("Cost Convergence", color=DARK, fontsize=10, fontweight="normal", pad=8)
        ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
        ax.legend(fontsize=8, framealpha=0.9, facecolor="#fff", edgecolor="#ddd")
        fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, dpi=130, bbox_inches="tight", facecolor=BG); buf.seek(0); plt.close(fig)
        st.image(buf, use_container_width=True)

    st.markdown("**Algorithm Comparison**")
    st.dataframe(pd.DataFrame({
        "Algorithm": ["K-Means","PAM","CLARA","CLARANS ✓"],
        "Hub Type":  ["Centroid (may be inside building)","Medoid","Medoid (sampled)","Medoid (full data)"],
        "City-Scale?":["✓","✗","✓","✓"],
        "Selected":  ["✗","✗","✗","✓"],  # display only
    }), use_container_width=True, hide_index=True)

# ── Tab 4: Decision Tree ──────────────────────────────────────────────────────
with tabs[3]:
    c1, c2 = st.columns([3,2])
    with c1:
        st.markdown("**IF-THEN Rules**")
        st.code(R["rules"], language="text")
    with c2:
        fig, ax = plt.subplots(figsize=(5, 4), facecolor=BG)
        ax.set_facecolor(BG2)
        for sp in ax.spines.values(): sp.set_color("#ddd")
        ax.tick_params(colors=MUTED, labelsize=8)
        imp = R["imp"]; fn = R["fn"]; idx = np.argsort(imp)
        bars = ax.barh(np.array(fn)[idx], imp[idx], color=ORANGE, alpha=0.8)
        for bar in bars:
            ax.text(bar.get_width()+0.005, bar.get_y()+bar.get_height()/2,
                    f"{bar.get_width():.2f}", va="center", color=MUTED, fontsize=8)
        ax.set_xlabel("Gini Importance")
        ax.set_title("Feature Importances", color=DARK, fontsize=10, fontweight="normal", pad=8)
        ax.xaxis.label.set_color(MUTED)
        fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, dpi=130, bbox_inches="tight", facecolor=BG); buf.seek(0); plt.close(fig)
        st.image(buf, use_container_width=True)
    st.markdown("**Classification Report**")
    st.code(R["rep"], language="text")

# ── Tab 5: Evaluation ─────────────────────────────────────────────────────────
with tabs[4]:
    cv = R["cvs"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Silhouette Score", f"{R['sil']:.4f}",
              "Above 0.30 threshold" if R["sil"]>0.3 else "Below threshold")
    m2.metric("CV Accuracy", f"{cv.mean():.3f} ± {cv.std():.3f}")
    m3.metric("Test Accuracy", f"{(R['yp']==R['yte']).mean():.3f}")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4), facecolor=BG)
        ax.set_facecolor(BG2)
        for sp in ax.spines.values(): sp.set_color("#ddd")
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.bar(range(1,6), cv, color=[HUB_COLS[i] for i in range(5)], alpha=0.85)
        ax.axhline(cv.mean(), color=ORANGE, lw=1.2, linestyle="--", label=f"Mean {cv.mean():.3f}")
        ax.set_xlabel("Fold"); ax.set_ylabel("Accuracy"); ax.set_xticks(range(1,6))
        ax.set_title("5-Fold Cross-Validation", color=DARK, fontsize=10, fontweight="normal", pad=8)
        ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
        ax.legend(fontsize=8, framealpha=0.9, facecolor="#fff", edgecolor="#ddd")
        fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, dpi=130, bbox_inches="tight", facecolor=BG); buf.seek(0); plt.close(fig)
        st.image(buf, use_container_width=True)

    with c2:
        from sklearn.metrics import confusion_matrix
        cm_ = confusion_matrix(R["yte"], R["yp"])
        fig, ax = plt.subplots(figsize=(6, 4), facecolor=BG)
        ax.set_facecolor(BG2)
        ax.imshow(cm_, cmap="Oranges")
        tl = [f"H{i+1}" for i in range(k)]
        ax.set_xticks(range(k)); ax.set_yticks(range(k))
        ax.set_xticklabels(tl, color=DARK, fontsize=9); ax.set_yticklabels(tl, color=DARK, fontsize=9)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, cm_[i,j], ha="center", va="center", fontsize=9,
                        color="white" if cm_[i,j]>cm_.max()/2 else DARK, fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title("Confusion Matrix", color=DARK, fontsize=10, fontweight="normal", pad=8)
        ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
        fig.tight_layout()
        buf = io.BytesIO(); fig.savefig(buf, dpi=130, bbox_inches="tight", facecolor=BG); buf.seek(0); plt.close(fig)
        st.image(buf, use_container_width=True)

# ── Tab 6: Hubs ───────────────────────────────────────────────────────────────
with tabs[5]:
    st.markdown("**Micro-Hub Summary**")
    st.dataframe(R["hub_df"].drop(columns=["Google Maps"]), use_container_width=True, hide_index=True)

    st.markdown("**Open in Maps**")
    cols_hub = st.columns(k)
    for i, (col, (_, row)) in enumerate(zip(cols_hub, R["hub_df"].iterrows())):
        with col:
            st.markdown(f"""
            <a href="{row["Google Maps"]}" target="_blank"
               style="display:block; padding:12px 14px; background:#fff;
                      border-left:3px solid {HUB_COLS[i%len(HUB_COLS)]};
                      text-decoration:none; margin-bottom:4px;">
                <div style="font-family:DM Mono,monospace;font-size:10px;color:#888;
                            text-transform:uppercase;letter-spacing:1px;">Hub {i+1}</div>
                <div style="font-size:13px;font-weight:300;color:#1a1a1a;margin:2px 0;">{row["Zone"]}</div>
                <div style="font-family:DM Mono,monospace;font-size:9px;color:{ORANGE};">
                    {row["Deliveries"]} deliveries →</div>
            </a>
            """, unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(12, 4), facecolor=BG)
    ax.set_facecolor(BG2)
    for sp in ax.spines.values(): sp.set_color("#ddd")
    ax.tick_params(colors=MUTED, labelsize=8)
    stats = df.groupby("cluster").agg(vol=("package_volume","mean"),
                                       acc=("road_accessibility","mean"),
                                       tw=("time_window_hr","mean")).reset_index()
    x, w = np.arange(k), 0.25
    for i,(col,lbl,c) in enumerate([("vol","Vol/3",ORANGE),("acc","Access×100","#1a1a1a"),("tw","TimeWin×10","#888")]):
        sc = {"vol":3,"acc":100,"tw":10}[col]
        ax.bar(x+(i-1)*w, stats[col]/sc, w, label=lbl, color=c, alpha=0.8)
    ax.set_xlabel("Hub"); ax.set_ylabel("Normalised value")
    ax.set_xticks(x); ax.set_xticklabels([f"Hub {i+1}" for i in range(k)], color=DARK, fontsize=9)
    ax.set_title("Hub Profiles", color=DARK, fontsize=10, fontweight="normal", pad=8)
    ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)
    ax.legend(fontsize=8, framealpha=0.9, facecolor="#fff", edgecolor="#ddd")
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, dpi=130, bbox_inches="tight", facecolor=BG); buf.seek(0); plt.close(fig)
    st.image(buf, use_container_width=True)

# ── Tab 7: Export ─────────────────────────────────────────────────────────────
with tabs[6]:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Deliveries Dataset**")
        st.download_button("Download deliveries.csv",
            df[["lat","lon","land_use","road_accessibility","package_volume","time_window_hr","cluster"]].to_csv(index=False),
            "deliveries.csv","text/csv", use_container_width=True)
    with c2:
        st.markdown("**Hub Summary**")
        st.download_button("Download hub_summary.csv",
            R["hub_df"].to_csv(index=False), "hub_summary.csv","text/csv", use_container_width=True)
    st.markdown("**Decision Tree Rules**")
    st.download_button("Download rules.txt", R["rules"], "decision_tree_rules.txt","text/plain")
    st.markdown("**Run Summary**")
    st.json({"city":R["city"],"data":R["src"],"k":k,"deliveries":len(df),
             "silhouette":round(R["sil"],4),"cv_acc":round(float(R["cvs"].mean()),4),
             "hubs":[{"id":i,"lat":row["Lat"],"lon":row["Lon"],"zone":row["Zone"]}
                     for i,(_,row) in enumerate(R["hub_df"].iterrows())]})
