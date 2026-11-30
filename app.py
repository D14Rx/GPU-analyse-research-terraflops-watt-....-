"""
NVIDIA Semiconductor Market Intelligence Portal
DeepTech Spike Project - FastAPI backend, Matplotlib analytics and a SQLite GPU database.

Run it:
    pip install -r requirements.txt
    uvicorn app:app --reload --port 8000
Then open http://127.0.0.1:8000

Design notes
------------
* The flagship dataset required by the brief is embedded in this file as a Pandas
  DataFrame (`GPU_DF`) and is the single source of truth for the three charts.
* A small SQLite database (`data/gpus.db`) mirrors the flagship rows and adds
  further parts so that the "lightweight / optimal accelerator" search has a
  meaningful corpus. All filtering, metric computation and ranking run in SQL.
* Charts are rendered with Matplotlib into an `io.BytesIO` buffer and streamed
  back as `image/png` (the FastAPI/Starlette equivalent of Flask's `send_file`).
* Everything - code, API payloads, UI copy and docs - is written in English.
"""

from __future__ import annotations

import io
import json
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # headless rendering - mandatory for a server process

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# --------------------------------------------------------------------------- paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "gpus.db"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- theme
NVIDIA_GREEN = "#76B900"
DEEP_GREEN = "#1B3A2B"
INK = "#1A1F24"
MUTED = "#6B7280"
AMBER = "#F0A202"
BLUE = "#3A6EA5"
RED = "#D1495B"
LILAC = "#8E7DBE"
TEAL = "#2F8F83"

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#C9CFD6",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#DDE3E8",
        "grid.linestyle": ":",
        "grid.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "legend.frameon": True,
        "legend.framealpha": 0.95,
    }
)


def _use_clean_style() -> None:
    """Use the cleanest available seaborn-style whitegrid theme."""
    for candidate in ("seaborn-v0_8-whitegrid", "seaborn-whitegrid", "ggplot"):
        try:
            plt.style.use(candidate)
            break
        except OSError:
            continue
    plt.rcParams.update({"axes.grid": True, "grid.color": "#DDE3E8", "grid.linestyle": ":"})


# =========================================================================== DATA
# The flagship dataset required by the brief.
GPU_DF = pd.DataFrame(
    {
        "Model": ["GTX 1080 Ti", "RTX 3090", "RTX 4090", "H100 Tensor Core", "B200 Blackwell"],
        "Release Year": [2017, 2020, 2022, 2023, 2025],
        "MSRP (USD)": [699, 1499, 1599, 30000, 35000],
        "Transistors (B)": [12.0, 28.3, 76.3, 80.0, 208.0],
        "VRAM (GB)": [11, 24, 24, 80, 192],
        "TDP (W)": [250, 350, 450, 700, 1000],
    }
)


def enrich(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the derived engineering metrics used by the charts and the API."""
    out = frame.copy()
    out["Transistors per Watt (B/W)"] = out["Transistors (B)"] / out["TDP (W)"]
    out["VRAM per Watt (GB/W)"] = out["VRAM (GB)"] / out["TDP (W)"]
    out["USD per Billion Transistors"] = out["MSRP (USD)"] / out["Transistors (B)"]
    out["USD per GB VRAM"] = out["MSRP (USD)"] / out["VRAM (GB)"]
    out["Era"] = out["Release Year"].map(
        lambda y: "GPU era" if y < 2023 else ("AI accelerator era" if y >= 2023 else "transition")
    )
    return out


ENRICHED_DF = enrich(GPU_DF)

# Extra parts so the "lightweight / optimal accelerator" search has a real corpus.
# Transistor counts for modern parts are widely reported; where a figure is an
# estimate it is flagged in the `notes` column.
EXTRA_GPUS: List[Dict[str, Any]] = [
    # model, vendor, segment, architecture, year, msrp, transistors_b, vram_gb, tdp_w, memory, notes
    ("GeForce GTX 1080", "NVIDIA", "consumer", "Turing", 2016, 699, 11.8, 8, 180, "GDDR5X", "Pascal flagship"),
    ("GeForce RTX 2080 Ti", "NVIDIA", "consumer", "Turing", 2018, 1199, 13.7, 11, 250, "GDDR6", "Last dual-slot flagship"),
    ("GeForce RTX 3060 Ti", "NVIDIA", "consumer", "Ampere", 2020, 399, 17.2, 8, 200, "GDDR6", "Mid-range efficiency pick"),
    ("GeForce RTX 4080 SUPER", "NVIDIA", "consumer", "Ada Lovelace", 2022, 999, 35.3, 16, 320, "GDDR6X", "Ada refresh"),
    ("GeForce RTX 5070 Ti", "NVIDIA", "consumer", "Blackwell", 2025, 749, 48.0, 16, 300, "GDDR7", "Blackwell mainstream"),
    ("GeForce RTX 5090", "NVIDIA", "consumer", "Blackwell", 2025, 1999, 217.6, 32, 575, "GDDR7", "Blackwell consumer flagship"),
    ("RTX A4000", "NVIDIA", "workstation", "Ampere", 2021, 2299, 17.2, 16, 140, "GDDR6", "Lowest-power workstation card"),
    ("RTX A6000", "NVIDIA", "workstation", "Ampere", 2020, 4650, 28.3, 48, 300, "GDDR6", "48 GB without a datacentre SKU"),
    ("RTX PRO 6000 Blackwell", "NVIDIA", "workstation", "Blackwell", 2025, 8565, 216.0, 96, 600, "GDDR7", "Transistor count is an estimate"),
    ("Tesla T4", "NVIDIA", "datacenter", "Turing", 2018, 2500, 13.2, 16, 70, "GDDR5", "Reference lightweight inference card"),
    ("NVIDIA L4", "NVIDIA", "datacenter", "Ada Lovelace", 2023, 2800, 29.3, 24, 72, "GDDR6", "Lowest-power L4 inference accelerator"),
    ("NVIDIA L40S", "NVIDIA", "datacenter", "Ada Lovelace", 2023, 7000, 72.6, 48, 350, "GDDR6", "Rendering + inference blend"),
    ("NVIDIA A100 80GB PCIe", "NVIDIA", "datacenter", "Ampere", 2020, 11500, 54.2, 80, 300, "HBM2e", "PCIe form factor lowers TDP"),
    ("NVIDIA A100 40GB", "NVIDIA", "datacenter", "Ampere", 2020, 8000, 54.2, 40, 400, "HBM2", "SXM sibling runs hotter"),
    ("NVIDIA H20", "NVIDIA", "datacenter", "Hopper", 2024, 12000, 80.0, 96, 400, "HBM3", "Export-compliant Hopper SKU"),
    ("NVIDIA H200 Tensor Core", "NVIDIA", "datacenter", "Hopper", 2024, 33000, 80.0, 141, 700, "HBM3e", "High-bandwidth Hopper refresh"),
    ("NVIDIA GH200 Grace Hopper", "NVIDIA", "datacenter", "Hopper", 2023, 42000, 80.0, 96, 700, "HBM3", "Grace CPU + H100 in one module"),
    ("Radeon RX 7900 XTX", "AMD", "consumer", "RDNA 3", 2022, 999, 61.0, 24, 355, "GDDR6", "Competitive consumer flagship"),
    ("AMD Instinct MI300X", "AMD", "datacenter", "CDNA 3", 2023, 15000, 153.0, 192, 750, "HBM3", "Closest datacenter peer to B200"),
]


# ============================================================================ DB
SCHEMA = """
CREATE TABLE IF NOT EXISTS gpus (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    model           TEXT    NOT NULL UNIQUE,
    vendor          TEXT    NOT NULL,
    segment         TEXT    NOT NULL,
    architecture    TEXT,
    release_year    INTEGER NOT NULL,
    msrp_usd        INTEGER,
    transistors_b   REAL,
    vram_gb         REAL,
    tdp_w           INTEGER,
    memory_type     TEXT,
    notes           TEXT
);
CREATE INDEX IF NOT EXISTS idx_gpus_vendor  ON gpus(vendor);
CREATE INDEX IF NOT EXISTS idx_gpus_segment ON gpus(segment);
CREATE INDEX IF NOT EXISTS idx_gpus_year   ON gpus(release_year);
"""


def db_connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> int:
    """Create the schema and seed it with the flagship rows + the extra corpus."""
    with db_connect() as conn:
        conn.executescript(SCHEMA)
        existing = {r["model"] for r in conn.execute("SELECT model FROM gpus")}

        for row in GPU_DF.itertuples(index=False):
            model = row[0]
            if model in existing:
                continue
            architecture, segment = {
                "GTX 1080 Ti": ("Pascal", "consumer"),
                "RTX 3090": ("Ampere", "consumer"),
                "RTX 4090": ("Ada Lovelace", "consumer"),
                "H100 Tensor Core": ("Hopper", "datacenter"),
                "B200 Blackwell": ("Blackwell", "datacenter"),
            }[model]
            memory = "GDDR5X" if model == "GTX 1080 Ti" else (
                "GDDR6X" if model == "RTX 4090" else (
                    "HBM3" if "H100" in model else ("HBM3e" if "B200" in model else "GDDR6")))
            conn.execute(
                """INSERT INTO gpus (model, vendor, segment, architecture, release_year,
                                     msrp_usd, transistors_b, vram_gb, tdp_w, memory_type, notes)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (model, "NVIDIA", segment, architecture, int(row[1]), int(row[2]),
                 float(row[3]), int(row[4]), int(row[5]), memory, "Flagship dataset"),
            )

        for (model, vendor, segment, arch, year, msrp, tr, vram, tdp, mem, notes) in EXTRA_GPUS:
            if model in existing:
                continue
            conn.execute(
                """INSERT INTO gpus (model, vendor, segment, architecture, release_year,
                                     msrp_usd, transistors_b, vram_gb, tdp_w, memory_type, notes)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (model, vendor, segment, arch, year, msrp, tr, vram, tdp, mem, notes),
            )
        conn.commit()
        return conn.execute("SELECT COUNT(*) FROM gpus").fetchone()[0]


# SQL-side metric + normalisation. The composite "optimal score" mixes three
# min-max normalised dimensions: engineering efficiency, practical performance
# per watt and value per dollar.
SEARCH_SQL = """
WITH base AS (
    SELECT g.*,
           g.transistors_b / NULLIF(g.tdp_w, 0)                  AS transistors_per_watt,
           g.vram_gb / NULLIF(g.tdp_w, 0)                       AS vram_per_watt,
           g.vram_gb / (NULLIF(g.msrp_usd, 0) / 1000.0)         AS vram_gb_per_1k_usd,
           g.msrp_usd / NULLIF(g.transistors_b, 0)              AS usd_per_billion_transistors
    FROM gpus g
    WHERE (:q IS NULL OR g.model LIKE '%' || :q || '%' OR g.architecture LIKE '%' || :q || '%')
      AND (:vendor   IS NULL OR g.vendor = :vendor)
      AND (:segment  IS NULL OR g.segment = :segment)
      AND (:max_tdp  IS NULL OR g.tdp_w <= :max_tdp)
      AND (:min_vram IS NULL OR g.vram_gb >= :min_vram)
      AND (:max_msrp IS NULL OR g.msrp_usd <= :max_msrp)
      AND (:min_year IS NULL OR g.release_year >= :min_year)
),
norm AS (
    SELECT base.*,
        CASE WHEN MAX(transistors_per_watt) OVER () > MIN(transistors_per_watt) OVER ()
             THEN (transistors_per_watt - MIN(transistors_per_watt) OVER ()) * 1.0 /
                  (MAX(transistors_per_watt) OVER () - MIN(transistors_per_watt) OVER ())
             ELSE 0 END AS n_efficiency,
        CASE WHEN MAX(vram_per_watt) OVER () > MIN(vram_per_watt) OVER ()
             THEN (vram_per_watt - MIN(vram_per_watt) OVER ()) * 1.0 /
                  (MAX(vram_per_watt) OVER () - MIN(vram_per_watt) OVER ())
             ELSE 0 END AS n_perf_per_watt,
        CASE WHEN MAX(vram_gb_per_1k_usd) OVER () > MIN(vram_gb_per_1k_usd) OVER ()
             THEN (vram_gb_per_1k_usd - MIN(vram_gb_per_1k_usd) OVER ()) * 1.0 /
                  (MAX(vram_gb_per_1k_usd) OVER () - MIN(vram_gb_per_1k_usd) OVER ())
             ELSE 0 END AS n_value
    FROM base
)
SELECT norm.*,
       ROUND(0.40 * n_efficiency + 0.35 * n_perf_per_watt + 0.25 * n_value, 4) AS optimal_score
FROM norm
ORDER BY {sort_col} {sort_dir}
LIMIT :limit OFFSET :offset
"""

COUNT_SQL = """
SELECT COUNT(*) FROM gpus g
WHERE (:q IS NULL OR g.model LIKE '%' || :q || '%' OR g.architecture LIKE '%' || :q || '%')
  AND (:vendor   IS NULL OR g.vendor = :vendor)
  AND (:segment  IS NULL OR g.segment = :segment)
  AND (:max_tdp  IS NULL OR g.tdp_w <= :max_tdp)
  AND (:min_vram IS NULL OR g.vram_gb >= :min_vram)
  AND (:max_msrp IS NULL OR g.msrp_usd <= :max_msrp)
  AND (:min_year IS NULL OR g.release_year >= :min_year)
"""

SORTABLE = {
    "optimal_score": "optimal_score",
    "vram_per_watt": "vram_per_watt",
    "transistors_per_watt": "transistors_per_watt",
    "vram_gb": "vram_gb",
    "tdp_w": "tdp_w",
    "msrp_usd": "msrp_usd",
    "release_year": "release_year",
    "transistors_b": "transistors_b",
    "model": "model",
}


# ======================================================================== CHARTS
def _finish(fig: plt.Figure, buf: io.BytesIO) -> bytes:
    """Persist the figure into the buffer, free the figure and return the bytes."""
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)  # mandatory: never leak figures in a long-running server
    buf.seek(0)
    return buf.getvalue()


def _footnote(fig: plt.Figure, text: str) -> None:
    fig.text(0.01, -0.04, text, fontsize=7.6, color=MUTED, ha="left", va="top")


def chart_transistors() -> bytes:
    """Horizontal bar chart of transistor count per flagship GPU (smallest -> largest)."""
    _use_clean_style()
    df = GPU_DF.sort_values("Transistors (B)").reset_index(drop=True)
    colors = [BLUE, TEAL, AMBER, LILAC, NVIDIA_GREEN]

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    bars = ax.barh(df["Model"], df["Transistors (B)"], color=colors, height=0.62, zorder=3)
    bars[-1].set_edgecolor(DEEP_GREEN)
    bars[-1].set_linewidth(1.4)

    for bar, value in zip(bars, df["Transistors (B)"]):
        ax.text(
            value + 3,
            bar.get_y() + bar.get_height() / 2,
            f"{value:g} B",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=INK,
        )

    ax.set_xlabel("Transistor count (billions)")
    ax.set_ylabel("")
    ax.set_title("Transistor density per flagship GPU - 12 B to 208 B in eight years")
    ax.set_xlim(0, df["Transistors (B)"].max() * 1.22)
    ax.grid(axis="y", visible=False)

    multiple = df["Transistors (B)"].iloc[-1] / df["Transistors (B)"].iloc[0]
    ax.annotate(
        f"{multiple:.1f}x more transistors\nin 8 years of product cadence",
        xy=(df["Transistors (B)"].iloc[-1], 4),
        xytext=(df["Transistors (B)"].iloc[-1] * 0.44, 3.25),
        fontsize=9,
        color=DEEP_GREEN,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=DEEP_GREEN, lw=1.2),
    )
    _footnote(fig, "Source: NVIDIA product specifications; embedded flagship dataset (2017-2025).")
    return _finish(fig, io.BytesIO())


def chart_vram_evolution(log_scale: bool = False) -> bytes:
    """Line chart of VRAM growth per year, showing the AI-era step change."""
    _use_clean_style()
    df = GPU_DF.sort_values("Release Year")

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.plot(
        df["Release Year"],
        df["VRAM (GB)"],
        color=NVIDIA_GREEN,
        lw=2.6,
        marker="o",
        ms=8,
        zorder=4,
        label="VRAM shipped per flagship GPU",
    )
    ax.fill_between(df["Release Year"], df["VRAM (GB)"], alpha=0.12, color=NVIDIA_GREEN, zorder=2)

    for year, vram in zip(df["Release Year"], df["VRAM (GB)"]):
        ax.annotate(
            f"{vram} GB",
            (year, vram),
            textcoords="offset points",
            xytext=(0, 13),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color=INK,
        )

    ax.axvspan(2022.6, 2026, color=AMBER, alpha=0.10, zorder=0)
    ax.text(2024.3, df["VRAM (GB)"].max() * 1.06, "AI ERA", ha="center", fontsize=11,
            color="#9C6A00", fontweight="bold")
    ax.annotate(
        "H100: the step from a graphics\ncard to a datacenter product\n(+56 GB in one generation)",
        xy=(2023, 80),
        xytext=(2017.55, 120),
        fontsize=8.8,
        color=DEEP_GREEN,
        arrowprops=dict(arrowstyle="->", color=DEEP_GREEN, lw=1.2),
    )
    ax.annotate(
        "B200: 192 GB - a full\ntraining node in one socket",
        xy=(2025, 192),
        xytext=(2021.3, 205),
        fontsize=8.8,
        color=DEEP_GREEN,
        arrowprops=dict(arrowstyle="->", color=DEEP_GREEN, lw=1.2),
    )

    if log_scale:
        ax.set_yscale("log")
        ax.set_ylabel("VRAM per flagship GPU (GB, log scale)")
    else:
        ax.set_ylabel("VRAM per flagship GPU (GB)")

    ax.set_xlabel("Release year")
    ax.set_title("VRAM evolution: flat for five years, then the AI-era staircase")
    ax.set_xticks(sorted(df["Release Year"]))
    ax.set_xlim(df["Release Year"].min() - 0.7, df["Release Year"].max() + 0.7)
    ax.set_ylim(0, df["VRAM (GB)"].max() * 1.32)
    _footnote(fig, "Source: NVIDIA product specifications; embedded flagship dataset (2017-2025).")
    return _finish(fig, io.BytesIO())


def chart_efficiency() -> bytes:
    """Bar chart of the custom metric: transistors per watt (engineering efficiency)."""
    _use_clean_style()
    df = GPU_DF.copy()
    df["B/W"] = df["Transistors (B)"] / df["TDP (W)"]
    df = df.sort_values("B/W").reset_index(drop=True)
    colors = [BLUE, TEAL, AMBER, LILAC, NVIDIA_GREEN]

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    bars = ax.bar(df["Model"], df["B/W"], color=colors, width=0.6, zorder=3)

    for bar, value in zip(bars, df["B/W"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.012,
            f"{value:.3f}",
            ha="center",
            fontsize=10,
            fontweight="bold",
            color=INK,
        )

    ax.set_ylabel("Transistors per watt (B/W)")
    ax.set_xlabel("")
    ax.set_title("Engineering efficiency: transistors per watt across flagship generations")
    ax.set_ylim(0, df["B/W"].max() * 1.3)
    ax.grid(axis="x", visible=False)

    # Secondary lens: usable memory per watt, the metric that actually matters
    # for a rack, a datacenter or a workstation.
    ax2 = ax.twinx()
    ax2.grid(False)
    vram_w = (GPU_DF["VRAM (GB)"] / GPU_DF["TDP (W)"]).reindex(df.index)
    ax2.plot(
        df["Model"],
        vram_w,
        color=RED,
        lw=2.0,
        marker="D",
        ms=6,
        zorder=5,
        label="VRAM per watt (GB/W)",
    )
    ax2.set_ylabel("VRAM per watt (GB/W)", color=RED)
    ax2.tick_params(axis="y", colors=RED)
    ax2.set_ylim(0, vram_w.max() * 1.45)
    ax2.legend(loc="upper left", fontsize=8.6)

    gain = df["B/W"].iloc[-1] / df["B/W"].iloc[0]
    ax.annotate(
        f"GTX 1080 Ti -> B200:\n{gain:.1f}x more silicon per watt",
        xy=(4, df["B/W"].iloc[-1]),
        xytext=(1.15, df["B/W"].max() * 1.08),
        fontsize=9,
        color=DEEP_GREEN,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=DEEP_GREEN, lw=1.2),
    )
    _footnote(
        fig,
        "Metric: Transistors (B) / TDP (W). Secondary lens: VRAM (GB) / TDP (W). "
        "Source: NVIDIA product specifications.",
    )
    return _finish(fig, io.BytesIO())


# ======================================================================== APP
@asynccontextmanager
async def lifespan(app: FastAPI):
    count = init_db()
    app.state.gpu_count = count
    yield


app = FastAPI(
    title="NVIDIA Semiconductor Market Intelligence Portal",
    description=(
        "DeepTech Spike Project - analytical portal on NVIDIA hardware scaling: "
        "transistor density, VRAM architecture evolution, energy efficiency and a "
        "SQLite-backed search for lightweight / optimal accelerators."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def png_response(payload: bytes, filename: str) -> Response:
    """Stream a PNG buffer back to the browser (FastAPI equivalent of send_file)."""
    return Response(
        content=payload,
        media_type="image/png",
        headers={"Content-Disposition": f'inline; filename="{filename}"', "Cache-Control": "no-store"},
    )


# ------------------------------------------------------------------- page + api
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    """Render the single-page portal."""
    # to_json() converts numpy scalars into native Python types that json can serialise
    flagship = json.loads(ENRICHED_DF.to_json(orient="records"))
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "flagship": flagship,
            "gpu_count": getattr(request.app.state, "gpu_count", 0),
            "insights": compute_insights(),
        },
    )


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "database": str(DB_PATH), "gpus": getattr(app.state, "gpu_count", 0)}


@app.get("/chart/transistors")
def chart_transistors_endpoint() -> Response:
    """Horizontal bar chart: transistor count per flagship GPU (ascending)."""
    return png_response(chart_transistors(), "nvidia_transistor_density.png")


@app.get("/chart/vram_evolution")
def chart_vram_endpoint(log: bool = Query(False, description="Use a logarithmic y-axis")) -> Response:
    """Line chart: VRAM per flagship GPU over time (the AI-era staircase)."""
    return png_response(chart_vram_evolution(log_scale=log), "nvidia_vram_evolution.png")


@app.get("/chart/efficiency")
def chart_efficiency_endpoint() -> Response:
    """Bar chart: transistors per watt (engineering efficiency)."""
    return png_response(chart_efficiency(), "nvidia_energy_efficiency.png")


@app.get("/api/summary")
def api_summary() -> Dict[str, Any]:
    """The flagship dataset plus derived metrics, as JSON."""
    return {
        "flagship": json.loads(ENRICHED_DF.to_json(orient="records")),
        "insights": compute_insights(),
    }


def compute_insights() -> Dict[str, Any]:
    """Headline numbers for the dashboard tiles."""
    df = GPU_DF
    first, last = df.iloc[0], df.iloc[-1]
    years = int(last["Release Year"] - first["Release Year"])
    eff_first = first["Transistors (B)"] / first["TDP (W)"]
    eff_last = last["Transistors (B)"] / last["TDP (W)"]
    return {
        "years_covered": years,
        "models": int(len(df)),
        "transistor_multiple": round(float(last["Transistors (B)"] / first["Transistors (B)"]), 2),
        "vram_multiple": round(float(last["VRAM (GB)"] / first["VRAM (GB)"]), 2),
        "efficiency_multiple": round(float(eff_last / eff_first), 2),
        "efficiency_now_b_per_w": round(float(eff_last), 3),
        "price_per_billion_transistors_now": round(float(last["MSRP (USD)"] / last["Transistors (B)"]), 1),
        "price_per_billion_transistors_then": round(float(first["MSRP (USD)"] / first["Transistors (B)"]), 1),
        "price_per_transistor_multiple": round(
            float(
                (first["MSRP (USD)"] / first["Transistors (B)"])
                / (last["MSRP (USD)"] / last["Transistors (B)"])
            ),
            2,
        ),
        "vram_per_watt_now": round(float(last["VRAM (GB)"] / last["TDP (W)"]), 4),
    }


@app.get("/api/gpus")
def api_gpus(
    q: Optional[str] = Query(None, description="Free-text match on model or architecture"),
    vendor: Optional[str] = Query(None, description="NVIDIA | AMD"),
    segment: Optional[str] = Query(None, description="consumer | workstation | datacenter"),
    max_tdp: Optional[int] = Query(None, ge=0, description="Maximum TDP in watts"),
    min_vram: Optional[float] = Query(None, ge=0, description="Minimum VRAM in GB"),
    max_msrp: Optional[int] = Query(None, ge=0, description="Maximum MSRP in USD"),
    min_year: Optional[int] = Query(None, ge=1980, description="Earliest release year"),
    sort_by: str = Query("optimal_score", description="Sort key"),
    order: str = Query("desc", description="asc | desc"),
    limit: int = Query(25, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Dict[str, Any]:
    """
    Search the GPU database.

    All filtering, metric computation and ranking happen in SQL. The composite
    `optimal_score` is a min-max normalised blend of engineering efficiency
    (transistors per watt), practical performance per watt (VRAM per watt) and
    value (VRAM per 1k USD).
    """
    sort_col = SORTABLE.get(sort_by, "optimal_score")
    sort_dir = "ASC" if order.lower() == "asc" else "DESC"
    params = {
        "q": q,
        "vendor": vendor,
        "segment": segment,
        "max_tdp": max_tdp,
        "min_vram": min_vram,
        "max_msrp": max_msrp,
        "min_year": min_year,
        "sort_col": sort_col,
        "sort_dir": sort_dir,
        "limit": limit,
        "offset": offset,
    }
    with db_connect() as conn:
        rows = conn.execute(SEARCH_SQL.format(sort_col=sort_col, sort_dir=sort_dir), params).fetchall()
        total = conn.execute(COUNT_SQL, params).fetchone()[0]
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "sort_by": sort_by,
        "results": [dict(r) for r in rows],
    }


@app.get("/api/gpus/optimal")
def api_gpus_optimal(
    limit: int = Query(5, ge=1, le=50),
    max_tdp: Optional[int] = Query(None, ge=0, description="Cap the power envelope"),
    min_vram: Optional[float] = Query(None, ge=0),
    max_msrp: Optional[int] = Query(None, ge=0),
    mode: str = Query("balanced", description="balanced | lightweight | powerful"),
) -> Dict[str, Any]:
    """Rank the database for 'lightweight and optimal' picks."""
    if mode == "lightweight":
        sort_by = "vram_per_watt"
    elif mode == "powerful":
        sort_by = "transistors_per_watt"
    else:
        sort_by = "optimal_score"
    params = {
        "q": None,
        "vendor": None,
        "segment": None,
        "max_tdp": max_tdp,
        "min_vram": min_vram,
        "max_msrp": max_msrp,
        "min_year": None,
        "sort_col": SORTABLE[sort_by],
        "sort_dir": "DESC",
        "limit": limit,
        "offset": 0,
    }
    with db_connect() as conn:
        rows = conn.execute(SEARCH_SQL.format(sort_col=params["sort_col"], sort_dir="DESC"), params).fetchall()
    return {"mode": mode, "results": [dict(r) for r in rows]}


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
