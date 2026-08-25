"""
dashboard.py - Interactive Dash dashboard for Teiko Technical Assessment
Run with: python dashboard.py  |  Open: http://127.0.0.1:8050
"""

import os
import sqlite3
import traceback
from io import StringIO

import pandas as pd
import numpy as np
from scipy import stats
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, dash_table, Input, Output
import dash_bootstrap_components as dbc

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DB_PATH = "teiko.db"
POPS = ["b_cell", "cd8_t_cell", "cd4_t_cell", "nk_cell", "monocyte"]
POP_LABELS = {
    "b_cell":     "B Cell",
    "cd8_t_cell": "CD8+ T Cell",
    "cd4_t_cell": "CD4+ T Cell",
    "nk_cell":    "NK Cell",
    "monocyte":   "Monocyte",
}
COLORS = {
    "bg":      "#0d1117",
    "card":    "#161b22",
    "border":  "#30363d",
    "accent":  "#58a6ff",
    "accent2": "#3fb950",
    "resp":    "#58a6ff",
    "nonresp": "#f78166",
    "text":    "#e6edf3",
    "muted":   "#8b949e",
}
PLOT_LAYOUT = dict(
    paper_bgcolor=COLORS["card"],
    plot_bgcolor=COLORS["card"],
    font=dict(color=COLORS["text"], family="Inter, sans-serif"),
    margin=dict(l=50, r=20, t=50, b=40),
)

# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def get_wide_df():
    """Load the DB and return one wide row per sample with metadata + pct cols."""
    if not os.path.exists(DB_PATH):
        return None
    conn = sqlite3.connect(DB_PATH)
    query = """
        SELECT
            s.sample_id  AS sample,
            s.project_id,
            s.sample_type,
            s.time_from_treatment_start AS time,
            sub.subject_id,
            sub.condition,
            sub.treatment,
            sub.response,
            sub.sex,
            sub.age,
            cc.b_cell, cc.cd8_t_cell, cc.cd4_t_cell, cc.nk_cell, cc.monocyte
        FROM cell_counts cc
        JOIN samples  s   ON s.sample_id   = cc.sample_id
        JOIN subjects sub ON sub.subject_id = s.subject_id
        ORDER BY s.sample_id
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    df["total_count"] = df[POPS].sum(axis=1)
    for pop in POPS:
        df[f"{pop}_pct"] = (df[pop] / df["total_count"] * 100).round(4)
    return df


def wide_to_long(df):
    """
    Fast vectorised melt: wide -> long format (1 row per sample per population).
    Uses pd.melt instead of iterrows - 100x faster.
    """
    meta_cols = ["sample", "project_id", "sample_type", "time", "subject_id",
                 "condition", "treatment", "response", "sex", "age", "total_count"]
    pct_cols = [f"{p}_pct" for p in POPS]

    # Melt count columns
    count_long = df[meta_cols + POPS].melt(
        id_vars=meta_cols, value_vars=POPS,
        var_name="population", value_name="count"
    )
    # Melt pct columns
    pct_long = df[["sample"] + pct_cols].melt(
        id_vars=["sample"], value_vars=pct_cols,
        var_name="pop_pct", value_name="percentage"
    )
    pct_long["population"] = pct_long["pop_pct"].str.replace("_pct", "", regex=False)
    pct_long = pct_long[["sample", "population", "percentage"]]

    long = count_long.merge(pct_long, on=["sample", "population"])
    long["pop_label"] = long["population"].map(POP_LABELS)
    return long


def run_stats(long_df, condition="melanoma", treatment="miraclib", sample_type="PBMC"):
    mask = (
        (long_df["condition"].str.lower() == condition.lower()) &
        (long_df["treatment"].str.lower() == treatment.lower()) &
        (long_df["sample_type"].str.upper() == sample_type.upper())
    )
    sub = long_df[mask].copy()
    results = []
    for pop in POPS:
        pdf   = sub[sub["population"] == pop]
        resp  = pdf[pdf["response"] == "yes"]["percentage"].dropna()
        nresp = pdf[pdf["response"] == "no"]["percentage"].dropna()
        if len(resp) < 2 or len(nresp) < 2:
            continue
        stat, pval = stats.mannwhitneyu(resp, nresp, alternative="two-sided")
        results.append({
            "Population":            POP_LABELS[pop],
            "N Responders":          int(len(resp)),
            "N Non-Responders":      int(len(nresp)),
            "Median Resp (%)":       round(float(resp.median()), 2),
            "Median Non-Resp (%)":   round(float(nresp.median()), 2),
            "MW Statistic":          round(float(stat), 1),
            "p-value":               round(float(pval), 6),
            "Significant (p<0.05)":  "YES" if pval < 0.05 else "No",
        })
    return pd.DataFrame(results), sub

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="Teiko Bio | Immune Cell Dashboard",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server

def stat_card(title, value, subtitle="", color=COLORS["accent"]):
    return dbc.Card(
        dbc.CardBody([
            html.P(title, className="text-muted mb-1",
                   style={"fontSize": "0.82rem", "letterSpacing": "0.05em", "textTransform": "uppercase"}),
            html.H3(value, style={"color": color, "fontWeight": "700", "marginBottom": "2px"}),
            html.P(subtitle, className="text-muted mb-0", style={"fontSize": "0.75rem"}),
        ]),
        style={"background": COLORS["card"], "border": f"1px solid {COLORS['border']}", "borderRadius": "12px"},
        className="h-100",
    )

TABLE_STYLE = dict(
    style_table={"overflowX": "auto", "borderRadius": "8px"},
    style_header={
        "backgroundColor": "#21262d", "color": COLORS["text"],
        "fontWeight": "600", "border": f"1px solid {COLORS['border']}",
        "fontSize": "0.82rem",
    },
    style_cell={
        "backgroundColor": COLORS["card"], "color": COLORS["text"],
        "border": f"1px solid {COLORS['border']}", "padding": "8px 12px",
        "fontFamily": "Inter, sans-serif", "fontSize": "0.85rem",
        "textAlign": "center",
    },
    style_data_conditional=[{"if": {"row_index": "odd"}, "backgroundColor": "#1c2128"}],
)

app.layout = dbc.Container(
    fluid=True,
    style={"backgroundColor": COLORS["bg"], "minHeight": "100vh", "fontFamily": "Inter, sans-serif"},
    children=[
        # Header
        dbc.Row([
            dbc.Col(html.Div([
                html.Span("TEIKO BIO", style={
                    "backgroundColor": "#1f6beb", "color": "#ffffff",
                    "fontWeight": "800", "fontSize": "0.75rem", "letterSpacing": "0.12em",
                    "padding": "5px 10px", "borderRadius": "4px", "marginRight": "14px",
                    "verticalAlign": "middle", "display": "inline-block"
                }),
                html.H1("Immune Cell Analytics",
                        style={"color": COLORS["text"], "fontWeight": "700",
                               "fontSize": "1.75rem", "display": "inline", "verticalAlign": "middle"}),
                html.P("Clinical Trial Analysis Dashboard - miraclib Treatment Effects on Immune Cell Populations",
                       style={"color": COLORS["muted"], "marginTop": "6px", "fontSize": "0.88rem"}),
            ], style={"paddingTop": "24px", "paddingBottom": "16px"}))
        ], style={"borderBottom": f"1px solid {COLORS['border']}", "marginBottom": "24px",
                  "paddingLeft": "20px", "paddingRight": "20px"}),

        # Tabs
        dbc.Tabs(id="tabs", active_tab="tab-overview",
                 style={"borderBottom": f"1px solid {COLORS['border']}", "paddingLeft": "20px"},
                 children=[
                     dbc.Tab(label="Overview",            tab_id="tab-overview",
                             label_style={"color": COLORS["muted"]},
                             active_label_style={"color": COLORS["accent"], "fontWeight": "600"}),
                     dbc.Tab(label="Frequency Table",     tab_id="tab-freq",
                             label_style={"color": COLORS["muted"]},
                             active_label_style={"color": COLORS["accent"], "fontWeight": "600"}),
                     dbc.Tab(label="Statistical Analysis", tab_id="tab-stats",
                             label_style={"color": COLORS["muted"]},
                             active_label_style={"color": COLORS["accent"], "fontWeight": "600"}),
                     dbc.Tab(label="Subset Analysis",     tab_id="tab-subset",
                             label_style={"color": COLORS["muted"]},
                             active_label_style={"color": COLORS["accent"], "fontWeight": "600"}),
                 ]),

        # Content area
        html.Div(id="tab-content", style={"padding": "28px 20px"}),

        # Two stores: wide + long (both pre-computed at startup)
        dcc.Store(id="store-wide"),
        dcc.Store(id="store-long"),
        dcc.Interval(id="init", interval=300, n_intervals=0, max_intervals=1),
    ]
)

# ---------------------------------------------------------------------------
# Init: pre-compute BOTH stores on page load
# ---------------------------------------------------------------------------
@app.callback(
    Output("store-wide", "data"),
    Output("store-long", "data"),
    Input("init", "n_intervals"),
)
def init_stores(_):
    try:
        df = get_wide_df()
        if df is None:
            err = {"error": "Database not found. Run: make pipeline"}
            return err, err
        long = wide_to_long(df)
        return df.to_json(orient="split"), long.to_json(orient="split")
    except Exception as e:
        err = {"error": f"Init error: {traceback.format_exc()}"}
        return err, err

# ---------------------------------------------------------------------------
# Tab renderer
# ---------------------------------------------------------------------------
@app.callback(
    Output("tab-content", "children"),
    Input("tabs", "active_tab"),
    Input("store-wide", "data"),
    Input("store-long", "data"),
)
def render_tab(tab, wide_data, long_data):
    # Guard
    for d in [wide_data, long_data]:
        if not d:
            return dbc.Spinner(color="primary")
        if isinstance(d, dict) and "error" in d:
            return dbc.Alert(d["error"], color="danger")

    try:
        df   = pd.read_json(StringIO(wide_data), orient="split")
        long = pd.read_json(StringIO(long_data), orient="split")
    except Exception as e:
        return dbc.Alert(f"Data parse error: {e}", color="danger")

    # -----------------------------------------------------------------------
    if tab == "tab-overview":
        try:
            return render_overview(df, long)
        except Exception:
            return dbc.Alert(f"Overview error:\n{traceback.format_exc()}", color="danger",
                             style={"whiteSpace": "pre"})

    elif tab == "tab-freq":
        try:
            return render_freq(df, long)
        except Exception:
            return dbc.Alert(f"Frequency error:\n{traceback.format_exc()}", color="danger",
                             style={"whiteSpace": "pre"})

    elif tab == "tab-stats":
        try:
            return render_stats(df, long)
        except Exception:
            return dbc.Alert(f"Stats error:\n{traceback.format_exc()}", color="danger",
                             style={"whiteSpace": "pre"})

    elif tab == "tab-subset":
        try:
            return render_subset(df, long)
        except Exception:
            return dbc.Alert(f"Subset error:\n{traceback.format_exc()}", color="danger",
                             style={"whiteSpace": "pre"})

    return html.Div("Unknown tab.")


# ---------------------------------------------------------------------------
# TAB 1 - Overview
# ---------------------------------------------------------------------------
def render_overview(df, long):
    n_samples  = df["sample"].nunique()
    n_subjects = df["subject_id"].nunique()
    n_projects = df["project_id"].nunique()
    n_conds    = df["condition"].nunique()

    # Compute directly from raw _pct columns (no intermediate rounding) to match SQL AVG
    avg_pcts_dict = {POP_LABELS[p]: round(float(df[f"{p}_pct"].mean()), 1) for p in POPS}
    order = [POP_LABELS[p] for p in POPS]
    bar_y = [avg_pcts_dict[lbl] for lbl in order]
    bar_colors = ["#58a6ff", "#3fb950", "#d2a8ff", "#ffa657", "#f78166"]

    bar_fig = go.Figure(go.Bar(
        x=order, y=bar_y,
        marker_color=bar_colors,
        text=[f"{v:.1f}%" for v in bar_y], textposition="outside",
    ))
    bar_fig.update_layout(
        title="Average Relative Frequency (%) per Cell Population",
        xaxis_title="Cell Population", yaxis_title="Mean %",
        yaxis=dict(range=[0, max(bar_y) * 1.3]),
        **PLOT_LAYOUT,
    )

    st = df.drop_duplicates("sample")["sample_type"].value_counts().reset_index()
    st.columns = ["sample_type", "count"]
    pie_fig = go.Figure(go.Pie(
        labels=st["sample_type"], values=st["count"], hole=0.45,
        marker_colors=["#58a6ff", "#3fb950", "#ffa657", "#d2a8ff"],
    ))
    pie_fig.update_layout(title="Sample Types Distribution", **PLOT_LAYOUT)

    cond = df.drop_duplicates("sample")["condition"].value_counts().reset_index()
    cond.columns = ["condition", "count"]
    cond_fig = go.Figure(go.Bar(
        x=cond["condition"], y=cond["count"],
        marker_color="#3fb950",
        text=cond["count"], textposition="outside",
    ))
    cond_fig.update_layout(
        title="Samples by Indication", xaxis_title="Condition", yaxis_title="Sample Count",
        yaxis=dict(range=[0, cond["count"].max() * 1.25]),
        **PLOT_LAYOUT,
    )

    return html.Div([
        dbc.Row([
            dbc.Col(stat_card("Total Samples",  f"{n_samples:,}",  "Unique biological samples"), md=3),
            dbc.Col(stat_card("Subjects",       f"{n_subjects:,}", "Unique patients",           color=COLORS["accent2"]), md=3),
            dbc.Col(stat_card("Projects",       str(n_projects),   "Clinical projects",         color="#d2a8ff"), md=3),
            dbc.Col(stat_card("Conditions",     str(n_conds),      "Distinct indications",      color="#ffa657"), md=3),
        ], className="g-3 mb-4"),
        dbc.Row([
            dbc.Col(dcc.Graph(figure=bar_fig, config={"displayModeBar": False}), md=8),
            dbc.Col(dcc.Graph(figure=pie_fig, config={"displayModeBar": False}), md=4),
        ], className="g-3 mb-4"),
        dbc.Row([
            dbc.Col(dcc.Graph(figure=cond_fig, config={"displayModeBar": False}), md=12),
        ]),
    ])


# ---------------------------------------------------------------------------
# TAB 2 - Frequency Table
# ---------------------------------------------------------------------------
def render_freq(df, long):
    avg_pcts = long.groupby("pop_label")["percentage"].mean().round(2).reset_index()
    avg_pcts.columns = ["pop_label", "mean_pct"]

    bar_fig = go.Figure(go.Bar(
        y=avg_pcts["pop_label"], x=avg_pcts["mean_pct"],
        orientation="h", marker_color=COLORS["accent"],
        text=[f"{v:.1f}%" for v in avg_pcts["mean_pct"]], textposition="outside",
    ))
    bar_fig.update_layout(
        title="Mean Relative Frequency per Cell Population (all samples)",
        xaxis_title="Mean %", yaxis_title="",
        xaxis=dict(range=[0, avg_pcts["mean_pct"].max() * 1.25]),
        **PLOT_LAYOUT,
    )

    # Show only the columns the assignment asks for
    table_df = long[["sample", "total_count", "population", "count", "percentage"]].head(500)

    tbl = dash_table.DataTable(
        data=table_df.to_dict("records"),
        columns=[{"name": c, "id": c} for c in table_df.columns],
        page_size=20,
        filter_action="native",
        sort_action="native",
        **TABLE_STYLE,
    )

    return html.Div([
        dbc.Row([dbc.Col(dcc.Graph(figure=bar_fig, config={"displayModeBar": False}))], className="mb-4"),
        html.H5("Frequency Table (first 500 rows - filterable & sortable)",
                style={"color": COLORS["text"], "marginBottom": "12px"}),
        tbl,
        html.P(f"Total rows in full table: {len(long):,}",
               style={"color": COLORS["muted"], "marginTop": "8px", "fontSize": "0.85rem"}),
    ])


# ---------------------------------------------------------------------------
# TAB 3 - Statistical Analysis
# ---------------------------------------------------------------------------
def render_stats(df, long):
    stats_df, sub = run_stats(long)

    sub = sub.copy()
    sub["Response"] = sub["response"].map({"yes": "Responder", "no": "Non-Responder"})
    color_map = {"Responder": COLORS["resp"], "Non-Responder": COLORS["nonresp"]}

    box_fig = make_subplots(
        rows=1, cols=len(POPS),
        subplot_titles=[POP_LABELS[p] for p in POPS],
        shared_yaxes=False,
    )
    shown = set()
    for i, pop in enumerate(POPS, 1):
        pop_df = sub[sub["population"] == pop]
        for grp, clr in color_map.items():
            gdf = pop_df[pop_df["Response"] == grp]
            box_fig.add_trace(
                go.Box(
                    y=gdf["percentage"], name=grp,
                    marker_color=clr, line_color=clr,
                    boxpoints="all", jitter=0.3, pointpos=0,
                    marker=dict(size=3, opacity=0.5),
                    showlegend=(grp not in shown),
                    legendgroup=grp,
                ),
                row=1, col=i
            )
            shown.add(grp)

    box_fig.update_layout(
        title="Melanoma PBMC - miraclib: Responders vs Non-Responders",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
        height=460,
        **PLOT_LAYOUT,
    )
    for i in range(1, len(POPS) + 1):
        box_fig.update_xaxes(showticklabels=False, row=1, col=i)
    box_fig.update_yaxes(title_text="Relative Frequency (%)", row=1, col=1)

    # Build style_data_conditional separately to avoid duplicate kwarg error
    stats_conditional = TABLE_STYLE["style_data_conditional"] + [
        {"if": {"filter_query": '{Significant (p<0.05)} = "YES"'},
         "backgroundColor": "#1a3a1a", "color": COLORS["accent2"], "fontWeight": "600"},
    ]
    tbl = dash_table.DataTable(
        data=stats_df.to_dict("records"),
        columns=[{"name": c, "id": c} for c in stats_df.columns],
        style_table=TABLE_STYLE["style_table"],
        style_header=TABLE_STYLE["style_header"],
        style_cell=TABLE_STYLE["style_cell"],
        style_data_conditional=stats_conditional,
    )

    return html.Div([
        dbc.Row([dbc.Col(dcc.Graph(figure=box_fig, config={"displayModeBar": False}))], className="mb-4"),
        html.H5("Mann-Whitney U Test Results", style={"color": COLORS["text"], "marginBottom": "12px"}),
        dbc.Alert(
            "Statistical method: Mann-Whitney U test (two-sided, non-parametric). "
            "No normality assumption - appropriate for small clinical cohorts. "
            "Significant populations (p < 0.05) highlighted in green.",
            color="info", className="mb-3",
            style={"fontSize": "0.85rem", "background": "#0d2a3a", "border": "none", "color": "#79c0ff"},
        ),
        tbl,
    ])


# ---------------------------------------------------------------------------
# TAB 4 - Subset Analysis
# ---------------------------------------------------------------------------
def render_subset(df, long):
    # Filter: melanoma + miraclib + PBMC + time = 0
    baseline = long[
        (long["condition"].str.lower() == "melanoma") &
        (long["treatment"].str.lower() == "miraclib") &
        (long["sample_type"].str.upper() == "PBMC") &
        (long["time"] == 0)
    ].drop_duplicates("sample").copy()

    subjects = baseline.drop_duplicates("subject_id").copy()

    # Samples per project
    spp = (
        baseline.groupby("project_id")["sample"]
        .count()
        .reset_index(name="Samples")
        .rename(columns={"project_id": "Project"})
    )

    # Responders / non-responders
    rc = (
        subjects["response"]
        .value_counts()
        .reset_index()
    )
    rc.columns = ["Response", "Subjects"]
    rc["Response"] = rc["Response"].map({"yes": "Responder", "no": "Non-Responder"}).fillna(rc["Response"])

    # Sex breakdown
    sc = (
        subjects["sex"]
        .value_counts()
        .reset_index()
    )
    sc.columns = ["Sex", "Subjects"]
    sc["Sex"] = sc["Sex"].map({"M": "Male", "F": "Female"}).fillna(sc["Sex"])

    # Avg B cells - melanoma males, responders, time=0, all treatments
    male_b_cell_mask = (
        (df["condition"].str.lower() == "melanoma") &
        (df["sex"] == "M") &
        (df["response"] == "yes") &
        (df["time"] == 0)
    )
    avg_b = df.loc[male_b_cell_mask, "b_cell"].mean()

    # Charts
    spp_fig = go.Figure(go.Bar(
        x=spp["Project"], y=spp["Samples"],
        marker_color=COLORS["accent"],
        text=spp["Samples"], textposition="outside",
    ))
    spp_fig.update_layout(
        title="Baseline Samples per Project",
        xaxis_title="Project", yaxis_title="# Samples",
        yaxis=dict(range=[0, spp["Samples"].max() * 1.3]),
        **PLOT_LAYOUT,
    )

    resp_fig = go.Figure(go.Pie(
        labels=rc["Response"], values=rc["Subjects"],
        hole=0.45, marker_colors=[COLORS["resp"], COLORS["nonresp"]],
    ))
    resp_fig.update_layout(title="Responders vs Non-Responders", **PLOT_LAYOUT)

    sex_fig = go.Figure(go.Pie(
        labels=sc["Sex"], values=sc["Subjects"],
        hole=0.45, marker_colors=[COLORS["accent2"], "#d2a8ff"],
    ))
    sex_fig.update_layout(title="Sex Breakdown", **PLOT_LAYOUT)

    def mini_table(data_df):
        return dash_table.DataTable(
            data=data_df.to_dict("records"),
            columns=[{"name": c, "id": c} for c in data_df.columns],
            **TABLE_STYLE,
        )

    return html.Div([
        dbc.Row([
            dbc.Col(stat_card("Baseline Samples",    f"{baseline['sample'].nunique():,}",
                              "melanoma + miraclib + PBMC + time=0"), md=3),
            dbc.Col(stat_card("Subjects in Subset",  str(subjects["subject_id"].nunique()),
                              "Unique patients", color=COLORS["accent2"]), md=3),
            dbc.Col(stat_card("Projects in Subset",  str(spp.shape[0]),
                              "Contributing projects", color="#d2a8ff"), md=3),
            dbc.Col(stat_card("Avg B Cells", f"{avg_b:.2f}",
                              "Melanoma males, responders, time=0", color="#ffa657"), md=3),
        ], className="g-3 mb-4"),

        dbc.Row([
            dbc.Col(dcc.Graph(figure=spp_fig,  config={"displayModeBar": False}), md=6),
            dbc.Col(dcc.Graph(figure=resp_fig, config={"displayModeBar": False}), md=3),
            dbc.Col(dcc.Graph(figure=sex_fig,  config={"displayModeBar": False}), md=3),
        ], className="g-3 mb-4"),

        dbc.Row([
            dbc.Col([
                html.H6("Samples per Project", style={"color": COLORS["text"], "marginBottom": "8px"}),
                mini_table(spp),
            ], md=4),
            dbc.Col([
                html.H6("Response Breakdown", style={"color": COLORS["text"], "marginBottom": "8px"}),
                mini_table(rc),
            ], md=4),
            dbc.Col([
                html.H6("Sex Breakdown", style={"color": COLORS["text"], "marginBottom": "8px"}),
                mini_table(sc),
            ], md=4),
        ]),

        dbc.Row([
            dbc.Col(
                dbc.Card(
                    dbc.CardBody([
                        html.P("Average B Cell Count",
                               style={"color": COLORS["muted"], "fontSize": "0.82rem",
                                      "textTransform": "uppercase", "letterSpacing": "0.05em", "marginBottom": "4px"}),
                        html.P([
                            "Melanoma males (all treatments), responders at time=0: ",
                            html.Strong(f"{avg_b:.2f}", style={"color": "#ffa657", "fontSize": "1.1rem"}),
                        ], style={"color": COLORS["text"], "marginBottom": 0}),
                    ]),
                    style={"background": COLORS["card"], "border": f"1px solid {COLORS['border']}",
                           "borderRadius": "12px", "marginTop": "16px"},
                ),
                md=12,
            ),
        ]),
    ])


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=8050)
