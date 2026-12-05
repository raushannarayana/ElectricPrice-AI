"""PDF + CSV report generation (reportlab + matplotlib). Contains only values computed by the platform."""
from __future__ import annotations

import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402
from sqlalchemy import select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from ..config import get_settings  # noqa: E402
from ..errors import AppError  # noqa: E402
from ..orm import AnomalyEvent, Dataset, ModelVersion, Report  # noqa: E402
from . import anomaly, explain, forecasting, ingestion  # noqa: E402

ACCENT = "#0ea5a4"


def _fig_png(fig) -> io.BytesIO:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    b.seek(0)
    return b


def _fmt(v, d=2):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:,.{d}f}"


def _table(data, widths=None, header=True):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), 7.5), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    t.setStyle(TableStyle(st))
    return t


def generate(db: Session, dataset_id: int, task: str, horizon: int, model_id: int | None = None, title: str | None = None,
             include_anomalies: bool = True, include_shap: bool = True) -> Report:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise AppError("Dataset not found", 404, "not_found")
    fc = forecasting.make_forecast(db, dataset_id, task, horizon, model_id=model_id)
    mv = db.get(ModelVersion, fc["model"]["id"])
    siblings = db.scalars(select(ModelVersion).where(ModelVersion.job_id == mv.job_id, ModelVersion.task == mv.task)).all() if mv.job_id else [mv]
    s = get_settings()
    title = title or f"{'Price' if task == 'price' else 'Demand'} forecast - {horizon}h - {ds.name}"
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    base = f"report_{dataset_id}_{task}_{horizon}h_{stamp}"
    pdf_path, csv_path = s.report_dir / f"{base}.pdf", s.report_dir / f"{base}.csv"

    # ---- CSV
    tm = mv.metrics.get("test", {})
    csv = pd.DataFrame(fc["points"]).rename(columns={"ts": "timestamp_utc", "yhat": "forecast", "lo": "lower", "hi": "upper"}).drop(columns=["actual"])
    csv.insert(0, "dataset", ds.name)
    csv["data_label"] = "DEMO_SYNTHETIC" if ds.is_demo else ds.source
    csv["task"], csv["unit"], csv["horizon_hours"], csv["model_version"], csv["algorithm"] = task, fc["unit"], horizon, mv.version, mv.algorithm
    csv["interval_level"], csv["holdout_mae"], csv["holdout_rmse"] = fc["interval_level"], tm.get("mae"), tm.get("rmse")
    csv["holdout_smape"], csv["holdout_r2"], csv["confidence"] = tm.get("smape"), tm.get("r2"), fc["confidence"]["level"]
    csv.to_csv(csv_path, index=False)

    # ---- PDF
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=colors.HexColor("#0f172a"), fontSize=20)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor(ACCENT), fontSize=13, spaceBefore=10)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=8.5, leading=11)
    warn = ParagraphStyle("w", parent=body, textColor=colors.HexColor("#b91c1c"), fontName="Helvetica-Bold")
    story = [Paragraph("ElectricPrice AI", ParagraphStyle("brand", parent=body, textColor=colors.HexColor(ACCENT), fontName="Helvetica-Bold")),
             Paragraph(title, h1)]
    if ds.is_demo:
        story.append(Paragraph("DEMO DATA - this report is built from SYNTHETIC data and says nothing about any real market.", warn))
    meta = [["Dataset", f"{ds.name} (#{ds.id})"], ["Market", ds.market_id], ["Data range (UTC)", f"{ds.start_ts:%Y-%m-%d %H:%M} - {ds.end_ts:%Y-%m-%d %H:%M}"],
            ["Forecast horizon", f"{horizon} h ({task})"], ["Forecast origin (UTC)", fc["origin"]], ["Model version", f"{mv.version} ({mv.algorithm})"],
            ["Model trained until", f"{mv.trained_until:%Y-%m-%d %H:%M}" if mv.trained_until else "-"],
            ["Prediction interval", f"{fc['interval_level']:.0%} (empirical residual quantiles from validation folds)"],
            ["Confidence indicator", fc["confidence"]["level"].upper()], ["Generated (UTC)", f"{datetime.utcnow():%Y-%m-%d %H:%M}"]]
    story += [Spacer(1, 6), _table(meta, [4.2 * cm, 12.5 * cm], header=False), Paragraph("Forecast", h2)]
    pts = pd.DataFrame(fc["points"])
    pts["ts"] = pd.to_datetime(pts["ts"])
    hist = pd.DataFrame(fc["history"])
    fig, ax = plt.subplots(figsize=(8, 3.2))
    if len(hist):
        hist["ts"] = pd.to_datetime(hist["ts"])
        ax.plot(hist["ts"].iloc[-72:], hist["value"].iloc[-72:], color="#64748b", lw=1.2, label="History")
    ax.fill_between(pts["ts"], pts["lo"], pts["hi"], color=ACCENT, alpha=0.2, label=f"{fc['interval_level']:.0%} interval")
    ax.plot(pts["ts"], pts["yhat"], color=ACCENT, lw=1.8, label="Forecast")
    ax.set_ylabel(fc["unit"])
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    story.append(Image(_fig_png(fig), width=17 * cm, height=6.8 * cm))
    y = pts["yhat"]
    story.append(Paragraph(f"Mean forecast {_fmt(y.mean())} {fc['unit']}; peak {_fmt(y.max())} at {pts.loc[y.idxmax(), 'ts']:%Y-%m-%d %H:%M} UTC; "
                           f"minimum {_fmt(y.min())} at {pts.loc[y.idxmin(), 'ts']:%Y-%m-%d %H:%M} UTC.", body))
    step = max(1, len(pts) // 24)
    rows = [["Timestamp (UTC)", "Forecast", "Lower", "Upper"]] + [[f"{r.ts:%Y-%m-%d %H:%M}", _fmt(r.yhat), _fmt(r.lo), _fmt(r.hi)] for r in pts.iloc[::step].itertuples()]
    story += [Spacer(1, 4), _table(rows, [5 * cm, 3.5 * cm, 3.5 * cm, 3.5 * cm])]
    for w in fc["warnings"]:
        story.append(Paragraph(f"Note: {w}", body))
    story.append(Paragraph("Confidence reasoning: " + " ".join(fc["confidence"]["reasons"]), body))

    story += [PageBreak(), Paragraph("Model evaluation (chronological hold-out + time-series CV)", h2)]
    hdr = ["Model", "CV MAE", "Test MAE", "Test RMSE", "Sym. MAPE %", "MAPE %", "R2", "Skill vs naive (test)", "Interval cov."]
    rows = [hdr]
    for m in sorted(siblings, key=lambda m: m.metrics.get("cv", {}).get("mae_mean", 9e9)):
        t = m.metrics.get("test", {})
        rows.append([f"{m.algorithm}{' *' if m.is_best else ''}", _fmt((m.metrics.get("cv") or {}).get("mae_mean")), _fmt(t.get("mae")), _fmt(t.get("rmse")),
                     _fmt(t.get("smape")), _fmt(t.get("mape")), _fmt(t.get("r2"), 3), _fmt(m.metrics.get("skill_test"), 2),
                     _fmt((m.interval or {}).get("test_coverage"), 2)])
    for k, v in (mv.metrics.get("baselines") or {}).items():
        if isinstance(v, dict) and "test" in v:
            rows.append([f"base: {k.replace('seasonal_naive', 's-naive')}", _fmt(v["cv"].get("mae")), _fmt(v["test"].get("mae")), _fmt(v["test"].get("rmse")), _fmt(v["test"].get("smape")),
                         _fmt(v["test"].get("mape")), _fmt(v["test"].get("r2"), 3), "-", "-"])
    story += [_table(rows, [4.4 * cm, 1.6 * cm, 1.7 * cm, 1.8 * cm, 1.8 * cm, 1.4 * cm, 1.3 * cm, 2.2 * cm, 1.7 * cm]),
              Paragraph("* = selected on cross-validated MAE (never on test). MAPE '-' means it is mathematically undefined/misleading for this data "
                        "(zero or negative values). Skill = 1 - MAE/MAE of the best naive baseline. Hold-out accuracy is the honest estimate; "
                        "the production model is refit on all data.", body)]
    hold = (mv.diagnostics or {}).get("holdout_series")
    if hold:
        fig, ax = plt.subplots(figsize=(8, 2.8))
        ts = pd.to_datetime(hold["ts"])
        ax.plot(ts, hold["actual"], color="#64748b", lw=0.9, label="Actual")
        ax.plot(ts, hold["pred"], color=ACCENT, lw=0.9, label="Predicted")
        ax.legend(fontsize=7)
        ax.set_title("Hold-out: actual vs predicted (last 1000 h)", fontsize=9)
        ax.grid(alpha=0.25)
        fig.autofmt_xdate()
        story.append(Image(_fig_png(fig), width=17 * cm, height=6 * cm))
        r = mv.diagnostics["residual"]
        fig, ax = plt.subplots(figsize=(4.2, 2.4))
        e = r["hist_edges"]
        ax.bar(e[:-1], r["hist_counts"], width=np.diff(e), align="edge", color=ACCENT)
        ax.set_title("Hold-out residuals", fontsize=8)
        story.append(Image(_fig_png(fig), width=8 * cm, height=4.6 * cm))
        story.append(Paragraph(f"Residual mean {_fmt(r['mean'])}, std {_fmt(r['std'])}, skew {_fmt(r['skew'])}, Durbin-Watson {_fmt(r['durbin_watson'])}.", body))

    if include_anomalies and "price" in ds.columns:
        story += [Paragraph("Anomaly summary (last 90 days, retrospective)", h2)]
        try:
            df = ingestion.load_dataset_df(db, dataset_id)
            res = anomaly.detect(df[df.index > df.index.max() - pd.Timedelta(days=90)], 0.01, 4.0)
            sm = res["summary"]
            story.append(Paragraph(f"{sm['n_hours_flagged']} hours flagged in {sm['n_episodes']} episodes ({sm['pct_hours']:.2f}% of hours). By kind: {sm['by_kind']}.", body))
            rows = [["Peak (UTC)", "Kind", "Hours", "Value", "Expected", "Severity"]] + [
                [e["peak_ts"][:16].replace("T", " "), e["kind"], e["hours"], _fmt(e["peak_value"]), _fmt(e["peak_expected"]), e["severity"]] for e in res["episodes"][:10]]
            story.append(_table(rows))
        except Exception as e:  # noqa: BLE001
            story.append(Paragraph(f"Anomaly summary unavailable: {e}", body))

    if include_shap:
        story += [Paragraph("Explainability (SHAP)", h2)]
        try:
            g = explain.global_importance(db, mv, 300)
            fig, ax = plt.subplots(figsize=(6.5, 3.6))
            top = g["features"][:12][::-1]
            ax.barh([f["feature"] for f in top], [f["mean_abs_shap"] for f in top], color=ACCENT)
            ax.set_xlabel("mean |SHAP|")
            ax.tick_params(labelsize=7)
            story += [Image(_fig_png(fig), width=13 * cm, height=7.2 * cm), Paragraph(g["summary"], body)]
        except Exception as e:  # noqa: BLE001
            story.append(Paragraph(f"SHAP summary unavailable for this model: {getattr(e, 'message', e)}", body))
    story += [Paragraph("Limitations", h2), Paragraph(
        "Models are statistical and learn historical associations. Target-time weather/load/generation inputs must be forecasts in production; "
        "when unavailable the platform substitutes seasonal averages and says so. Performance can degrade under regime changes (fuel prices, "
        "market rules). Not financial advice.", body)]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(1.5 * cm, 1 * cm, f"ElectricPrice AI - {mv.version}" + (" - DEMO SYNTHETIC DATA" if ds.is_demo else ""))
        canvas.drawRightString(A4[0] - 1.5 * cm, 1 * cm, f"Page {doc.page}")
        canvas.restoreState()

    SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.5 * cm, bottomMargin=1.6 * cm,
                      title=title, author="ElectricPrice AI").build(story, onFirstPage=footer, onLaterPages=footer)
    rep = Report(dataset_id=dataset_id, model_version_id=mv.id, title=title, task=task, horizon=horizon, pdf_path=str(pdf_path),
                 csv_path=str(csv_path), summary={"model": mv.version, "confidence": fc["confidence"]["level"], "origin": fc["origin"],
                                                  "is_demo": ds.is_demo, "mean_forecast": float(y.mean())})
    db.add(rep)
    db.commit()
    return rep
