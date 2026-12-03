"""One local application: publisher page collection, summaries, analysis, Excel export."""

from __future__ import annotations

import json
import os
import re
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urlparse

# This app runs transformer models through PyTorch; prevent Transformers from
# probing an unrelated TensorFlow install with an incompatible protobuf runtime.
os.environ.setdefault("USE_TF", "0")

import joblib
import textstat
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from openpyxl import Workbook
from pydantic import BaseModel, Field

from news_sources import PUBLISHERS
from publisher_collector import scrape_publisher

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
MODEL_DIR = ROOT / "models"
CUSTOM_SOURCES_PATH = ROOT / "custom_publishers.json"
NEWS_DATA_PATH = ROOT / "news.json"

app = FastAPI(title="IntelliNews Local", docs_url=None, redoc_url=None)
JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = Lock()


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


def all_publishers() -> list[dict[str, str]]:
    sources = list(PUBLISHERS)
    if CUSTOM_SOURCES_PATH.exists():
        try:
            custom = json.loads(CUSTOM_SOURCES_PATH.read_text(encoding="utf-8"))
            sources.extend(custom if isinstance(custom, list) else [])
        except (OSError, json.JSONDecodeError):
            pass
    return sources


@app.get("/api/sources")
def list_sources() -> list[dict[str, str]]:
    return all_publishers()


@app.get("/api/news")
def list_news() -> dict[str, Any]:
    """Return the static demonstration news dataset to API clients."""
    try:
        data = json.loads(NEWS_DATA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="Could not read news.json.") from exc
    if not isinstance(data, dict) or not isinstance(data.get("news"), list):
        raise HTTPException(status_code=500, detail="news.json must contain a news list.")
    return data


class AddPublisherRequest(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    country: str = Field(default="", max_length=80)
    region: str = Field(default="", max_length=80)
    category: str = Field(default="News", max_length=50)
    url: str = Field(min_length=10, max_length=500)


@app.post("/api/sources")
def add_source(request: AddPublisherRequest) -> dict[str, str]:
    url = request.url.strip()
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or "." not in parsed.hostname or parsed.username or parsed.password:
        raise HTTPException(status_code=400, detail="Enter a public HTTPS publisher section URL.")
    sources = all_publishers()
    if any(source["url"].rstrip("/") == url.rstrip("/") for source in sources):
        raise HTTPException(status_code=409, detail="That section URL is already in the list.")
    source = {
        "id": "custom-" + uuid.uuid4().hex[:10],
        "name": request.name.strip(),
        "country": request.country.strip(),
        "region": request.region.strip(),
        "category": request.category.strip() or "News",
        "url": url,
    }
    custom = [item for item in sources if item["id"].startswith("custom-")]
    custom.append(source)
    CUSTOM_SOURCES_PATH.write_text(json.dumps(custom, ensure_ascii=False, indent=2), encoding="utf-8")
    return source


_summary_pipeline: Any = None
_summary_lock = Lock()
_bias_components: tuple[Any, Any, Any] | None = None
_bias_lock = Lock()


def summarize_locally(text: str) -> str:
    global _summary_pipeline
    with _summary_lock:
        if _summary_pipeline is None:
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
            from transformers import pipeline

            _summary_pipeline = pipeline(
                "summarization", model="google-t5/t5-small", tokenizer="google-t5/t5-small"
            )
    result = _summary_pipeline(
        "summarize: " + text[:8000], max_length=120, min_length=25,
        do_sample=False, truncation=True,
    )
    return result[0]["summary_text"].strip()


def predict_bias(text: str) -> dict[str, Any] | None:
    global _bias_components
    try:
        with _bias_lock:
            if _bias_components is None:
                _bias_components = (
                    joblib.load(MODEL_DIR / "bias_tfidf.pkl"),
                    joblib.load(MODEL_DIR / "bias_feature_selector.pkl"),
                    joblib.load(MODEL_DIR / "bias_model.pkl"),
                )
        vectorizer, selector, classifier = _bias_components
        features = selector.transform(vectorizer.transform([text]))
        probabilities = classifier.predict_proba(features)[0]
        return {
            "label": str(classifier.predict(features)[0]),
            "confidence": round(float(max(probabilities)), 3),
        }
    except Exception:
        return None


def wording_cues(text: str) -> list[str]:
    patterns = {
        "Loaded or emotional wording": r"\b(shocking|disastrous|outrageous|heroic|evil|catastrophic)\b",
        "Uncertainty or attribution wording": r"\b(allegedly|reportedly|may|might|could|possibly|according to)\b",
        "Opinion cue": r"\b(I think|I believe|in my opinion|argues?|claims?)\b",
    }
    return [label for label, pattern in patterns.items() if re.search(pattern, text, re.I)]


def run_collection(job_id: str, sources: list[dict], target_date: str, limit: int) -> None:
    with JOBS_LOCK:
        JOBS[job_id]["state"] = "running"
        JOBS[job_id]["message"] = f"Checking {len(sources)} publisher sections…"
    outcomes = []
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(scrape_publisher, source, target_date, limit): source for source in sources}
            for future in as_completed(futures):
                source = futures[future]
                try:
                    outcomes.append(future.result())
                except Exception as exc:
                    outcomes.append({"publisher": source["name"], "items": [], "status": type(exc).__name__})
                with JOBS_LOCK:
                    JOBS[job_id]["message"] = f"Finished {len(outcomes)} of {len(sources)} publisher sections…"

        articles = []
        for outcome in outcomes:
            for article in outcome["items"]:
                try:
                    summary = summarize_locally(article["text"])
                except Exception as exc:
                    summary = f"Local summary unavailable ({type(exc).__name__})."
                bias = predict_bias(summary) if not summary.startswith("Local summary unavailable") else None
                articles.append({
                    "publisher": article["publisher"],
                    "country": article["country"],
                    "region": article["region"],
                    "category": article["category"],
                    "title": article["title"],
                    "date": article["date"],
                    "url": article["url"],
                    "summary": summary,
                    "bias": bias,
                    "wording_cues": wording_cues(summary),
                })
        articles.sort(key=lambda item: (item["publisher"].lower(), item["title"].lower()))
        with JOBS_LOCK:
            JOBS[job_id].update({
                "state": "complete",
                "message": f"Collected {len(articles)} stories for {target_date}.",
                "items": articles,
                "sources": [{"publisher": item["publisher"], "status": item["status"]} for item in outcomes],
                "target_date": target_date,
            })
    except Exception as exc:
        with JOBS_LOCK:
            JOBS[job_id].update({"state": "error", "message": f"Collection stopped ({type(exc).__name__})."})


class CollectRequest(BaseModel):
    source_ids: list[str] = Field(min_length=1, max_length=100)
    target_date: date
    limit_per_publisher: int = Field(default=5, ge=1, le=20)


@app.post("/api/collect", status_code=202)
def collect_news(request: CollectRequest, background_tasks: BackgroundTasks) -> dict[str, str]:
    sources = {source["id"]: source for source in all_publishers()}
    if any(source_id not in sources for source_id in request.source_ids):
        raise HTTPException(status_code=400, detail="One or more publishers are not in the source list.")
    selected = [sources[source_id] for source_id in dict.fromkeys(request.source_ids)]
    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {"state": "queued", "message": "Waiting to start…", "items": [], "sources": []}
    background_tasks.add_task(run_collection, job_id, selected, request.target_date.isoformat(), request.limit_per_publisher)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Collection job not found.")
        return dict(job)


@app.get("/api/export/{job_id}")
def export_excel(job_id: str) -> StreamingResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None or job.get("state") != "complete":
            raise HTTPException(status_code=409, detail="Wait for the collection to finish before exporting.")
        articles = list(job["items"])
        target_date = job["target_date"]
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "News summaries"
    sheet.append(["Publisher", "Headline", "Published date", "Country", "Region", "Category", "Summary", "Article URL"])
    def safe_cell(value: Any) -> Any:
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
            return "'" + value
        return value

    for article in articles:
        sheet.append([
            safe_cell(article["publisher"]), safe_cell(article["title"]), safe_cell(article["date"]),
            safe_cell(article["country"]), safe_cell(article["region"]), safe_cell(article["category"]),
            safe_cell(article["summary"]), safe_cell(article["url"]),
        ])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for column, width in {"A": 24, "B": 58, "C": 16, "D": 22, "E": 18, "F": 20, "G": 80, "H": 58}.items():
        sheet.column_dimensions[column].width = width
    output = BytesIO()
    workbook.save(output)
    output.seek(0)
    return StreamingResponse(
        output,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="intellinews-{target_date}.xlsx"'},
    )


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=30, max_length=15000)


@app.post("/api/analyze")
def analyze_text(request: AnalyzeRequest) -> dict[str, Any]:
    text = request.text.strip()
    try:
        summary = summarize_locally(text)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Local summarizer unavailable ({type(exc).__name__}).") from exc
    try:
        grade = round(float(textstat.flesch_kincaid_grade(text)), 1)
    except Exception:
        grade = None
    return {
        "summary": summary,
        "bias": predict_bias(summary),
        "wording_cues": wording_cues(summary),
        "readability_grade": grade,
        "word_count": len(text.split()),
    }
