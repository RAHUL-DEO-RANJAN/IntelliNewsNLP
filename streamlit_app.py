"""Streamlit news reader with on-demand NLP, audio, alert, and offline tools."""

from __future__ import annotations

import html
import json
import os
import re
import tempfile
import threading
import time
import zipfile
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from openpyxl import Workbook

from app import summarize_locally
from news_features import (
    answer_from_corpus,
    answer_question,
    article_entities_and_tags,
    classify_topics,
    compare_claim_to_corpus,
    detect_trends,
    duplicate_pairs,
    extract_claims,
    grammar_review,
    moderate_comment,
    named_entities,
    recommendations,
    scorecard_metrics,
    sentiment,
    speech_audio,
    style_checks,
    transcribe_audio,
)

ROOT = Path(__file__).resolve().parent
API_URL = "http://127.0.0.1:8765/api/news"
PREFERENCES_PATH = ROOT / "user_preferences.json"
COMMENTS_PATH = ROOT / "comments.json"

st.set_page_config(page_title="IntelliNews Local", page_icon="📰", layout="wide")


st.markdown(
    """<style>
    .stApp, .stApp p, .stApp label, .stApp input, .stApp textarea,
    .stApp button, .stApp [data-testid="stMarkdownContainer"] {
        font-family: "Segoe UI", sans-serif;
        font-size: 14px;
    }
    .stApp h1, [data-testid="stMarkdownContainer"] h1 { font-size: 22px !important; }
    .stApp h2, [data-testid="stMarkdownContainer"] h2 { font-size: 18px !important; }
    .stApp h3, [data-testid="stMarkdownContainer"] h3 { font-size: 16px !important; }
    .stApp [data-testid="stCaptionContainer"] { font-size: 12px !important; }
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Starting the local news API…")
def start_news_api() -> bool:
    try:
        response = requests.get(API_URL, timeout=1)
        response.raise_for_status()
        return True
    except requests.RequestException:
        pass
    import uvicorn

    server = uvicorn.Server(uvicorn.Config("app:app", host="127.0.0.1", port=8765, log_level="error"))
    thread = threading.Thread(target=server.run, name="intellinews-api", daemon=True)
    thread.start()
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        if not thread.is_alive():
            raise RuntimeError("The local API could not start on port 8765.")
        try:
            requests.get(API_URL, timeout=1).raise_for_status()
            return True
        except requests.RequestException:
            time.sleep(0.2)
    raise RuntimeError("The local API did not respond on port 8765.")


def fetch_news() -> dict:
    response = requests.get(API_URL, timeout=5)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("news"), list):
        raise ValueError("The news API returned an unexpected response.")
    return payload


def load_json(path: Path, fallback):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return fallback


def save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def make_excel(items: list[dict], summaries: dict[str, str]) -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "News"
    sheet.append(["Publisher", "Headline", "Published date", "Country", "Region", "Category", "Article text", "Summary", "Article URL"])

    def safe_cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
            return "'" + value
        return value

    for item in items:
        sheet.append([safe_cell(item.get(k, "")) for k in ("publisher", "title", "date", "country", "region", "category", "text")] + [safe_cell(summaries.get(str(item.get("id")), "")), safe_cell(item.get("url", ""))])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for column, width in {"A": 24, "B": 58, "C": 16, "D": 18, "E": 18, "F": 20, "G": 80, "H": 60, "I": 48}.items():
        sheet.column_dimensions[column].width = width
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


def make_offline_bundle(items: list[dict], summaries: dict[str, str]) -> bytes:
    archive = BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        cards = []
        for item in items:
            title = html.escape(str(item.get("title", "")))
            body = html.escape(str(item.get("text", ""))).replace("\n", "<br>")
            summary = html.escape(summaries.get(str(item.get("id")), ""))
            url = html.escape(str(item.get("url", "")), quote=True)
            cards.append(f"<article><small>{html.escape(str(item.get('publisher', '')))} · {html.escape(str(item.get('date', '')))}</small><h2>{title}</h2><p>{body}</p>{f'<h3>Summary</h3><p>{summary}</p>' if summary else ''}<a href='{url}'>Original story</a></article>")
        page = "<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>Offline news</title><style>body{font:16px/1.6 system-ui;max-width:900px;margin:2rem auto;padding:0 1rem;color:#202820}article{border:1px solid #ddd;border-radius:12px;padding:1rem;margin:1rem 0}small{color:#58665e}a{color:#17633d}</style><h1>Offline news reading pack</h1>" + "".join(cards)
        bundle.writestr("index.html", page)
    return archive.getvalue()


def insight_figure(metrics: dict):
    """One slim scorecard: four simple bars a non-technical reader can scan."""
    grade = metrics.get("grade")
    rows = [
        ("Word tone", f"{metrics['tone_label']} · +{metrics['positive_words']} / −{metrics['negative_words']}", float(metrics["tone_balance"]), "#6366f1"),
        ("Loaded words", f"{metrics['loaded_words']} · {metrics['loaded_rate']:.1%}", min(float(metrics["loaded_rate"]) * 20, 1.0), "#f59e0b"),
        ("Reading grade", f"{grade if grade is not None else 'n/a'} (lower = easier)", (float(grade) / 18.0) if grade is not None else 0.0, "#10b981"),
        ("Sentence length", f"{metrics['avg_words']} words avg", min(float(metrics["avg_words"]) / 40.0, 1.0), "#ec4899"),
    ]
    fig, ax = plt.subplots(figsize=(3.0, 0.85), dpi=100)
    positions = np.arange(len(rows))[::-1]
    for position, (name, detail, value, color) in zip(positions, rows):
        ax.barh(position, value, color=color, height=0.55, zorder=3)
        ax.text(1.03, position, detail, va="center", fontsize=6, color="#374151")
    ax.set_yticks(positions)
    ax.set_yticklabels([row[0] for row in rows], fontsize=6)
    ax.set_xlim(0, 1.42)
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout(pad=0.4)
    return fig


def generate_digest(items: list[dict], topics: list[str]) -> tuple[str, list[dict]]:
    matching = [item for item in items if not topics or item.get("category") in topics]
    lines = ["IntelliNews topic digest", ""]
    lines.extend(f"• {item.get('title')} — {item.get('publisher')} ({item.get('date')})\n  {item.get('url')}" for item in matching)
    return "\n".join(lines), matching


st.title("📰 IntelliNews")
st.caption("News reading and NLP tools. Models run only when you request a feature.")

try:
    start_news_api()
    payload = fetch_news()
except (requests.RequestException, RuntimeError, ValueError) as exc:
    st.error(f"Could not load the local news API: {exc}")
    st.stop()

items = payload["news"]
if payload.get("sample_data"):
    st.info(payload.get("notice", "Sample dataset."))

preferences = load_json(PREFERENCES_PATH, {"topics": [], "saved_ids": [], "read_ids": []})
comments = load_json(COMMENTS_PATH, {})
summaries = st.session_state.get("summaries", {})
categories = sorted({str(item.get("category", "Other")) for item in items})
article_by_id = {str(item.get("id")): item for item in items}
article_ids = list(article_by_id)

feed_tab, analysis_tab, audio_tab, trends_tab, alerts_tab, library_tab = st.tabs(
    ["News", "NLP tools", "Listen & transcribe", "Trends", "Alerts", "Offline & share"]
)

with feed_tab:
    search = st.text_input("Search headlines and article text")
    category_filter = st.multiselect("Categories", categories)
    visible = [item for item in items if (not category_filter or item.get("category") in category_filter) and search.casefold() in f"{item.get('title', '')} {item.get('text', '')}".casefold()]
    st.subheader(f"{len(visible)} stories")
    interest_choices = st.multiselect("Topics you want to follow", categories, default=[c for c in preferences.get("topics", []) if c in categories])
    if st.button("Save interests"):
        preferences["topics"] = interest_choices
        save_json(PREFERENCES_PATH, preferences)
        st.success("Interests saved on this computer.")
    if st.button("Refresh recommendations"):
        try:
            read_categories = [article_by_id[sid].get("category", "") for sid in preferences.get("read_ids", []) if sid in article_by_id]
            reader_profile = list(dict.fromkeys(interest_choices + read_categories))
            recs = recommendations(items, reader_profile)
            st.session_state["recommendation_ids"] = [str(item["id"]) for item in recs]
        except Exception as exc:
            st.warning(f"Recommendations unavailable: {type(exc).__name__}")
    rec_ids = st.session_state.get("recommendation_ids", [])
    if rec_ids:
        with st.expander("For you", expanded=True):
            for rid in rec_ids[:5]:
                rec = article_by_id.get(rid)
                if rec:
                    st.write(f"[{rec['title']}]({rec.get('url', '')}) · {rec.get('category', '')}")
    scorecards = st.session_state.setdefault("scorecards_v2", {})
    for item in visible:
        iid = str(item.get("id"))
        if not scorecards.get(iid):
            scorecards[iid] = scorecard_metrics(f"{item.get('title', '')}. {item.get('text', '')}")
    for item in visible:
        iid = str(item.get("id"))
        with st.container(border=True):
            st.caption(f"{item.get('publisher', '')} · {item.get('country', '')} · {item.get('date', '')} · {item.get('category', '')}")
            st.markdown(f"### [{item.get('title', 'Untitled')}]({item.get('url', '#')})")
            if item.get("image_path"):
                media_path = (ROOT / item["image_path"]).resolve()
                if ROOT.resolve() in media_path.parents and media_path.is_file():
                    st.image(str(media_path), use_container_width=True)
            if item.get("image_url"):
                st.image(item["image_url"], use_container_width=True)
            if item.get("gallery"):
                st.image(item["gallery"], use_container_width=True)
            st.write(item.get("text", ""))
            if item.get("chart_data"):
                st.line_chart(item["chart_data"], x="label", y="value")
            if item.get("video_url"):
                st.video(item["video_url"])
            if item.get("live_updates"):
                with st.expander("Live updates"):
                    for update in item["live_updates"]:
                        st.write(update)
            if summaries.get(iid):
                st.markdown("**Summary**")
                st.write(summaries[iid])
            insight = scorecards.get(iid)
            if insight:
                figure = insight_figure(insight)
                st.pyplot(figure, use_container_width=False)
                plt.close(figure)
                st.caption(f"{insight['word_count']} words · grade {insight['grade'] if insight['grade'] is not None else 'n/a'} · quick word-list indicators")
            col_a, col_b = st.columns([1, 5])
            with col_a:
                if st.button("Save", key=f"save_{iid}"):
                    saved = set(preferences.get("saved_ids", []))
                    saved.add(iid)
                    preferences["saved_ids"] = sorted(saved)
                    read = set(preferences.get("read_ids", []))
                    read.add(iid)
                    preferences["read_ids"] = sorted(read)
                    save_json(PREFERENCES_PATH, preferences)
                    st.toast("Saved to your reading list")
            with col_b:
                st.link_button("Open original / share", item.get("url", "#"))

with analysis_tab:
    chosen_id = st.selectbox("Article", article_ids, format_func=lambda value: article_by_id[value].get("title", value), key="analysis_article")
    chosen = article_by_id[chosen_id]
    article_text = f"{chosen.get('title', '')}. {chosen.get('text', '')}"
    sentiment_target = st.text_input("Sentiment target (brand, person, or event)")
    if st.button("Analyze sentiment"):
        try:
            result = sentiment(article_text, sentiment_target)
            st.metric(result["label"].title(), f"{result['score']:.0%} confidence")
            if sentiment_target and not result["target_context_found"]:
                st.caption("The target was not named directly; this score uses the whole story.")
        except Exception as exc:
            st.error(f"Sentiment model unavailable: {type(exc).__name__}. Install the optional NLP packages or check internet access for the first model download.")

    with st.expander("People, places, organizations, categories and tags"):
        if st.button("Extract entities and tags"):
            try:
                result = article_entities_and_tags(article_text, categories)
                st.session_state["entity_tags"] = result
            except Exception as exc:
                st.error(f"NER/tag models unavailable: {type(exc).__name__}.")
        result = st.session_state.get("entity_tags")
        if result:
            st.write("**Named entities**")
            for entity in result["entities"]:
                st.markdown(f"- [{entity['text']}]({entity['lookup']}) · {entity['type']} ({entity['score']:.0%})")
            st.write("**Suggested categories**")
            st.dataframe(result["tags"], use_container_width=True, hide_index=True)
            st.write("**Suggested keywords**")
            st.write(", ".join(result["keywords"]))

    with st.expander("Claims, evidence and fact-checking"):
        claims = extract_claims(article_text)
        if claims:
            st.write("Potential factual claims")
            for claim in claims:
                st.write(f"• {claim}")
        claim_text = st.text_area("Claim to compare with this news collection", value=claims[0] if claims else "", key="claim_text")
        if st.button("Find supporting or contradicting coverage") and claim_text.strip():
            try:
                results = compare_claim_to_corpus(claim_text, [item for item in items if str(item.get("id")) != chosen_id])
                st.caption("NLI compares the claim with the available demo corpus; it does not establish real-world truth.")
                for match in results:
                    st.write(f"**{match['relation']}** · NLI {match['confidence']:.0%} · retrieval {match['similarity']:.2f}")
                    st.write(f"[{match['article']['title']}]({match['article'].get('url', '')})")
            except Exception as exc:
                st.error(f"Evidence comparison unavailable: {type(exc).__name__}.")

    with st.expander("Grammar and house style"):
        if st.button("Review grammar"):
            try:
                st.session_state["grammar_results"] = grammar_review(article_text)
            except Exception as exc:
                st.error(f"Grammar review unavailable: {type(exc).__name__}. Install Java and the optional feature requirements.")
        for issue in st.session_state.get("grammar_results", []):
            st.write(f"**{issue['message']}** — {issue['suggestions']}  \n{issue['context']}")
        st.write("**Style checks**")
        for note in style_checks(article_text):
            st.write(f"• {note}")

    with st.expander("Search and ask the news collection"):
        query = st.text_input("Search by meaning", key="semantic_query")
        if st.button("Search stories") and query.strip():
            try:
                matches, engine = answer_from_corpus(query, items)
                st.caption(f"Search method: {matches[0]['engine'] if matches else engine}")
                for result in matches:
                    st.write(f"{result['score']:.2f} · {result['sentence']}")
                    st.caption(result["article"].get("title", ""))
            except Exception as exc:
                st.error(f"Search unavailable: {type(exc).__name__}.")
        question = st.text_input("Ask a question about these stories", key="news_question")
        if st.button("Ask") and question.strip():
            try:
                evidence = answer_from_corpus(question, items)[:3]
                context = " ".join(result["sentence"] for result in evidence)
                answer = answer_question(question, context)
                st.write(answer["answer"] or "No answer found in the available stories.")
                for result in evidence:
                    st.caption(f"Evidence: {result['article'].get('title', '')}")
            except Exception as exc:
                st.error(f"Q&A model unavailable: {type(exc).__name__}.")

    with st.expander("Duplicate and near-duplicate stories"):
        if st.button("Compare all stories"):
            try:
                pairs = duplicate_pairs(items)
                st.session_state["duplicate_pairs"] = pairs
            except Exception as exc:
                st.error(f"Duplicate comparison unavailable: {type(exc).__name__}.")
        pairs = st.session_state.get("duplicate_pairs", [])
        if pairs:
            for pair in pairs:
                st.write(f"{pair['score']:.0%} similar: **{pair['left']['title']}** ↔ **{pair['right']['title']}**")
        elif "duplicate_pairs" in st.session_state:
            st.write("No near-duplicates found in this collection.")

    with st.expander("Reader comments and moderation"):
        current_comments = comments.get(chosen_id, [])
        comment_text = st.text_area("Add a comment", key=f"comment_{chosen_id}", max_chars=2000)
        if st.button("Post comment", key=f"post_{chosen_id}"):
            normalized = comment_text.strip()
            spam = normalized.casefold() in {c.get("text", "").casefold() for c in current_comments}
            spam = spam or len([part for part in normalized.split() if "http" in part.lower()]) >= 3
            if not normalized:
                st.warning("Write a comment first.")
            elif spam:
                st.error("Comment filtered as duplicate or spam.")
            else:
                try:
                    decision = moderate_comment(normalized)
                    if decision["flagged"]:
                        st.error("Comment filtered by toxicity moderation.")
                    else:
                        current_comments.append({"text": normalized, "moderation": "approved"})
                        comments[chosen_id] = current_comments
                        save_json(COMMENTS_PATH, comments)
                        st.success("Comment posted.")
                except Exception as exc:
                    st.error(f"Moderation model unavailable; comment was not posted: {type(exc).__name__}.")
        for comment in current_comments:
            st.write(comment.get("text", ""))

with audio_tab:
    audio_id = st.selectbox("Article to read or transcribe", article_ids, format_func=lambda value: article_by_id[value].get("title", value), key="audio_article")
    audio_item = article_by_id[audio_id]
    audio_text = f"{audio_item.get('title', '')}. {summaries.get(audio_id) or audio_item.get('text', '')}"
    st.write("Narration uses an installed system voice and works offline. No cloud credentials are required.")
    if st.button("Create audio narration"):
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                audio_path = str(Path(temp_dir) / "article.wav")
                speech_audio(audio_text, audio_path)
                audio_bytes = Path(audio_path).read_bytes()
            st.audio(audio_bytes, format="audio/wav")
            st.download_button("Download narration", audio_bytes, file_name=f"article-{audio_id}.wav", mime="audio/wav")
        except Exception as exc:
            st.error(f"Offline text-to-speech unavailable: {exc}")

    st.write("Upload an interview, podcast, or video file for local transcription.")
    upload = st.file_uploader("Audio/video file", type=["mp3", "wav", "m4a", "mp4", "webm", "mpeg", "mpga"])
    if upload and st.button("Transcribe"):
        try:
            suffix = Path(upload.name).suffix or ".audio"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
                temp_file.write(upload.getvalue())
                temp_path = temp_file.name
            try:
                transcript = transcribe_audio(temp_path)
            finally:
                Path(temp_path).unlink(missing_ok=True)
            st.session_state["transcript"] = transcript
        except Exception as exc:
            st.error(f"Transcription unavailable: {type(exc).__name__}. Install faster-whisper and allow its model download.")
    transcript = st.session_state.get("transcript", "")
    if transcript:
        transcript = st.text_area("Editable transcript", value=transcript, height=220, key="editable_transcript")
        st.download_button("Download transcript", transcript, file_name="transcript.txt", mime="text/plain")

with trends_tab:
    trend_data = detect_trends(items)
    st.subheader("Article volume by date")
    if len(trend_data["dates"]) >= 2:
        daily_volume = [sum(int(value) for key, value in row.items() if key != "date") for row in trend_data["daily"]]
        st.line_chart({"date": trend_data["dates"], "stories": daily_volume}, x="date", y="stories")
    else:
        st.info("Trend and anomaly detection needs stories across multiple dates. The sample dataset currently has one date.")
    st.subheader("Topics in this collection")
    st.bar_chart(trend_data["totals"])
    if trend_data["anomalies"]:
        st.warning("Unusual topic-volume changes detected")
        st.dataframe(trend_data["anomalies"], hide_index=True, use_container_width=True)
    else:
        st.caption("No volume anomaly detected in the available dates.")

    if len(trend_data["dates"]) >= 2:
        st.subheader("Daily volume vs baseline band")
        try:
            volumes = np.array(
                [sum(int(v) for k, v in row.items() if k != "date") for row in trend_data["daily"]],
                dtype=float,
            )
            baseline = volumes[:-1]
            mean, std = float(baseline.mean()), max(float(baseline.std()), 0.5)
            fig, ax = plt.subplots(figsize=(8, 3.5))
            ax.fill_between(range(len(volumes)), mean - 2 * std, mean + 2 * std, color="#dbeafe", label="±2σ baseline")
            ax.plot(range(len(volumes)), volumes, marker="o", color="#1d4ed8", label="stories")
            ax.axhline(mean, color="#64748b", linestyle="--", linewidth=1, label="baseline mean")
            ax.set_xticks(range(len(volumes)), trend_data["dates"], rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("stories")
            ax.legend(fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        except Exception as exc:
            st.error(f"Baseline chart unavailable: {type(exc).__name__}.")

        st.subheader("Date-by-category heatmap")
        try:
            frame = pd.DataFrame(trend_data["daily"]).set_index("date").fillna(0)
            totals = frame.sum().sort_values(ascending=False)
            top_categories = list(totals.head(8).index)
            if len(totals) > len(top_categories):
                frame["Other"] = frame.drop(columns=top_categories, errors="ignore").sum(axis=1)
                frame = frame[top_categories + ["Other"]]
            else:
                frame = frame[top_categories]
            fig, ax = plt.subplots(figsize=(max(6, frame.shape[1] * 0.9), max(3, frame.shape[0] * 0.6)))
            image = ax.imshow(frame.values, cmap="YlGnBu", aspect="auto")
            ax.set_xticks(range(len(frame.columns)), frame.columns, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(len(frame.index)), frame.index, fontsize=8)
            peak = float(frame.values.max()) if frame.values.size else 1.0
            for i in range(frame.shape[0]):
                for j in range(frame.shape[1]):
                    value = frame.values[i, j]
                    if value:
                        ax.text(j, i, int(value), ha="center", va="center", fontsize=7, color="white" if value > peak / 2 else "black")
            ax.set_title("Article counts by date and category")
            fig.colorbar(image, ax=ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        except Exception as exc:
            st.error(f"Heatmap unavailable: {type(exc).__name__}.")

    st.subheader("Publisher coverage by category")
    try:
        counts: dict[tuple[str, str], int] = {}
        for item in items:
            key = (str(item.get("publisher", "")), str(item.get("category", "Other")))
            counts[key] = counts.get(key, 0) + 1
        pub_frame = pd.DataFrame(
            [(pub, cat, n) for (pub, cat), n in counts.items()], columns=["publisher", "category", "count"]
        ).pivot_table(index="publisher", columns="category", values="count", fill_value=0, aggfunc="sum")
        pub_frame = pub_frame.loc[pub_frame.sum(axis=1) >= 2]
        cat_totals = pub_frame.sum().sort_values(ascending=False)
        top_categories = list(cat_totals.head(8).index)
        if pub_frame.shape[1] > len(top_categories):
            pub_frame["Other"] = pub_frame.drop(columns=top_categories, errors="ignore").sum(axis=1)
            pub_frame = pub_frame[top_categories + ["Other"]]
        else:
            pub_frame = pub_frame[top_categories]
        if pub_frame.empty or pub_frame.shape[0] < 2:
            st.info("Not enough repeated publisher coverage to chart.")
        else:
            fig, ax = plt.subplots(figsize=(max(6, pub_frame.shape[1] * 0.9), max(3, pub_frame.shape[0] * 0.5)))
            image = ax.imshow(pub_frame.values, cmap="Purples", aspect="auto")
            ax.set_xticks(range(len(pub_frame.columns)), pub_frame.columns, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(len(pub_frame.index)), pub_frame.index, fontsize=8)
            peak = float(pub_frame.values.max()) if pub_frame.values.size else 1.0
            for i in range(pub_frame.shape[0]):
                for j in range(pub_frame.shape[1]):
                    value = pub_frame.values[i, j]
                    if value:
                        ax.text(j, i, int(value), ha="center", va="center", fontsize=7, color="white" if value > peak / 2 else "black")
            ax.set_title("Articles by publisher and category")
            fig.colorbar(image, ax=ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
    except Exception as exc:
        st.error(f"Publisher heatmap unavailable: {type(exc).__name__}.")

    st.caption("Trend analysis uses this news dataset. Social-feed monitoring requires a configured social data source.")

with alerts_tab:
    st.write("Choose topics and send a digest of matching stories. Email and WhatsApp require provider credentials in environment variables.")
    alert_topics = st.multiselect("Alert topics", categories, default=[c for c in preferences.get("topics", []) if c in categories], key="alert_topics")
    digest, matching_items = generate_digest(items, alert_topics)
    st.text_area("Digest preview", digest, height=180, disabled=True)
    email_to = st.text_input("Email recipient")
    whatsapp_to = st.text_input("WhatsApp number (international format)")
    if st.button("Send email digest"):
        try:
            from delivery import send_email_alert

            send_email_alert(email_to, "IntelliNews topic digest", digest)
            st.success("Email digest sent.")
        except Exception as exc:
            st.error(f"Email not sent: {exc}")
    if st.button("Send WhatsApp digest"):
        try:
            from delivery import send_whatsapp_alert

            send_whatsapp_alert(whatsapp_to, digest)
            st.success("WhatsApp digest sent.")
        except Exception as exc:
            st.error(f"WhatsApp not sent: {exc}")
    st.write("Browser notification (the app must remain open; this is not background push).")
    notification_text = matching_items[0].get("title", "New matching stories are available.") if matching_items else "No stories match these topics."
    notification_json = json.dumps(notification_text).replace("<", "\\u003c")
    st.components.v1.html(f"""<button onclick=\"if (!('Notification' in window)) {{ alert('Notifications are not supported'); return; }} Notification.requestPermission().then(p => {{ if (p === 'granted') new Notification('IntelliNews alert', {{body: {notification_json}}}); }});\">Enable and send browser alert</button>""", height=48)

with library_tab:
    st.subheader("Saved stories")
    saved_items = [article_by_id[sid] for sid in preferences.get("saved_ids", []) if sid in article_by_id]
    if saved_items:
        for item in saved_items:
            st.write(f"[{item['title']}]({item.get('url', '')})")
    else:
        st.caption("Use Save on a story to add it here.")
    st.download_button("Download offline reading pack", make_offline_bundle(items, summaries), file_name="intellinews-offline.zip", mime="application/zip")
    st.caption("The zip contains the collected text and any generated summaries. Remote images and videos need an internet connection.")
    st.subheader("Article sharing")
    share_id = st.selectbox("Story to share", article_ids, format_func=lambda value: article_by_id[value].get("title", value), key="share_article")
    share_item = article_by_id[share_id]
    st.link_button("Open original story", share_item.get("url", "#"))
    if share_item.get("gift_url"):
        st.link_button("Open publisher-issued gift link", share_item["gift_url"])
    else:
        st.caption("No publisher-issued gift link is available for this story.")
    share_url_json = json.dumps(share_item.get("url", "")).replace("<", "\\u003c")
    st.components.v1.html(f"""<button onclick=\"const u={share_url_json}; if (navigator.share) navigator.share({{title:'{html.escape(str(share_item.get('title', 'News story')))}',url:u}}); else navigator.clipboard.writeText(u).then(()=>alert('Link copied'));\">Share story link</button>""", height=48)
    st.code(share_item.get("url", ""), language=None)
    st.caption("Sharing opens the publisher's own page. The app only uses a gift link when the publisher supplies one; it does not bypass paywalls.")
