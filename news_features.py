"""On-demand NLP, retrieval, similarity, and audio features for news articles."""

from __future__ import annotations

import re
import os
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, pstdev
from typing import Any
from urllib.parse import quote_plus

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

# NLP pipelines in this app use PyTorch. Avoid loading an optional TensorFlow
# backend, which can conflict with protobuf versions required by other packages.
os.environ.setdefault("USE_TF", "0")


@lru_cache(maxsize=12)
def _transformer_pipeline(task: str, model: str):
    from huggingface_hub import try_to_load_from_cache
    from transformers import pipeline

    cached_config = try_to_load_from_cache(model, "config.json")
    model_path = str(Path(cached_config).parent) if isinstance(cached_config, str) else model
    return pipeline(task, model=model_path)


def sentiment(text: str, target: str = "") -> dict[str, Any]:
    target_context_found = not target.strip()
    if target.strip():
        sentences = re.split(r"(?<=[.!?])\s+", text)
        matched = [s for s in sentences if target.casefold() in s.casefold()]
        target_context_found = bool(matched)
        text = " ".join(matched) or text
    result = _transformer_pipeline("sentiment-analysis", "cardiffnlp/twitter-roberta-base-sentiment-latest")(text[:2500])[0]
    return {"label": result["label"], "score": float(result["score"]), "target_context_found": target_context_found}


def named_entities(text: str) -> list[dict[str, str]]:
    results = _ner_pipeline()(text[:5000])
    entities = [{"text": item["word"], "type": item["entity_group"], "score": float(item["score"])} for item in results]
    for match in re.finditer(r"\b(?:\d{4}-\d{2}-\d{2}|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?)\b", text, re.I):
        entities.append({"text": match.group(), "type": "DATE", "score": 1.0})
    for match in re.finditer(r"(?<!\w)\$[A-Z]{1,5}\b", text):
        entities.append({"text": match.group()[1:], "type": "TICKER_CANDIDATE", "score": 0.5})
    seen = set()
    for entity in entities:
        key = (entity["text"].casefold(), entity["type"])
        entity["lookup"] = "https://www.wikidata.org/w/index.php?search=" + quote_plus(entity["text"])
        if key in seen:
            entity["text"] = ""
        seen.add(key)
    return [entity for entity in entities if entity["text"]]


@lru_cache(maxsize=1)
def _ner_pipeline():
    from transformers import pipeline

    return pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")


def classify_topics(text: str, labels: list[str]) -> list[dict[str, Any]]:
    result = _transformer_pipeline("zero-shot-classification", "valhalla/distilbart-mnli-12-1")(
        text[:2500], candidate_labels=labels, multi_label=True
    )
    return [{"label": label, "score": float(score)} for label, score in zip(result["labels"], result["scores"])]


def moderate_comment(text: str) -> dict[str, Any]:
    scores = {key: float(value) for key, value in _detoxify_model().predict(text[:2000]).items()}
    maximum = max(scores.values(), default=0.0)
    flagged = maximum >= 0.65
    return {"flagged": flagged, "scores": scores, "reason": "Toxicity model confidence is at or above 65%." if flagged else "No toxicity label crossed the 65% threshold."}


@lru_cache(maxsize=1)
def _detoxify_model():
    from detoxify import Detoxify

    return Detoxify("original")


def semantic_rank(query: str, documents: list[str]) -> tuple[list[tuple[int, float]], str]:
    try:
        from sentence_transformers import SentenceTransformer

        model = _sentence_model()
        vectors = model.encode([query, *documents], normalize_embeddings=True)
        scores = np.asarray(vectors[1:]) @ np.asarray(vectors[0])
        return sorted(enumerate(scores.tolist()), key=lambda pair: pair[1], reverse=True), "sentence-transformer embeddings"
    except ImportError:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        matrix = vectorizer.fit_transform([query, *documents])
        scores = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
        return sorted(enumerate(scores.tolist()), key=lambda pair: pair[1], reverse=True), "TF-IDF fallback (install sentence-transformers for semantic embeddings)"


@lru_cache(maxsize=1)
def _sentence_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def article_entities_and_tags(text: str, labels: list[str]) -> dict[str, Any]:
    entities = named_entities(text)
    tags = classify_topics(text, labels)
    return {"entities": entities, "tags": tags, "keywords": extract_keywords(text)}


def extract_keywords(text: str, maximum: int = 10) -> list[str]:
    counts = Counter(token.lower() for token in re.findall(r"[A-Za-z][A-Za-z'-]{2,}", text))
    useful = [(term, count) for term, count in counts.items() if term not in ENGLISH_STOP_WORDS]
    useful.sort(key=lambda pair: (-pair[1], -len(pair[0]), pair[0]))
    return [term for term, _ in useful[:maximum]]


def duplicate_pairs(items: list[dict], threshold: float = 0.42) -> list[dict[str, Any]]:
    if len(items) < 2:
        return []
    texts = [f"{item.get('title', '')}. {item.get('text', '')}" for item in items]
    vectors = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1).fit_transform(texts)
    similarities = cosine_similarity(vectors)
    pairs = []
    for left in range(len(items)):
        for right in range(left + 1, len(items)):
            score = float(similarities[left, right])
            if score >= threshold:
                pairs.append({"left": items[left], "right": items[right], "score": score})
    return sorted(pairs, key=lambda pair: pair["score"], reverse=True)


def extract_claims(text: str, maximum: int = 8) -> list[str]:
    sentences = [re.sub(r"\s+", " ", sentence).strip() for sentence in re.split(r"(?<=[.!?])\s+", text)]
    candidates = [s for s in sentences if len(s.split()) >= 7 and (re.search(r"\d|%|\bsaid\b|\breported\b|\bwill\b|\bhas\b", s, re.I))]
    return candidates[:maximum]


def compare_claim_to_corpus(claim: str, items: list[dict]) -> list[dict[str, Any]]:
    docs = [f"{item.get('title', '')}. {item.get('text', '')}" for item in items]
    ranking, engine = semantic_rank(claim, docs)
    classifier = _transformer_pipeline("text-classification", "cross-encoder/nli-deberta-v3-small")
    comparisons = []
    for index, score in ranking[:5]:
        evidence = docs[index]
        result = classifier({"text": evidence[:1200], "text_pair": claim[:500]})[0]
        comparisons.append({"article": items[index], "similarity": score, "relation": result["label"], "confidence": float(result["score"]), "retrieval": engine})
    return comparisons


def style_checks(text: str) -> list[str]:
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    words = re.findall(r"\b[\w'-]+\b", text)
    notes = []
    if any(len(sentence.split()) > 35 for sentence in sentences):
        notes.append("Long sentence: consider splitting sentences over 35 words.")
    if re.search(r"\b(very|really|obviously|clearly)\b", text, re.I):
        notes.append("Possible intensifier or certainty cue; check whether it matches the house style.")
    if re.search(r"\b(\w+)\s+\1\b", text, re.I):
        notes.append("Repeated word detected.")
    if len(words) > 20 and sum(word.isupper() and len(word) > 1 for word in words) / len(words) > 0.15:
        notes.append("High use of all-caps words detected.")
    return notes or ["No configured style issues detected."]


def answer_from_corpus(question: str, items: list[dict]) -> list[dict[str, Any]]:
    sentences = []
    owners = []
    for item in items:
        parts = re.split(r"(?<=[.!?])\s+", f"{item.get('title', '')}. {item.get('text', '')}")
        for sentence in parts:
            if len(sentence.split()) >= 4:
                sentences.append(sentence)
                owners.append(item)
    ranking, engine = semantic_rank(question, sentences)
    return [{"sentence": sentences[index], "article": owners[index], "score": score, "engine": engine} for index, score in ranking[:5]]


def answer_question(question: str, text: str) -> dict[str, Any]:
    result = _transformer_pipeline("question-answering", "deepset/roberta-base-squad2")(
        question=question[:500], context=text[:10000]
    )
    return {"answer": result.get("answer", ""), "score": float(result.get("score", 0.0)), "start": int(result.get("start", 0)), "end": int(result.get("end", 0))}


def detect_trends(items: list[dict]) -> dict[str, Any]:
    by_day_category: dict[str, Counter] = defaultdict(Counter)
    for item in items:
        by_day_category[str(item.get("date", "unknown"))][str(item.get("category", "Other"))] += 1
    dates = sorted(by_day_category)
    daily = [{"date": day, **dict(by_day_category[day])} for day in dates]
    totals = Counter()
    for counts in by_day_category.values():
        totals.update(counts)
    anomalies = []
    for category in totals:
        series = [by_day_category[day][category] for day in dates]
        if len(series) < 3:
            continue
        baseline = series[:-1]
        deviation = pstdev(baseline)
        if series[-1] > mean(baseline) + 2 * max(deviation, 0.5):
            anomalies.append({"category": category, "date": dates[-1], "count": series[-1], "baseline_mean": round(mean(baseline), 2)})
    daily_volume = [sum(by_day_category[day].values()) for day in dates]
    if len(daily_volume) >= 4:
        baseline = daily_volume[:-1]
        if daily_volume[-1] > mean(baseline) + 2 * max(pstdev(baseline), 0.5):
            anomalies.append({"category": "All news", "date": dates[-1], "count": daily_volume[-1], "baseline_mean": round(mean(baseline), 2)})
    return {"daily": daily, "totals": dict(totals), "anomalies": anomalies, "dates": dates}


def recommendations(items: list[dict], preferred_categories: list[str]) -> list[dict]:
    if not preferred_categories:
        return items[:5]
    query = " ".join(preferred_categories)
    docs = [f"{item.get('category', '')} {item.get('title', '')} {item.get('text', '')}" for item in items]
    ranking, _ = semantic_rank(query, docs)
    return [items[index] for index, score in ranking if score > 0][:10]


@lru_cache(maxsize=1)
def _whisper_model():
    from faster_whisper import WhisperModel

    return WhisperModel("base", device="cpu", compute_type="int8")


def transcribe_audio(path: str) -> str:
    segments, _ = _whisper_model().transcribe(path, vad_filter=True)
    return "\n".join(segment.text.strip() for segment in segments)


def speech_audio(text: str, output_path: str, voice: str = "en-IN-NeerjaNeural") -> None:
    """Create a WAV narration with the operating system's installed voice."""
    try:
        import pyttsx3
    except ImportError as exc:
        raise RuntimeError("Install pyttsx3 to enable offline narration.") from exc

    engine = pyttsx3.init()
    try:
        voices = engine.getProperty("voices") or []
        preferred = "".join(voice.split("-")[:2]).casefold()

        def voice_description(candidate) -> str:
            parts = [str(getattr(candidate, "id", "")), str(getattr(candidate, "name", ""))]
            parts.extend(
                language.decode("utf-8", errors="ignore") if isinstance(language, bytes) else str(language)
                for language in (getattr(candidate, "languages", []) or [])
            )
            return " ".join(parts).casefold().replace("_", "").replace("-", "")

        selected = next((candidate for candidate in voices if preferred and preferred in voice_description(candidate)), None)
        if selected is not None:
            engine.setProperty("voice", selected.id)
        engine.setProperty("rate", 175)
        engine.save_to_file(text[:10000], output_path)
        engine.runAndWait()
    finally:
        engine.stop()


def scorecard_metrics(text: str) -> dict[str, Any]:
    """Fast, model-free text signals for the article scorecard."""
    import textstat

    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    words_per_sentence = [len(s.split()) for s in sentences] or [0]
    words = re.findall(r"\b[a-z']+\b", text.casefold())
    positive_terms = {
        "benefit", "benefits", "better", "breakthrough", "good", "improve",
        "improved", "improvement", "progress", "success", "successful", "support", "win",
    }
    negative_terms = {
        "bad", "crisis", "damage", "danger", "decline", "failed", "failure", "harm",
        "loss", "problem", "risk", "threat", "worse", "worst",
    }
    loaded_terms = {
        "amazing", "catastrophic", "corrupt", "disastrous", "evil", "horrific", "outrageous",
        "reckless", "shocking", "unprecedented", "wonderful", "worst",
    }
    positive_count = sum(word in positive_terms for word in words)
    negative_count = sum(word in negative_terms for word in words)
    loaded_count = sum(word in loaded_terms for word in words)
    tone_label = (
        "Positive" if positive_count > negative_count else
        "Negative" if negative_count > positive_count else
        "Neutral"
    )
    tone_balance = abs(positive_count - negative_count) / max(positive_count + negative_count, 1)
    loaded_rate = loaded_count / max(len(words), 1)
    try:
        grade = round(float(textstat.flesch_kincaid_grade(text)), 1)
    except Exception:
        grade = None
    return {
        "tone_label": tone_label,
        "tone_balance": tone_balance,
        "positive_words": positive_count,
        "negative_words": negative_count,
        "loaded_words": loaded_count,
        "loaded_rate": loaded_rate,
        "grade": grade,
        "avg_words": round(mean(words_per_sentence), 1),
        "word_count": len(words),
    }


def grammar_review(text: str) -> list[dict[str, str]]:
    import language_tool_python

    tool = language_tool_python.LanguageTool("en-US")
    matches = tool.check(text[:12000])
    return [{"message": match.message, "suggestions": ", ".join(match.replacements[:4]), "context": match.context} for match in matches[:50]]
