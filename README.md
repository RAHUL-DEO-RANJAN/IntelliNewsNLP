# IntelliNews Local

A local Streamlit news demo backed by a FastAPI endpoint and `news.json`. The 20 included stories are fictional examples. NLP models are loaded only when a feature is requested.

## Install and run

In PowerShell from this folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Streamlit starts the local API automatically. It displays the local address, usually `http://localhost:8501`. Press **Ctrl+C** in the terminal to stop it.

## Features

- Sentiment analysis, target-mention context, NER and entity lookup links, zero-shot categories, and keyword suggestions.
- Claim extraction and NLI comparison against articles in the local dataset. This reports corpus evidence, not a verified real-world fact-check.
- Semantic search and extractive Q&A across the news corpus.
- Grammar review and basic style checks. `language-tool-python` may need Java installed.
- Toxicity and duplicate-comment moderation, plus near-duplicate story comparison inside this collection.
- Trend and article-volume anomaly charts using the dates in the dataset. Social-feed and live news-wire ingestion are not connected in this static-data demo.
- Personalized recommendations based on selected topics and saved stories.
- Local Whisper transcription for uploaded audio/video, and Azure Speech audio narration.
- Email and WhatsApp digest buttons, browser notification test, offline ZIP, Excel export, original-story sharing, and rendering of optional image/video/chart/live-update fields in `news.json`.

## Optional setup

Transcription uses faster-whisper and downloads its model on first use. TTS requires an Azure Speech resource. In PowerShell, set its key and region before launching Streamlit:

```powershell
$env:AZURE_SPEECH_KEY = "your-key"
$env:AZURE_SPEECH_REGION = "your-region"
```

Email alerts need SMTP settings: `SMTP_HOST`, `SMTP_PORT` (default 587), `SMTP_USER`, `SMTP_PASSWORD`, and `SMTP_FROM`. WhatsApp alerts use Meta's WhatsApp Business Platform and need `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, and `WHATSAPP_API_VERSION`; configure a recipient in the Alerts tab. [Meta WhatsApp Cloud API](https://developers.facebook.com/documentation/business-messaging/whatsapp/overview)

The browser notification button works while the app page is open; it is not background Web Push. Production Web Push needs an HTTPS deployment, service worker, and subscription storage. Email and WhatsApp delivery require provider accounts and valid recipient consent.

Azure Speech uses Microsoft's Speech SDK to synthesize an audio file. [Azure Speech text-to-speech quickstart](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/get-started-text-to-speech) Faster-whisper runs transcription locally after its model is downloaded. [faster-whisper project](https://github.com/SYSTRAN/faster-whisper)

## Data and limitations

Edit the `news` array in `news.json`; the API serves it at `http://127.0.0.1:8765/api/news`. Each story can include `image_path`, `image_url`, `gallery`, `video_url`, `chart_data`, or `live_updates` in addition to the basic article fields. Media is shown only when those fields are populated.

Comments and reading preferences are stored locally in `comments.json` and `user_preferences.json`. The included sample corpus is fictional and too small to validate model quality. Similarity checks only compare stories in that corpus; fact-check comparisons do not establish truth. Gift links that bypass publisher access controls are not generated; the app shares the original publisher link instead.
