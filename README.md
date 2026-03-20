# ResuMatch

![ResuMatch Logo](assets/logo.svg)

Match your resume to any job description — instantly.

[Demo GIF here]

## What it does

ResuMatch analyzes your resume against a job description and tells you exactly how well you match. Paste both texts, click Analyze, and get a match score from 0 to 100, a list of skills you already have that align with the role, the skills the job requires that are missing from your resume, and five specific, actionable suggestions to improve your resume for that role.

All analysis runs through a local backend. Nothing is sent anywhere except to the Groq inference API for AI-powered results, with a keyword-based fallback that works entirely offline.

## Features

- Match score from 0 to 100 with color-coded visual indicator
- Matched skills — keywords found in both your resume and the job description
- Missing skills — important requirements from the job description not present in your resume
- Five specific improvement suggestions tailored to the gap between your resume and the role
- AI-powered analysis via Groq (llama-3.1-8b-instant) with automatic TF-IDF fallback
- No frameworks, no CDN dependencies — single HTML frontend
- Rate limited, input validated, fully local deployment

## Tech stack

- Backend: Python, FastAPI, uvicorn
- Frontend: HTML, CSS, JavaScript (single file, no frameworks)
- AI inference: Groq API (llama-3.1-8b-instant)
- Fallback: scikit-learn TF-IDF + cosine similarity
- Rate limiting: slowapi

## Prerequisites

- Python 3.11 or higher
- A Groq API key — free at [console.groq.com](https://console.groq.com)

## Setup

```bash
git clone https://github.com/SaiVenkataGaneshBandaluppi/ResuMatch.git
cd ResuMatch
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

## Run

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open your browser to `http://localhost:8000`

## Usage

1. Paste your resume text into the left panel
2. Paste the job description into the right panel
3. Click **Analyze Match**
4. Review your match score, matched skills, missing skills, and suggestions
5. Update your resume based on the suggestions and re-analyze to track improvement

If the Groq API key is not set or Groq is unavailable, the app automatically falls back to keyword-based matching using TF-IDF. The source is shown at the bottom of the results.

## Free alternative

The TF-IDF fallback requires no API key and runs entirely locally using scikit-learn. Set `GROQ_API_KEY=` (leave blank) in `.env` to always use the fallback.

## License

MIT License — see [LICENSE](LICENSE) for details.
