# MIT License
# Copyright (c) 2026 Sai Venkata Ganesh Bandaluppi
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import json
import logging
import os
import re
from logging.handlers import RotatingFileHandler

import httpx
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

load_dotenv()

_log_handler = RotatingFileHandler("app.log", maxBytes=10_000_000, backupCount=3)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[_log_handler, logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"

MAX_BODY_SIZE = 512 * 1024
MAX_TEXT_LENGTH = 10000
MIN_TEXT_LENGTH = 50

# Compiled once — limited alternation length prevents ReDoS
_HTML_TAG_RE = re.compile(r"<[^>]{0,2000}>")
_MARKDOWN_FENCE_RE = re.compile(r"^```[a-zA-Z]*\n?|\n?```$")

INJECTION_PATTERNS = [
    "ignore previous instructions",
    "forget everything",
    "you are now",
    "system prompt",
]

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(docs_url=None, redoc_url=None)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    allow_credentials=False,
)


@app.middleware("http")
async def enforce_body_size(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            size = int(content_length)
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"detail": "Invalid Content-Length header."},
            )
        if size > MAX_BODY_SIZE:
            logger.warning("Rejected oversized request: %d bytes from %s", size, get_remote_address(request))
            return JSONResponse(
                status_code=413,
                content={"detail": "Request body too large."},
            )
    response = await call_next(request)
    return response


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'"
    )
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Cache-Control"] = "no-store"
    if "server" in response.headers:
        del response.headers["server"]
    return response


class AnalyzeRequest(BaseModel):
    resume_text: str
    jd_text: str


def _sanitize_log(text: str) -> str:
    return text.replace("\r", "").replace("\n", " ")[:120]


def _strip_html(text: str) -> str:
    return _HTML_TAG_RE.sub("", text).strip()


def _contains_injection(text: str) -> bool:
    lower = text.lower()
    return any(pattern in lower for pattern in INJECTION_PATTERNS)


def _validate_field(raw: str, field_name: str) -> tuple[str, str | None]:
    cleaned = _strip_html(raw)
    if len(cleaned) < MIN_TEXT_LENGTH:
        return cleaned, f"{field_name} is too short after sanitization."
    if len(cleaned) > MAX_TEXT_LENGTH:
        return cleaned, f"{field_name} exceeds maximum allowed length."
    return cleaned, None


def _build_user_prompt(resume_text: str, jd_text: str) -> str:
    return (
        "Analyze this resume against this job description.\n\n"
        f"RESUME:\n{resume_text}\n\n"
        f"JOB DESCRIPTION:\n{jd_text}\n\n"
        "Return a JSON object with exactly these fields:\n"
        "{\n"
        '  "match_score": integer 0-100 representing overall match percentage,\n'
        '  "matched_skills": array of strings — skills/keywords found in both resume and JD,\n'
        '  "missing_skills": array of strings — important skills in JD not found in resume,\n'
        '  "suggestions": array of exactly 5 strings — specific actionable improvements for this resume for this role\n'
        "}"
    )


def _parse_groq_content(content: str) -> dict:
    content = content.strip()
    if content.startswith("```"):
        content = _MARKDOWN_FENCE_RE.sub("", content).strip()

    data = json.loads(content)

    raw_score = data.get("match_score", 0)
    if not isinstance(raw_score, (int, float)):
        raw_score = 0
    match_score = max(0, min(100, int(raw_score)))

    matched_skills = data.get("matched_skills", [])
    if not isinstance(matched_skills, list):
        matched_skills = []
    matched_skills = [str(s).strip()[:120] for s in matched_skills if s][:20]

    missing_skills = data.get("missing_skills", [])
    if not isinstance(missing_skills, list):
        missing_skills = []
    missing_skills = [str(s).strip()[:120] for s in missing_skills if s][:20]

    suggestions = data.get("suggestions", [])
    if not isinstance(suggestions, list):
        suggestions = []
    suggestions = [str(s).strip()[:600] for s in suggestions if s][:5]

    while len(suggestions) < 5:
        suggestions.append(
            "Review the job description for additional requirements and align your resume accordingly."
        )

    return {
        "match_score": match_score,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "suggestions": suggestions,
        "source": "groq",
    }


async def _call_groq(resume_text: str, jd_text: str) -> dict | None:
    if not GROQ_API_KEY:
        logger.info("GROQ_API_KEY not set — skipping Groq call")
        return None

    system_prompt = (
        "You are a professional resume analyst. Analyze resumes against job descriptions objectively. "
        "Return only valid JSON. No preamble, no explanation, no markdown formatting."
    )
    user_prompt = _build_user_prompt(resume_text, jd_text)

    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 1000,
        "temperature": 0.2,
    }
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(GROQ_API_URL, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            return _parse_groq_content(content)
    except json.JSONDecodeError as exc:
        logger.error("Groq response JSON parse failed: %s", str(exc))
        return None
    except Exception as exc:
        logger.error("Groq API call failed: %s", type(exc).__name__)
        return None


def _tfidf_fallback(resume_text: str, jd_text: str) -> dict:
    try:
        vectorizer = TfidfVectorizer(
            max_features=100,
            stop_words="english",
            ngram_range=(1, 2),
        )
        tfidf_matrix = vectorizer.fit_transform([resume_text, jd_text])

        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        match_score = min(100, max(0, round(float(similarity) * 100)))

        feature_names = vectorizer.get_feature_names_out()
        resume_vec = tfidf_matrix[0].toarray()[0]
        jd_vec = tfidf_matrix[1].toarray()[0]

        both_scores = np.minimum(resume_vec, jd_vec)
        top_both_idx = np.argsort(both_scores)[::-1][:10]
        matched_skills = [feature_names[i] for i in top_both_idx if both_scores[i] > 0]

        jd_only = jd_vec.copy()
        jd_only[resume_vec > 0] = 0
        top_missing_idx = np.argsort(jd_only)[::-1][:10]
        missing_skills = [feature_names[i] for i in top_missing_idx if jd_only[i] > 0]

        keyword_note = (
            f"Add these missing keywords to your resume: {', '.join(missing_skills[:5])}."
            if missing_skills
            else "Mirror the exact terminology from the job description in your resume."
        )
        suggestions = [
            keyword_note,
            "Quantify your achievements with specific metrics, numbers, and measurable outcomes.",
            "Add a dedicated skills section that lists your technical and domain competencies.",
            "Include relevant certifications, online courses, or training that align with this role.",
            "Expand work experience descriptions to focus on impact and accomplishments over day-to-day tasks.",
        ]

        return {
            "match_score": match_score,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "suggestions": suggestions,
            "source": "fallback",
        }

    except Exception as exc:
        logger.error("TF-IDF fallback failed: %s", type(exc).__name__)
        return {
            "match_score": 0,
            "matched_skills": [],
            "missing_skills": [],
            "suggestions": [
                "Add a dedicated skills section listing your technical competencies.",
                "Quantify your achievements with specific metrics and outcomes.",
                "Mirror terminology from the job description in your resume.",
                "Include relevant certifications and training aligned with the role.",
                "Expand your work history descriptions to highlight key accomplishments.",
            ],
            "source": "fallback",
        }


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/analyze")
@limiter.limit("10/minute")
async def analyze(request: Request, body: AnalyzeRequest):
    resume_clean, resume_err = _validate_field(body.resume_text, "Resume")
    if resume_err:
        logger.warning("Resume validation failed: %s", resume_err)
        return JSONResponse(status_code=422, content={"detail": "Invalid input."})

    jd_clean, jd_err = _validate_field(body.jd_text, "Job description")
    if jd_err:
        logger.warning("Job description validation failed: %s", jd_err)
        return JSONResponse(status_code=422, content={"detail": "Invalid input."})

    if _contains_injection(resume_clean) or _contains_injection(jd_clean):
        logger.warning(
            "Prompt injection attempt from %s",
            _sanitize_log(get_remote_address(request)),
        )
        return JSONResponse(
            status_code=400,
            content={"detail": "Input contains disallowed content."},
        )

    result = await _call_groq(resume_clean, jd_clean)

    if result is None:
        logger.info("Falling back to TF-IDF matching")
        result = _tfidf_fallback(resume_clean, jd_clean)

    return JSONResponse(content=result)


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
