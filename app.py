import os
import re
import json
import math
import random
from collections import Counter
from functools import wraps

import requests
from pypdf import PdfReader
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from dotenv import load_dotenv

from openai import OpenAI, RateLimitError, APIError as OpenAIAPIError
from google import genai
from google.genai import errors
from supabase import create_client, Client

load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-in-prod")

# Initialize OpenRouter & Google Gemini Clients
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
    default_headers={
        "HTTP-Referer": "https://studymate.onrender.com",
        "X-Title": "StudyMate AI"
    }
)
gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Initialize Supabase Client
supabase: Client = create_client(
    os.environ.get("SUPABASE_URL"),
    os.environ.get("SUPABASE_KEY")
)

# ---------------------------------------------------------
# 1. AUTOMATIC AI FAILOVER ENGINE (OPENROUTER -> GEMINI)
# ---------------------------------------------------------
def call_ai(system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
    """Tries OpenRouter free models first; switches to Google Gemini on rate limit/error."""
    if json_mode:
        system_prompt += "\nIMPORTANT: Respond ONLY with valid JSON. No markdown fences, no extra text."

    # Primary: OpenRouter Free Router
    try:
        res = openrouter_client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.4 if json_mode else 0.6,
        )
        text = res.choices[0].message.content.strip()
        if json_mode:
            text = re.sub(r"^```json\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
        return text

    except (RateLimitError, OpenAIAPIError, Exception) as e:
        print(f"[AI Failover] OpenRouter unavailable ({e}). Switching to Google Gemini...")

    # Backup: Google Gemini
    try:
        full_prompt = f"System Instructions:\n{system_prompt}\n\nUser Request:\n{user_prompt}"
        res = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=full_prompt
        )
        text = res.text.strip()
        if json_mode:
            text = re.sub(r"^```json\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
        return text

    except errors.APIError as e:
        print(f"[AI Failover] Gemini also failed: {e}")
        raise RuntimeError("Both AI models are temporarily busy. Please try again in 30 seconds.")


# ---------------------------------------------------------
# 2. LIGHTWEIGHT RAG ENGINE (CHUNKING + COSINE RETRIEVAL)
# ---------------------------------------------------------
def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += (chunk_size - overlap)
    return chunks


def tokenize(text: str) -> Counter:
    words = re.findall(r"\b[a-zA-Z0-9]{2,}\b", text.lower())
    stopwords = {"the", "is", "in", "and", "to", "of", "a", "for", "on", "with", "as", "by", "at", "an", "be", "this", "that"}
    return Counter(w for w in words if w not in stopwords)


def retrieve_relevant_chunks(query: str, chunks: list[str], top_k: int = 4) -> str:
    if not chunks:
        return ""
    if not query.strip():
        return "\n\n".join(chunks[:top_k])

    q_vec = tokenize(query)
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    scored = []
    for idx, chunk in enumerate(chunks):
        c_vec = tokenize(chunk)
        c_norm = math.sqrt(sum(v * v for v in c_vec.values())) or 1.0
        dot = sum(q_vec[w] * c_vec[w] for w in q_vec if w in c_vec)
        score = dot / (q_norm * c_norm)
        scored.append((score, idx, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected = [item[2] for item in scored[:top_k] if item[0] > 0]
    if not selected:
        selected = chunks[:top_k]
    return "\n\n---\n\n".join(selected)


# ---------------------------------------------------------
# 3. DOCUMENT EXTRACTION (PDF, TXT, IMAGE OCR)
# ---------------------------------------------------------
def extract_text_from_upload(file_storage) -> str:
    filename = file_storage.filename.lower()

    if filename.endswith(".txt"):
        return file_storage.read().decode("utf-8", errors="ignore")

    if filename.endswith(".pdf"):
        reader = PdfReader(file_storage)
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)

    if filename.endswith((".png", ".jpg", ".jpeg", ".webp")):
        resp = requests.post(
            "https://api.ocr.space/parse/image",
            files={"filename": (file_storage.filename, file_storage.read())},
            data={"apikey": os.environ.get("OCR_SPACE_KEY", "helloworld"), "language": "eng"},
            timeout=25
        )
        data = resp.json()
        parsed = data.get("ParsedResults", [])
        if parsed:
            return parsed[0].get("ParsedText", "")
        raise ValueError("Could not extract text from image. Try a clearer image.")

    raise ValueError("Unsupported file format. Upload PDF, TXT, PNG, or JPG.")


# ---------------------------------------------------------
# 4. AUTHENTICATION ROUTES
# ---------------------------------------------------------
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login_page"))
        return f(*args, **kwargs)
    return decorated


@app.route("/login", methods=["GET", "POST"])
def login_page():
    if request.method == "POST":
        action = request.form.get("action")
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()

        try:
            if action == "signup":
                supabase.auth.sign_up({"email": email, "password": password})
                supabase.table("user_stats").upsert({"user_email": email}).execute()
                return render_template("login.html", success="Account created! You can now log in.")
            else:
                res = supabase.auth.sign_in_with_password({"email": email, "password": password})
                session["user"] = res.user.email
                supabase.table("user_stats").upsert({"user_email": res.user.email}).execute()
                return redirect(url_for("dashboard"))
        except Exception as e:
            return render_template("login.html", error=f"Authentication error: {str(e)}")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login_page"))

@app.route("/ping")
def ping():
    return "pong", 200

# ---------------------------------------------------------
# 5. MAIN DASHBOARD & API ENDPOINTS
# ---------------------------------------------------------
@app.route("/")
@login_required
def dashboard():
    return render_template("index.html", user_email=session["user"])


def get_selected_doc(doc_id: str, user_email: str):
    if not doc_id:
        return None
    res = supabase.table("documents").select("*").eq("id", doc_id).eq("user_email", user_email).execute()
    return res.data[0] if res.data else None


@app.route("/api/documents", methods=["GET", "POST"])
@login_required
def handle_documents():
    user_email = session["user"]

    if request.method == "GET":
        res = supabase.table("documents").select("id, subject, filename, created_at").eq("user_email", user_email).order("created_at", desc=True).execute()
        return jsonify({"documents": res.data})

    file = request.files.get("file")
    subject = request.form.get("subject", "General").strip() or "General"
    if not file or not file.filename:
        return jsonify({"error": "Please select a PDF, TXT, or image file."}), 400

    try:
        raw_text = extract_text_from_upload(file)
        chunks = chunk_text(raw_text)
        if not chunks:
            return jsonify({"error": "No readable text found in this file."}), 400

        inserted = supabase.table("documents").insert({
            "user_email": user_email,
            "subject": subject,
            "filename": file.filename,
            "content": raw_text[:50000],
            "chunks": chunks
        }).execute()

        return jsonify({"message": "Uploaded & indexed successfully!", "document": inserted.data[0]})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/documents/<doc_id>", methods=["DELETE"])
@login_required
def delete_document(doc_id):
    supabase.table("documents").delete().eq("id", doc_id).eq("user_email", session["user"]).execute()
    return jsonify({"message": "Deleted"})


@app.route("/api/chat", methods=["POST"])
@login_required
def ai_chat():
    data = request.json
    mode = data.get("mode", "chat")
    message = data.get("message", "").strip()
    doc_id = data.get("doc_id")
    history = data.get("history", [])[-6:]

    doc = get_selected_doc(doc_id, session["user"])
    context = retrieve_relevant_chunks(message, doc["chunks"], top_k=4) if doc else "No document selected."
    history_str = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in history])

    if mode == "teach":
        system_prompt = (
            "You are StudyMate AI Tutor. Teach the student step-by-step directly from the provided study material.\n"
            "- Break complicated topics into clear, numbered sections.\n"
            "- Use simple English and real-world examples.\n"
            "- Define difficult words and terminology.\n"
            "- End with 1 short check-in question and offer to move to the next topic.\n"
            "- Stay strictly grounded in the provided study material."
        )
    else:
        system_prompt = (
            "You are StudyMate AI. Answer the student's question accurately using ONLY the retrieved study material below. "
            "If the answer is not in the material, clearly say so before offering general help. Use simple, clear formatting."
        )

    user_prompt = f"STUDY MATERIAL:\n{context}\n\nRECENT CONVERSATION:\n{history_str}\n\nSTUDENT REQUEST:\n{message}"

    try:
        reply = call_ai(system_prompt, user_prompt)
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/study-tools", methods=["POST"])
@login_required
def study_tools():
    data = request.json
    tool = data.get("tool")
    topic = data.get("topic", "").strip()
    doc_id = data.get("doc_id")

    doc = get_selected_doc(doc_id, session["user"])
    if not doc:
        return jsonify({"error": "Please upload and select a study material first."}), 400

    context = retrieve_relevant_chunks(topic, doc["chunks"], top_k=6)

    if tool == "revision":
        system_prompt = (
            "Create crisp, exam-ready Quick Revision Notes from the provided study material:\n"
            "1. **Topic Summary** (3-4 lines)\n"
            "2. **Key Bullet Points** (most exam-important facts)\n"
            "3. **Highlighted Definitions & Key Terms**\n"
            "4. **Last-Minute Exam Checklist**"
        )
    else:
        system_prompt = (
            "Generate the **StudyMate Signatures** quick-memory sheet from the study material:\n"
            "- **Core Formulas & Rules** (if applicable)\n"
            "- **Must-Know Definitions**\n"
            "- **Memory Tricks, Mnemonics & Shortcuts**\n"
            "- **High-Probability Exam Traps & Points**"
        )

    try:
        output = call_ai(system_prompt, f"Topic Focus: {topic or 'Complete Document'}\n\nMATERIAL:\n{context}")
        return jsonify({"result": output})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/random-question", methods=["POST"])
@login_required
def random_question():
    data = request.json
    difficulty = data.get("difficulty", "Medium")
    recent_questions = data.get("recent_questions", [])[-8:]
    doc_id = data.get("doc_id")

    doc = get_selected_doc(doc_id, session["user"])
    if not doc:
        return jsonify({"error": "Please select a study material first."}), 400

    random_chunk = random.choice(doc["chunks"])

    system_prompt = (
        f"Generate ONE {difficulty}-level practice question based strictly on the study text.\n"
        "Return JSON with keys: {\"question\": \"...\", \"topic\": \"...\", \"hint\": \"...\"}\n"
        "Do NOT repeat any of the recently asked questions."
    )
    user_prompt = f"AVOID THESE RECENT QUESTIONS:\n{json.dumps(recent_questions)}\n\nSTUDY SECTION:\n{random_chunk}"

    try:
        raw = call_ai(system_prompt, user_prompt, json_mode=True)
        return jsonify(json.loads(raw))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/evaluate-answer", methods=["POST"])
@login_required
def evaluate_answer():
    data = request.json
    question = data.get("question", "")
    user_answer = data.get("user_answer", "")
    topic = data.get("topic", "General")
    doc_id = data.get("doc_id")

    doc = get_selected_doc(doc_id, session["user"])
    context = retrieve_relevant_chunks(question, doc["chunks"], top_k=3) if doc else ""

    system_prompt = (
        "You are a supportive teacher grading a student's answer using the reference material.\n"
        "Return ONLY JSON with keys:\n"
        "{\n"
        "  \"is_correct\": true or false,\n"
        "  \"correct_answer\": \"concise model answer\",\n"
        "  \"feedback\": \"explain why it is right or point out exact mistakes clearly\",\n"
        "  \"next_question\": \"a natural follow-up question from the material\"\n"
        "}"
    )
    user_prompt = f"MATERIAL:\n{context}\n\nQUESTION: {question}\nSTUDENT ANSWER: {user_answer}"

    try:
        raw = call_ai(system_prompt, user_prompt, json_mode=True)
        result = json.loads(raw)

        user_email = session["user"]
        stats_res = supabase.table("user_stats").select("*").eq("user_email", user_email).execute()
        stats = stats_res.data[0] if stats_res.data else {"total_attempted": 0, "correct_answers": 0, "weak_topics": []}

        total = (stats.get("total_attempted") or 0) + 1
        correct = (stats.get("correct_answers") or 0) + (1 if result.get("is_correct") else 0)
        weak_topics = stats.get("weak_topics") or []
        if not result.get("is_correct") and topic not in weak_topics:
            weak_topics.append(topic)

        supabase.table("user_stats").upsert({
            "user_email": user_email,
            "total_attempted": total,
            "correct_answers": correct,
            "weak_topics": weak_topics[-10:]
        }).execute()

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/generate-quiz", methods=["POST"])
@login_required
def generate_quiz():
    data = request.json
    num_q = min(int(data.get("num_questions", 5)), 10)
    doc_id = data.get("doc_id")

    doc = get_selected_doc(doc_id, session["user"])
    if not doc:
        return jsonify({"error": "Please select a study material first."}), 400

    sampled_chunks = random.sample(doc["chunks"], min(len(doc["chunks"]), 4))
    context = "\n\n".join(sampled_chunks)

    system_prompt = (
        f"Generate a {num_q}-question multiple-choice quiz from the study material.\n"
        "Return ONLY JSON in this exact structure:\n"
        "{\n"
        "  \"questions\": [\n"
        "    {\n"
        "      \"question\": \"...\",\n"
        "      \"options\": [\"Option A\", \"Option B\", \"Option C\", \"Option D\"],\n"
        "      \"correct_index\": 0,\n"
        "      \"explanation\": \"Why this option is correct\"\n"
        "    }\n"
        "  ]\n"
        "}"
    )

    try:
        raw = call_ai(system_prompt, f"STUDY MATERIAL:\n{context}", json_mode=True)
        return jsonify(json.loads(raw))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/stats", methods=["GET", "POST"])
@login_required
def handle_stats():
    user_email = session["user"]
    res = supabase.table("user_stats").select("*").eq("user_email", user_email).execute()
    stats = res.data[0] if res.data else {"total_attempted": 0, "correct_answers": 0, "quiz_history": [], "weak_topics": []}

    if request.method == "POST":
        data = request.json
        score = data.get("score", 0)
        total = data.get("total", 0)
        subject = data.get("subject", "General")

        quiz_history = stats.get("quiz_history") or []
        quiz_history.append({"subject": subject, "score": score, "total": total})

        new_attempted = (stats.get("total_attempted") or 0) + total
        new_correct = (stats.get("correct_answers") or 0) + score

        supabase.table("user_stats").upsert({
            "user_email": user_email,
            "total_attempted": new_attempted,
            "correct_answers": new_correct,
            "quiz_history": quiz_history[-15:],
            "weak_topics": stats.get("weak_topics") or []
        }).execute()
        return jsonify({"status": "saved"})

    total_att = stats.get("total_attempted") or 0
    corr = stats.get("correct_answers") or 0
    accuracy = round((corr / total_att) * 100, 1) if total_att > 0 else 0
    stats["accuracy"] = accuracy
    return jsonify(stats)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)