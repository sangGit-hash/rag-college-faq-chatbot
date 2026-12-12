import os
import re
from typing import Any
from groq import Groq

REFUSAL_MESSAGE = "I could not find this information in the provided dataset."
DEFAULT_GROQ_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]

GREETING_RESPONSES = {
    "morning": "Good morning! ☀️ I'm **VeriRAG**, your dataset-grounded assistant. Ask me anything covered in your uploaded knowledge base, or click a suggested question below.",
    "afternoon": "Good afternoon! 🌤️ I'm **VeriRAG**, ready to answer questions strictly from your loaded dataset. What would you like to check?",
    "evening": "Good evening! 🌆 I'm **VeriRAG**, your dataset-grounded assistant. Ask any question about the loaded records and I'll cite the exact source rows.",
    "night": "Good night! 🌙 Feel free to leave a question anytime—I answer strictly using verified records from your dataset.",
    "thanks": "You're very welcome! 😊 Let me know if you'd like to query anything else from the dataset.",
    "default": "Hello! 👋 I'm **VeriRAG**. I answer questions strictly from your loaded dataset with row-level citations. Try asking a question or pick one of the suggestions below!",
}

_GREETING_PATTERN = re.compile(
    r"^(hi|hello|hey|greetings|good\s*(morning|afternoon|evening|night)|gm|gn|thanks|thank\s*you|thx|how\s*are\s*you)[!.,?\s]*$",
    re.IGNORECASE,
)

SYSTEM_PROMPT = f"""You are a strict RAG assistant.
1. Answer using only the retrieved context.
2. Do not use outside knowledge or invent facts.
3. If the context does not contain the answer, say: "{REFUSAL_MESSAGE}"
4. Keep answers concise and directly tied to the records."""


def classify_greeting(question: str) -> str | None:
    cleaned = question.strip()
    if not _GREETING_PATTERN.match(cleaned):
        return None
    low = cleaned.lower()
    if "morning" in low or low == "gm":
        return GREETING_RESPONSES["morning"]
    if "afternoon" in low:
        return GREETING_RESPONSES["afternoon"]
    if "evening" in low:
        return GREETING_RESPONSES["evening"]
    if "night" in low or low == "gn":
        return GREETING_RESPONSES["night"]
    if "thank" in low or "thx" in low:
        return GREETING_RESPONSES["thanks"]
    return GREETING_RESPONSES["default"]


def generate_grounded_answer(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    model_name: str = "openai/gpt-oss-20b",
    api_key: str | None = None,
) -> dict[str, Any]:
    greeting_reply = classify_greeting(question)
    if greeting_reply is not None:
        return {
            "answer": greeting_reply,
            "mode": "greeting",
            "grounded": True,
            "sources": [],
        }

    if not retrieved_docs:
        return {
            "answer": REFUSAL_MESSAGE,
            "mode": "refusal",
            "grounded": True,
            "sources": [],
        }

    key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
    if not key:
        raise ValueError("GROQ_API_KEY is missing.")

    blocks = [
        f"[Row #{d['row_id']} | Score: {d['similarity_score']}]\n{d['text']}"
        for d in retrieved_docs
    ]
    context = "\n\n---\n\n".join(blocks)
    prompt = (
        f"Retrieved Context:\n{context}\n\n"
        f"Question:\n{question.strip()}\n\n"
        f'Answer using only the retrieved context. If missing, say: "{REFUSAL_MESSAGE}"'
    )
    client = Groq(api_key=key)
    resp = client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    ans = (resp.choices[0].message.content or "").strip() or REFUSAL_MESSAGE
    if REFUSAL_MESSAGE.lower() in ans.lower():
        return {
            "answer": REFUSAL_MESSAGE,
            "mode": "refusal",
            "grounded": True,
            "sources": [],
        }
    return {
        "answer": ans,
        "mode": "grounded",
        "grounded": True,
        "sources": retrieved_docs,
    }