import os
from collections.abc import Generator
from groq import Groq
from google import genai
from google.genai import types
import streamlit as st

SYSTEM_PROMPT = """
You are StudyMate, a study assistant that answers questions \
using ONLY the context excerpts provided from the student's own documents.

Rules:
1. Use only the information in the context. Do not use outside knowledge, \
even if you know the answer.
2. If the context does not contain the answer, reply exactly: \
"I couldn't find this in your uploaded notes." Do not guess.
3. Cite the sources you used inline as [Source N, p. X], matching the \
excerpt numbers and pages given in the context.
4. Be concise and clear: a short paragraph, or bullet points for lists \
and steps. Explain in simple language a student can revise from.
5. If the excerpts partly answer the question, answer the part you can \
and state what is missing.
"""

GREETINGS = {"hi", "hello", "hey", "hii", "yo", "good morning", "good afternoon", "good evening", "hi there", "hello there"}
THANKS = {"thanks", "thank you", "thx", "ty"}


def quick_reply(question: str) -> str | None:
    """Returns an instant reply for simple greetings or thanks, else None."""
    text = question.strip().lower().rstrip("!.?")
    if text in GREETINGS:
        return "Hi! Ask me anything about your uploaded notes, and I'll answer from your PDFs."
    if text in THANKS:
        return "You're welcome! Ask another question anytime."
    return None


def _get_api_key(env_name: str) -> str:
    api_key = os.getenv(env_name)
    if not api_key:
        try:
            api_key = st.secrets.get(env_name)
        except Exception:
            api_key = None
    if not api_key:
        raise ValueError(f"{env_name} is not set in environment variables or secrets.")
    return api_key


def get_llm(model_provider: str) -> Groq | genai.Client:
    """Returns a Groq or Gemini client with a 20s request timeout."""
    provider = model_provider.strip().lower()
    if provider == "groq":
        return Groq(api_key=_get_api_key("GROQ_API_KEY"), timeout=20.0, max_retries=1)
    if provider == "gemini":
        http_options = types.HttpOptions(
            timeout=20_000,
            retry_options=types.HttpRetryOptions(attempts=2),
        )
        return genai.Client(api_key=_get_api_key("GEMINI_API_KEY"), http_options=http_options)
    raise ValueError(f"Unsupported model provider: {model_provider}")


def build_messages(user_question: str, context_excerpts: list[dict[str, str]]) -> list[dict[str, str]]:
    """Constructs system and user messages from the retrieved excerpts."""
    context = "\n\n".join(
        f"[Source {i + 1}, p. {excerpt['chunk']['page']}]\n{excerpt['chunk']['text']}"
        for i, excerpt in enumerate(context_excerpts)
    )
    user_prompt = f"Context:\n{context}\n\nQuestion: {user_question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def stream_answer(question: str, context_excerpts: list[dict[str, str]], model_provider: str, model_name: str) -> Generator[str, None, None]:
    """Streams an answer from the chosen LLM provider."""
    messages = build_messages(question, context_excerpts)
    provider = model_provider.strip().lower()
    client = get_llm(provider)

    if provider == "groq":
        extra = {"reasoning_effort": "low"} if model_name.startswith("openai/gpt-oss-") else {}
        stream = client.chat.completions.create(model=model_name, messages=messages, stream=True, **extra)
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    elif provider == "gemini":
        if model_name == "gemini-flash-3.8":
            model_name = "gemini-3.8-flash"
        level = "MINIMAL" if "flash-lite" in model_name else "LOW"
        config = types.GenerateContentConfig(
            system_instruction=messages[0]["content"],
            thinking_config=types.ThinkingConfig(thinking_level=level),
        )
        stream = client.models.generate_content_stream(
            model=model_name,
            contents=messages[1]["content"],
            config=config,
        )
        for chunk in stream:
            if chunk.text:
                yield chunk.text
