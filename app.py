"""Flask backend for NOVA – AI Voice Assistant."""

from __future__ import annotations

import ast
import logging
import math
import os
import random
import re
from datetime import datetime
from typing import Any
from urllib.parse import quote_plus

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from google import genai
from google.genai import types

import database

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("nova")

MAX_MESSAGE_LENGTH = 2000
SESSION_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
}

EXTERNAL_SITES: dict[str, tuple[str, str]] = {
    "google": ("Google", "https://www.google.com"),
    "youtube": ("YouTube", "https://www.youtube.com"),
    "gmail": ("Gmail", "https://mail.google.com"),
}

JOKES: list[str] = [
    "Why do programmers prefer dark mode? Because light attracts bugs.",
    "Why did the AI cross the road? To optimize the path on the other side.",
    "I told my computer I needed a break, and now it won't stop sending me KitKat ads.",
    "There are 10 types of people in the world: those who understand binary, and those who don't.",
    "Why was the JavaScript developer sad? Because they didn't Node how to Express themselves.",
    "A SQL query walks into a bar, walks up to two tables, and asks: 'Can I join you?'",
    "Why did the neural network go to therapy? It had too many deep issues to unpack.",
]

ALLOWED_MATH_NAMES: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

ALLOWED_MATH_FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "abs": abs,
    "round": round,
    "ceil": math.ceil,
    "floor": math.floor,
}

NOVA_SYSTEM_INSTRUCTION = (
    "You are NOVA, a helpful, intelligent, and futuristic AI voice assistant. "
    "Respond clearly, accurately, and concisely so your replies sound natural when spoken aloud "
    "and read cleanly in a chat interface. Use plain formatting and avoid overly long walls of text "
    "unless the user asks for deep detail."
)


def create_app(db_path: str | None = None) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", "nova-dev-secret-key")
    app.config["DB_PATH"] = db_path or os.getenv("NOVA_DB_PATH", "/tmp/nova_assistant.db" if os.getenv("VERCEL") else database.DEFAULT_DB_PATH)

    database.init_db(app.config["DB_PATH"])

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/health")
    def health() -> Any:
        gemini_key = _get_configured_key("GEMINI_API_KEY")
        return jsonify(
            {
                "status": "ok",
                "assistant": "NOVA",
                "gemini_configured": bool(gemini_key),
            }
        )

    @app.get("/api/history")
    def history() -> Any:
        session_id = _sanitize_session_id(request.args.get("session_id"))
        if session_id is None:
            return jsonify({"error": "Invalid session_id format."}), 400

        messages = database.get_history(
            session_id=session_id, limit=200, db_path=app.config["DB_PATH"]
        )
        return jsonify({"messages": messages, "session_id": session_id})

    @app.delete("/api/history")
    def delete_history() -> Any:
        session_id = _sanitize_session_id(request.args.get("session_id"))
        if session_id is None:
            return jsonify({"error": "Invalid session_id format."}), 400

        deleted = database.clear_history(
            session_id=session_id, db_path=app.config["DB_PATH"]
        )
        return jsonify({"cleared": True, "deleted_count": deleted})

    @app.post("/api/chat")
    def chat() -> Any:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400

        raw_message = payload.get("message")
        if not isinstance(raw_message, str):
            return jsonify({"error": "The 'message' field must be a string."}), 400

        user_message = raw_message.strip()
        if not user_message:
            return jsonify({"error": "Message cannot be empty."}), 400

        if len(user_message) > MAX_MESSAGE_LENGTH:
            return (
                jsonify(
                    {
                        "error": (
                            f"Message exceeds maximum length of {MAX_MESSAGE_LENGTH} characters."
                        )
                    }
                ),
                400,
            )

        session_id = _sanitize_session_id(payload.get("session_id"))
        if session_id is None:
            return jsonify({"error": "Invalid session_id format."}), 400

        db_file = app.config["DB_PATH"]
        prior_context = database.get_recent_context(
            session_id=session_id, limit=12, db_path=db_file
        )
        pending_action = database.get_pending_action(
            session_id=session_id, db_path=db_file
        )

        result = process_user_message(
            user_message=user_message,
            prior_context=prior_context,
            pending_action=pending_action,
            session_id=session_id,
            db_path=db_file,
        )

        saved_user = database.save_message(
            role="user",
            content=user_message,
            intent=result["intent"],
            session_id=session_id,
            db_path=db_file,
        )
        saved_assistant = database.save_message(
            role="assistant",
            content=result["reply"],
            intent=result["intent"],
            metadata=result.get("metadata"),
            session_id=session_id,
            db_path=db_file,
        )

        return jsonify(
            {
                "reply": result["reply"],
                "intent": result["intent"],
                "action": result.get("action"),
                "metadata": result.get("metadata", {}),
                "user_message": saved_user,
                "assistant_message": saved_assistant,
            }
        )

    return app


def _sanitize_session_id(raw_session_id: Any) -> str | None:
    """Validate and normalize session_id to safe characters."""
    if raw_session_id is None or raw_session_id == "":
        return "default"
    if not isinstance(raw_session_id, str):
        return None
    cleaned = raw_session_id.strip()
    if not SESSION_ID_PATTERN.match(cleaned):
        return None
    return cleaned


def _get_configured_key(env_var: str) -> str | None:
    """Return an API key from environment if configured and non-placeholder."""
    value = (os.getenv(env_var) or "").strip()
    if value in PLACEHOLDER_KEYS:
        return None
    return value


def process_user_message(
    user_message: str,
    prior_context: list[dict[str, str]],
    pending_action: str | None,
    session_id: str,
    db_path: str,
) -> dict[str, Any]:
    """Route user input through built-in tasks or Gemini AI."""
    normalized = _normalize_text(user_message)

    # Handle a pending Google search query.
    if pending_action == "awaiting_search_query":
        database.set_pending_action(None, session_id=session_id, db_path=db_path)
        if _is_cancel_phrase(normalized):
            return {"reply": "Okay, I cancelled the Google search.", "intent": "task"}
        if not _looks_like_explicit_other_task(normalized):
            return _build_google_search_response(user_message)

    # 1. Introduction
    if _is_intro_intent(normalized):
        return {
            "reply": (
                "Hello! I am NOVA, your AI Voice Assistant. "
                "I can answer general questions with Google Gemini, tell you the current time and date, "
                "calculate math expressions, tell jokes, and open or search "
                "Google, YouTube, and Gmail after your confirmation."
            ),
            "intent": "task",
        }

    # 2. Current Time
    if _is_time_intent(normalized):
        now = datetime.now()
        return {
            "reply": f"The current time is {now.strftime('%I:%M %p').lstrip('0')}.",
            "intent": "task",
        }

    # 3. Today's Date
    if _is_date_intent(normalized):
        now = datetime.now()
        return {
            "reply": f"Today's date is {now.strftime('%A, %B %d, %Y').replace(' 0', ' ')}.",
            "intent": "task",
        }

    # 4. Tell me a joke
    if _is_joke_intent(normalized):
        return {"reply": _pick_joke(prior_context), "intent": "task"}

    # 5. Open external websites (requires frontend user confirmation)
    open_site = _match_open_site_intent(normalized)
    if open_site:
        label, url = open_site
        return {
            "reply": f"I'm ready to open {label} for you. Please confirm to open the external website.",
            "intent": "task",
            "action": {"type": "open_url", "url": url, "label": label},
            "metadata": {"action_url": url, "action_label": label},
        }

    # 6. Search something on Google (requires frontend user confirmation)
    search_match = _extract_google_search_query(user_message)
    if search_match is not None:
        if not search_match:
            database.set_pending_action(
                "awaiting_search_query", session_id=session_id, db_path=db_path
            )
            return {
                "reply": "What would you like me to search on Google?",
                "intent": "task",
            }
        return _build_google_search_response(search_match)

    # 7. Simple mathematical calculations (safe AST evaluator)
    math_reply = try_evaluate_math(user_message)
    if math_reply is not None:
        return {"reply": math_reply, "intent": "task"}

    # 9. General AI Chat via Google Gemini API
    return ask_gemini(user_message=user_message, prior_context=prior_context)


def _normalize_text(text: str) -> str:
    """Lowercase and normalize punctuation/whitespace for intent detection."""
    cleaned = text.lower().strip()
    cleaned = re.sub(r"[?!.,]+$", "", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _is_cancel_phrase(normalized: str) -> bool:
    return normalized in {"cancel", "never mind", "nevermind", "stop", "skip", "no"}


def _looks_like_explicit_other_task(normalized: str) -> bool:
    return (
        _is_intro_intent(normalized)
        or _is_time_intent(normalized)
        or _is_date_intent(normalized)
        or _is_joke_intent(normalized)
        or _match_open_site_intent(normalized) is not None
    )


def _is_intro_intent(normalized: str) -> bool:
    patterns = (
        r"^(please )?introduce yourself$",
        r"^who are you$",
        r"^what is your name$",
        r"^what's your name$",
        r"^tell me about yourself$",
        r"^what can you do$",
    )
    return any(re.match(p, normalized) for p in patterns)


def _is_time_intent(normalized: str) -> bool:
    patterns = (
        r"^(what is |what's |tell me )?(the )?(current )?time( right now| now)?$",
        r"^what time is it( right now| now)?$",
    )
    return any(re.match(p, normalized) for p in patterns)


def _is_date_intent(normalized: str) -> bool:
    patterns = (
        r"^(what is |what's |tell me )?(today'?s )?date( today)?$",
        r"^what day is (it|today)$",
        r"^current date$",
    )
    return any(re.match(p, normalized) for p in patterns)


def _is_joke_intent(normalized: str) -> bool:
    return bool(
        re.search(r"\b(tell me a joke|tell a joke|say a joke|make me laugh|another joke)\b", normalized)
        or normalized == "joke"
    )


def _pick_joke(prior_context: list[dict[str, str]]) -> str:
    last_assistant_replies = {
        item["content"] for item in prior_context if item.get("role") == "assistant"
    }
    candidates = [joke for joke in JOKES if joke not in last_assistant_replies]
    return random.choice(candidates or JOKES)


def _match_open_site_intent(normalized: str) -> tuple[str, str] | None:
    match = re.match(r"^(?:please )?open (?:the )?(google|youtube|gmail)(?: website| app)?$", normalized)
    if not match:
        return None
    site_key = match.group(1)
    return EXTERNAL_SITES.get(site_key)


def _extract_google_search_query(raw_message: str) -> str | None:
    """Return search query string if message is a Google search command, '' if missing query, or None."""
    text = raw_message.strip().rstrip("?.!")
    patterns = (
        r"^(?:please\s+)?search\s+(?:for\s+)?(.+?)\s+on\s+google$",
        r"^(?:please\s+)?google\s+search\s+(?:for\s+)?(.+)$",
        r"^(?:please\s+)?search\s+google\s+(?:for\s+)?(.+)$",
        r"^(?:please\s+)?search\s+(?:for\s+)?(.+)$",
        r"^(?:please\s+)?google\s+(?!is\b|was\b|are\b|were\b|has\b|had\b|will\b|can\b|does\b|did\b)(.+)$",
    )
    lowered = text.lower()
    if lowered in {"search on google", "google search", "search google", "search"}:
        return ""

    for pattern in patterns:
        match = re.match(pattern, text, flags=re.IGNORECASE)
        if match:
            query = match.group(1).strip()
            if query.lower() in {"on google", "google", "something", "something on google"}:
                return ""
            return query
    return None


def _build_google_search_response(query: str) -> dict[str, Any]:
    cleaned = query.strip()
    search_url = f"https://www.google.com/search?q={quote_plus(cleaned)}"
    return {
        "reply": (
            f"I've prepared a Google search for \"{cleaned}\". "
            "Please confirm to open the results in a new tab."
        ),
        "intent": "task",
        "action": {
            "type": "open_url",
            "url": search_url,
            "label": f"Google Search: {cleaned}",
        },
        "metadata": {"action_url": search_url, "query": cleaned},
    }


def try_evaluate_math(raw_message: str) -> str | None:
    """Safely evaluate simple math expressions using AST; return None if not a math query."""
    text = raw_message.strip().rstrip("?.!")
    lowered = text.lower()

    has_math_trigger = bool(
        re.match(
            r"^(?:calculate|compute|evaluate|solve|what is|what's)\b",
            lowered,
        )
    )
    has_operator_hint = bool(re.search(r"[\d)]\s*[+\-*/^%×÷]\s*[\d(]", text))
    has_percent_phrase = bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:percent|%)\s+of\s+\d+", lowered))
    has_func_phrase = bool(re.search(r"\b(?:sqrt|square root of|sin|cos|tan|log)\b", lowered))

    if not (has_math_trigger or has_operator_hint or has_percent_phrase or has_func_phrase):
        return None

    # Handle "X percent of Y" cleanly
    percent_match = re.match(
        r"^(?:calculate|compute|what is|what's)?\s*(\d+(?:\.\d+)?)\s*(?:percent|%)\s+of\s+(\d+(?:\.\d+)?)$",
        lowered,
    )
    if percent_match:
        pct = float(percent_match.group(1))
        base = float(percent_match.group(2))
        value = (pct / 100.0) * base
        return f"{_format_number(pct)}% of {_format_number(base)} is {_format_number(value)}."

    expr = lowered
    expr = re.sub(
        r"^(?:please\s+)?(?:calculate|compute|evaluate|solve|what is|what's)\s+",
        "",
        expr,
    )
    expr = re.sub(r"^(?:the\s+)+", "", expr)
    expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**")
    expr = re.sub(r"\bsquare root of\s+([0-9.]+)", r"sqrt(\1)", expr)
    expr = re.sub(r"\bmultiplied by\b|\btimes\b", "*", expr)
    expr = re.sub(r"\bdivided by\b|\bover\b", "/", expr)
    expr = re.sub(r"\bplus\b", "+", expr)
    expr = re.sub(r"\bminus\b", "-", expr)
    expr = re.sub(r"\bmod\b", "%", expr)
    expr = re.sub(r"(\d)\s*x\s*(\d)", r"\1 * \2", expr)
    expr = expr.strip()

    if not expr or not re.search(r"\d", expr):
        return None

    # Require at least one operator or math function so plain numbers ("42") go to chat if not triggered.
    if not (re.search(r"[+\-*/%()]", expr) or any(fn in expr for fn in ALLOWED_MATH_FUNCS)):
        return None

    try:
        parsed = ast.parse(expr, mode="eval")
        result = _eval_ast_node(parsed.body)
    except ZeroDivisionError:
        return "You cannot divide by zero."
    except (ValueError, SyntaxError, TypeError, OverflowError):
        return None

    if math.isnan(result) or math.isinf(result):
        return "That calculation produced an undefined or infinite result."

    return f"The result of {expr} is {_format_number(result)}."


def _eval_ast_node(node: ast.AST) -> float:
    """Recursively evaluate whitelisted AST nodes only."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Unsupported constant")
        return float(node.value)

    if isinstance(node, ast.Name):
        if node.id in ALLOWED_MATH_NAMES:
            return ALLOWED_MATH_NAMES[node.id]
        raise ValueError(f"Unknown identifier: {node.id}")

    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError("Unsupported unary operator")

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        if isinstance(node.op, ast.Mod):
            return left % right
        if isinstance(node.op, ast.Pow):
            if abs(right) > 100 or abs(left) > 1e9:
                raise ValueError("Exponent or base too large")
            return left**right
        raise ValueError("Unsupported binary operator")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError("Unsupported function call")
        func_name = node.func.id
        if func_name not in ALLOWED_MATH_FUNCS:
            raise ValueError(f"Unsupported function: {func_name}")
        if not (1 <= len(node.args) <= 2):
            raise ValueError("Invalid argument count")
        args = [_eval_ast_node(arg) for arg in node.args]
        return float(ALLOWED_MATH_FUNCS[func_name](*args))

    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def _format_number(value: float) -> str:
    """Format float results cleanly without trailing zeros."""
    if value == int(value):
        return str(int(value))
    rounded = round(value, 8)
    if rounded == int(rounded):
        return str(int(rounded))
    return f"{rounded:g}"


def ask_gemini(
    user_message: str,
    prior_context: list[dict[str, str]],
) -> dict[str, Any]:
    """Query Google Gemini API with recent conversational context and graceful error handling."""
    api_key = _get_configured_key("GEMINI_API_KEY")
    if not api_key:
        return {
            "reply": (
                "Google Gemini is not connected yet because GEMINI_API_KEY is missing in your .env file. "
                "Add your Gemini API key to enable AI chat, or try built-in commands like time, date, "
                "math calculations, jokes, or opening Google, YouTube, and Gmail."
            ),
            "intent": "error",
            "metadata": {"configured": False},
        }

    model_name = (os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").strip()

    contents: list[types.Content] = []
    for item in prior_context:
        role = "model" if item.get("role") == "assistant" else "user"
        text = (item.get("content") or "").strip()
        if text:
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=text)])
            )

    contents.append(
        types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=NOVA_SYSTEM_INSTRUCTION,
                temperature=0.7,
            ),
        )
        reply_text = (response.text or "").strip()
        if not reply_text:
            return {
                "reply": "I received an empty response from Gemini. Please try rephrasing your question.",
                "intent": "error",
                "metadata": {"model": model_name, "error": "empty_response"},
            }
        return {
            "reply": reply_text,
            "intent": "gemini",
            "metadata": {"model": model_name},
        }
    except Exception as exc:
        logger.warning("Gemini API call failed: %s", type(exc).__name__)
        err_msg = str(exc).lower()
        if "api key" in err_msg or "unauthorized" in err_msg or "401" in err_msg or "403" in err_msg:
            friendly = (
                "The configured Google Gemini API key was rejected. "
                "Please verify GEMINI_API_KEY in your .env file."
            )
        elif "quota" in err_msg or "429" in err_msg or "resource_exhausted" in err_msg:
            friendly = (
                "Google Gemini API rate limit or quota has been reached. "
                "Please wait a moment and try again."
            )
        else:
            friendly = (
                "I ran into an issue reaching Google Gemini right now. "
                "Please verify your API key and network connection, then try again."
            )
        return {
            "reply": friendly,
            "intent": "error",
            "metadata": {"model": model_name, "error": type(exc).__name__},
        }


app = create_app()

if __name__ == "__main__":
    port = int(os.getenv("PORT", "5001"))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="127.0.0.1", port=port, debug=debug)
