# NOVA – AI Voice Assistant

NOVA is a futuristic web-based AI voice assistant built with **Python Flask**, **Google Gemini API**, **SQLite**, **Web Speech API**, and **SpeechSynthesis API**. It listens to voice commands, processes natural language queries, speaks responses aloud, executes everyday tasks, and persists chat history in a local SQLite database.

---

## Features

- **Voice Input (Web Speech API)**
  - Large animated microphone button with pulsing rings and live waveform visualizer.
  - Real-time speech-to-text recognition with interim transcript preview.
  - Full text input fallback with keyboard shortcuts (`Enter` to send, `Shift + Enter` for newline).
- **AI Chat (Google Gemini API)**
  - Powered by the official `google-genai` Python SDK on the Flask backend.
  - Maintains multi-turn conversational context using recent history stored in SQLite.
  - Graceful handling of missing API keys, rate limits, and network errors.
- **Voice Output (SpeechSynthesis API)**
  - Automatically speaks assistant responses aloud.
  - Mute/unmute toggle, immediate stop-speaking button, and per-message **Speak** replay button.
  - System voice selector populated from available OS/browser voices.
- **Built-in Task Execution**
  - Current time (`What is the current time?`)
  - Today's date (`What is today's date?`)
  - Open Google, YouTube, and Gmail (with explicit confirmation dialog)
  - Search Google (`Search Python tutorials on Google`)
  - Safe AST-based mathematical calculator (`Calculate 25 * 4 + 10`, `What is 15 percent of 200?`, `Calculate sqrt(144)`)
  - Jokes (`Tell me a joke`)
  - Assistant introduction (`Introduce yourself`)
- **Chat History & Futuristic Dashboard**
  - Conversations stored persistently in SQLite (`nova_assistant.db`).
  - Clear History button with confirmation modal.
  - Dark & Light mode toggle with blue/purple futuristic gradients.
  - Live assistant status indicator: **Idle**, **Listening**, **Thinking**, **Speaking**.
  - Responsive layout for desktop and mobile screens.

---

## Project Structure

```text
NOVA-AI-Assistant/
├── app.py                  # Flask server, task router, safe math, Gemini integration
├── database.py             # SQLite initialization and conversation persistence helpers
├── requirements.txt        # Python package dependencies
├── .env.example            # Environment variable template
├── .gitignore              # Git ignore rules (.env, venv, *.db, caches)
├── test_nova.py            # Automated pytest suite
├── templates/
│   └── index.html          # Main dashboard HTML template
├── static/
│   ├── css/
│   │   └── style.css       # Futuristic dark/light themes, animations, responsive styles
│   └── js/
│       └── script.js       # Web Speech API, SpeechSynthesis, waveform canvas, API client
└── README.md               # Setup and usage documentation
```

---

## Security Practices

- API keys (`GEMINI_API_KEY`) are stored exclusively in backend environment variables (`.env`) and never exposed to frontend JavaScript.
- Strict server-side input validation (type, length, and `session_id` checks).
- Parameterized SQLite queries prevent SQL injection.
- Safe AST mathematical evaluator replaces `eval()`, preventing arbitrary code execution.
- No shell command execution (`os.system` / `subprocess` are never used).
- Explicit user confirmation modal is required before opening any external website.
- HTML escaping prevents XSS in rendered chat messages.

---

## How to Run on macOS

### 1. Prerequisites
- **macOS** with **Python 3.10+** installed (verify with `python3 --version`).
- A modern browser with Web Speech API support (**Google Chrome**, **Microsoft Edge**, or **Safari**).
- *(Optional for AI chat)* A **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey).

### 2. Navigate to the Project Folder
```bash
cd /Users/prahladkumar/Downloads/NOVA-AI-Assistant
```

### 3. Create and Activate a Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables
Copy `.env.example` to `.env` and add your API keys:
```bash
cp .env.example .env
```
Open `.env` in your editor and set:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
FLASK_SECRET_KEY=change-this-to-a-random-string
FLASK_DEBUG=false
PORT=5001
NOVA_DB_PATH=nova_assistant.db
```
> **Note for macOS users:** Port `5001` is used by default instead of `5000` because macOS AirPlay Receiver often occupies port `5000`.

### 6. Start the Flask Server
```bash
python app.py
```

### 7. Open NOVA in Your Browser
Visit:
```text
http://127.0.0.1:5001
```
When using voice input for the first time, allow **Microphone Access** when prompted by macOS / your browser.

---

## Running Automated Tests

To verify all backend routes, task commands, math safety, Gemini error handling, and SQLite persistence:

```bash
./venv/bin/pytest -v
```

---

## Example Commands to Try

- `"Introduce yourself"`
- `"What is the current time?"`
- `"What is today's date?"`
- `"Calculate 25 * 14 + 50"`
- `"What is 15 percent of 200?"`
- `"Tell me a joke"`
- `"Open Google"`, `"Open YouTube"`, `"Open Gmail"`
- `"Search Python Flask tutorials on Google"`
- `"Explain how black holes form"` *(uses Google Gemini)*

## Vercel deployment
Use Flask preset and default build settings. Set GEMINI_API_KEY and NOVA_DB_PATH=/tmp/nova_assistant.db. SQLite history is temporary on Vercel.
