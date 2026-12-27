# CuePoint

CuePoint turns video and audio recordings into searchable meeting notes.

**Live demo:** [cuepoint-ceue.onrender.com](https://cuepoint-ceue.onrender.com/)

## Screenshots

### Landing page

![CuePoint landing page](docs/images/cuepoint-home.png)

### Video analysis and chat

![CuePoint video analysis and chat workspace](docs/images/cuepoint-workspace.png)

## Features

- Process YouTube links and uploaded audio/video recordings.
- Transcribe English audio locally with OpenAI Whisper.
- Transcribe Hinglish audio with Sarvam AI and translate it to English.
- Generate a structured summary with highlighted takeaways.
- Extract action items, decisions, and open questions.
- Ask follow-up questions about the transcript using retrieval-augmented generation (RAG).

## Tech stack

- **API and web server:** Python, FastAPI, Uvicorn
- **Transcription:** OpenAI Whisper, Sarvam AI
- **LLM:** Groq API via LangChain
- **Audio/video:** yt-dlp, pydub, FFmpeg
- **Search and embeddings:** ChromaDB, Sentence Transformers
- **Frontend:** HTML, CSS, JavaScript
- **Deployment:** Docker, Render

## Requirements

- Python 3.11 recommended
- FFmpeg installed and available on `PATH` for local audio/video processing
- A Groq API key
- A Sarvam API key for Hinglish transcription

## Local setup

In PowerShell, from the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
SARVAM_API_KEY=your_sarvam_api_key
WHISPER_MODEL=small
```

`SARVAM_API_KEY` is only needed for Hinglish transcription. Keep `.env` private and never commit real API keys.

### Run the web app

```powershell
python -m uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

### Run the command-line app

```powershell
python main.py
```

## Docker

Build and run the container from the project root:

```powershell
docker build -t cuepoint .
docker run --rm -p 8000:10000 --env-file .env -v cuepoint-downloads:/app/downloads -v cuepoint-vectors:/app/vector_db cuepoint
```

Then open [http://localhost:8000](http://localhost:8000).

## Deploy on Render

1. Connect this GitHub repository to a new Render **Web Service**.
2. Select **Docker** as the runtime so Render builds the included `Dockerfile`.
3. Add `GROQ_API_KEY` in the Render environment settings. Add `SARVAM_API_KEY` if you want Hinglish transcription.
4. Deploy and open the service URL.

The app currently stores job state in memory and writes generated files and the vector index locally. Render's default filesystem is ephemeral, so local generated data may not survive restarts.
