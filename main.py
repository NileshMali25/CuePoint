import re
import sys

from dotenv import load_dotenv
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_decisions, extract_questions
from core.rag_engine import build_rag_chain, load_rag_chain, ask_question
load_dotenv()


def _print_summary(summary: str) -> None:
    use_color = sys.stdout.isatty()

    def emphasize(match: re.Match[str]) -> str:
        text = match.group(1)
        return f"\033[1m{text}\033[0m" if use_color else text

    for line in summary.splitlines():
        heading = re.match(r"^#{1,3}\s+(.+)$", line.strip())
        if heading:
            title = heading.group(1)
            if use_color:
                print(f"\n\033[1;36m{title}\033[0m")
            else:
                print(f"\n{title}\n{'=' * len(title)}")
        elif line.strip():
            print(re.sub(r"\*\*(.+?)\*\*", emphasize, line))
        else:
            print()


def run_pipeline(source: str,language:str="english") -> dict:
    # Step 1: Process input (download or convert and chunk audio)
    chunks = process_input(source)

    # Step 2: Transcribe each chunk
    transcript = transcribe_all(chunks, language=language)

    # Step 3: Summarize the transcript
    summary = summarize(transcript)

    # Step 4: Generate a title for the meeting
    title = generate_title(transcript)

    # Step 5: Extract actionable items, decisions, and questions
    action_items = extract_action_items(transcript)
    decisions = extract_decisions(transcript)
    questions = extract_questions(transcript)

    # Step 6: Build RAG chain for question answering
    rag_chain = build_rag_chain(transcript)

    return {
        "title": title,
        "summary": summary,
        "action_items": action_items,
        "decisions": decisions,
        "questions": questions,
        "rag_chain": rag_chain,
    }
    
if __name__ == "__main__":
    # CLI entry point
    source = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (english/hinglish): ").strip() or "english"
    result = run_pipeline(source, language)

    print("\n" + "=" * 60)
    print("CuePoint | Video Insights")
    print(f"📌 Title: {result['title']}")
    print("\n📋 Summary:")
    _print_summary(result["summary"])
    print(f"\n✅ Action Items:\n{result['action_items']}")
    print(f"\n🔑 Key Decisions:\n{result['decisions']}")
    print(f"\n❓ Open Questions:\n{result['questions']}")
    print("=" * 60)

    # Phase 2 — Chat with your meeting via RAG
    print("\n💬 Chat with your meeting (type 'exit' to quit)\n")
    rag_chain = result["rag_chain"]
    while True:
        question = input("You: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            print("👋 Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(rag_chain, question)
        print(f"\n🤖 Assistant: {answer}\n")