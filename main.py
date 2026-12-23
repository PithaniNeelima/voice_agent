"""Week 4: the complete local voice agent.

    python main.py                      # hands-free conversation
    python main.py --mode push_to_talk  # press Enter before each question
    python main.py --mode wake          # say "Hey Jarvis, ..." first
    python main.py --text               # type instead of talking (no mic needed)
    python main.py --fresh              # start without the saved memory
    python main.py --no-voice           # print answers only, don't speak

Say "goodbye" to quit, or "forget everything" to clear the memory.
Ctrl+C while it's talking = interrupt. Ctrl+C while it's listening = quit.
"""

import argparse

import config
from agent.latency import TurnLog
from agent.listeners import MicListener, TextListener
from agent.logging_setup import setup_logging
from agent.voice_agent import VoiceAgent
from llm.exceptions import LLMError
from llm.memory import ConversationMemory
from llm.ollama_client import OllamaClient
from llm.prompts import build_system_prompt
from stt.exceptions import STTError
from stt.whisper_stt import WhisperSTT
from tts.exceptions import TTSError
from tts.piper_tts import PiperTTS
from tts.speaker import Speaker
from wakeword.detector import WakePhraseDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local voice agent")
    parser.add_argument("--mode", choices=["conversation", "push_to_talk", "wake"],
                        default=config.AGENT_MODE)
    parser.add_argument("--text", action="store_true", help="type instead of talking")
    parser.add_argument("--no-voice", action="store_true", help="don't speak the answers")
    parser.add_argument("--fresh", action="store_true", help="ignore the saved memory")
    parser.add_argument("--debug", action="store_true",
                        help="write DEBUG lines to the log and show log lines on screen")
    return parser.parse_args()


def build_agent(args, log) -> VoiceAgent | None:
    """Create and check every part. Returns None if a required part is missing."""
    # --- Brain (required) ---
    llm = OllamaClient()
    print(f"🧠 Checking Ollama and model '{llm.model}'...")
    try:
        llm.check()
        print(f"   Model loaded in {llm.preload():.1f}s")
    except LLMError as exc:
        print(f"   Error: {exc}")
        log.error("Startup failed: %s", exc)
        return None

    # --- Ears (required unless typing) ---
    if args.text:
        listener = TextListener()
    else:
        # Whisper often mishears names. Hinting the wake phrase helps it spell it right.
        prompt = config.WHISPER_INITIAL_PROMPT
        if args.mode == "wake" and not prompt:
            prompt = ", ".join(p.title() for p in config.WAKE_PHRASES) + "."
        stt = WhisperSTT(initial_prompt=prompt)
        print(f"👂 Loading Whisper '{stt.model_size}'...")
        try:
            stt.load()
            print(f"   Ready in {stt.load_seconds:.1f}s")
        except STTError as exc:
            print(f"   Error: {exc}\n   Tip: use --text to type instead.")
            log.error("Startup failed: %s", exc)
            return None
        listener = MicListener(stt, push_to_talk=(args.mode == "push_to_talk"))

    # --- Mouth (optional: falls back to text only) ---
    speaker = None
    if not args.no_voice:
        tts = PiperTTS()
        print(f"🔊 Loading Piper voice '{tts.voice_name}'...")
        try:
            tts.load()
            speaker = Speaker(tts)
            print(f"   Ready in {tts.load_seconds:.1f}s")
        except TTSError as exc:
            print(f"   Voice not available, answers will be text only.\n   {exc}")
            log.warning("No voice: %s", exc)

    # --- Memory ---
    memory = ConversationMemory(build_system_prompt(), max_turns=config.MEMORY_MAX_TURNS,
                                max_chars=config.MEMORY_MAX_CHARS)
    memory_path = config.MEMORY_FILE if config.REMEMBER_BETWEEN_SESSIONS else None
    if memory_path and memory_path.exists() and not args.fresh:
        try:
            memory.load(memory_path)
            print(f"💾 Remembered {memory.turns} turn(s) from last time (use --fresh to start clean)")
        except (OSError, ValueError) as exc:
            print(f"   Could not read saved memory, starting fresh: {exc}")
            log.warning("Memory load failed: %s", exc)

    wake = None
    if args.mode == "wake" and not args.text:
        wake = WakePhraseDetector(config.WAKE_PHRASES, threshold=config.WAKE_MATCH_THRESHOLD)

    return VoiceAgent(listener, llm, memory, speaker=speaker, wake=wake,
                      turn_log=TurnLog(config.TURN_LOG_FILE), memory_path=memory_path)


def print_instructions(args) -> None:
    print("\n" + "=" * 50)
    if args.text:
        print("Type your questions.")
    elif args.mode == "wake":
        print(f'Start with "{config.WAKE_PHRASES[0].title()}", e.g. '
              f'"{config.WAKE_PHRASES[0].title()}, what is a black hole?"')
    elif args.mode == "push_to_talk":
        print("Press Enter, then speak.")
    else:
        print("Just talk. Wait for the beep, stay quiet for a moment, then speak.")
    print('Say "goodbye" to quit, "forget everything" to clear memory.')
    print("Ctrl+C while I'm talking = interrupt. Ctrl+C while I'm listening = quit.")
    print("=" * 50)


def main() -> None:
    args = parse_args()
    log = setup_logging(config.LOGS_DIR, "DEBUG" if args.debug else config.LOG_LEVEL,
                        console_level="INFO" if args.debug else None)
    log.info("Starting: %s", vars(args))

    try:
        agent = build_agent(args, log)
    except KeyboardInterrupt:
        print("\nCancelled.")
        return
    if agent is None:
        return
    print_instructions(args)
    try:
        agent.run()
    except EOFError:
        pass  # input ended (e.g. piped text); run() already shut down cleanly
    except Exception:
        # Anything unexpected: keep the full traceback in the log file for debugging.
        log.exception("Agent crashed")
        print(f"The agent crashed. Details are in {config.LOGS_DIR / 'agent.log'}")
        agent.shutdown()
    print("Bye!")


if __name__ == "__main__":
    main()
