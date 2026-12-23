"""Week 3 mini project: type a question -> local LLM answers -> Piper speaks it.

Before running:
    1. Install Ollama from https://ollama.com and download a model:
         ollama pull llama3.2:3b
    2. Download a Piper voice:
         python -m piper.download_voices en_US-lessac-medium --download-dir voices

Run from the project folder:
    python ask.py
"""

import time
from datetime import datetime
from pathlib import Path

import config
from llm.exceptions import LLMError
from llm.memory import ConversationMemory
from llm.ollama_client import ChatStats, OllamaClient
from llm.prompts import build_system_prompt
from tts.exceptions import TTSError
from tts.piper_tts import PiperTTS
from tts.speaker import Speaker
from tts.text_cleaner import SentenceBuffer

HELP = """Type a question and press Enter. Commands:
  /voice        turn speaking on or off
  /clear        forget the conversation
  /history      show what the model remembers
  /stats        show timing details for the last answer
  /say TEXT     speak some text with Piper (no LLM)
  /save         save the conversation to conversations/
  /help         show this help
  /quit         exit
Press Ctrl+C while it's answering to stop it."""


class App:
    def __init__(self):
        self.client = OllamaClient()
        self.memory = ConversationMemory(build_system_prompt(),
                                         max_turns=config.MEMORY_MAX_TURNS,
                                         max_chars=config.MEMORY_MAX_CHARS)
        self.tts = PiperTTS()
        self.speaker: Speaker | None = None
        self.voice_on = config.SPEAK_ANSWERS
        self.last_stats: ChatStats | None = None
        self.last_first_audio: float | None = None

    # ----- startup -----

    def start(self) -> bool:
        print(f"Checking Ollama ({self.client.base_url}) and model '{self.client.model}'...")
        try:
            self.client.check()
            print("Loading the model into memory...")
            print(f"Model ready in {self.client.preload():.1f}s.")
        except LLMError as exc:
            print(f"Error: {exc}")
            return False

        try:
            self.tts.load()
            self.speaker = Speaker(self.tts)
            print(f"Voice '{self.tts.voice_name}' ready ({self.tts.sample_rate} Hz).")
        except TTSError as exc:
            print(f"Voice not available, answers will be text only.\n  {exc}")
            self.voice_on = False
        return True

    # ----- one question -----

    def ask(self, question: str) -> None:
        self.memory.add_user(question)
        speaking = self.voice_on and self.speaker is not None
        buffer = SentenceBuffer(max_chars=config.SENTENCE_MAX_CHARS)
        if speaking:
            self.speaker.reset_timer()

        def on_token(piece: str) -> None:
            print(piece, end="", flush=True)
            if speaking:
                for sentence in buffer.add(piece):
                    self.speaker.say(sentence)  # starts speaking while the LLM keeps writing

        start = time.perf_counter()
        print("AI: ", end="", flush=True)
        try:
            result = self.client.chat(self.memory.messages(), on_token=on_token)
        except KeyboardInterrupt:
            if speaking:
                self.speaker.stop()
            self.memory.discard_last_user()
            print("\n(stopped)")
            return
        except LLMError:
            self.memory.discard_last_user()
            print()
            raise
        print()

        self.memory.add_assistant(result.text)
        self.last_stats = result.stats
        self.last_first_audio = None

        if speaking:
            for sentence in buffer.flush():
                self.speaker.say(sentence)
            try:
                self.speaker.wait()
            except KeyboardInterrupt:
                self.speaker.stop()
                print("(stopped speaking)")
            if self.speaker.first_audio_at:
                self.last_first_audio = self.speaker.first_audio_at - start
            for err in self.speaker.errors:
                print(f"  Warning: {err}")

        self.print_short_stats()

    # ----- output helpers -----

    def print_short_stats(self) -> None:
        s = self.last_stats
        parts = []
        if s.first_token_seconds is not None:
            parts.append(f"first word {s.first_token_seconds:.2f}s")
        if self.last_first_audio is not None:
            parts.append(f"first audio {self.last_first_audio:.2f}s")
        parts.append(f"{s.tokens_per_second:.1f} tokens/s")
        parts.append(f"total {s.total_seconds:.2f}s")
        print(f"  [{' | '.join(parts)}]")

    def print_stats(self) -> None:
        s = self.last_stats
        if s is None:
            print("No answer yet.")
            return
        print(f"Model:              {s.model}")
        print(f"Prompt tokens:      {s.prompt_tokens}  (read in {s.prompt_seconds:.2f}s)")
        print(f"Answer tokens:      {s.answer_tokens}  (written in {s.answer_seconds:.2f}s)")
        print(f"Speed:              {s.tokens_per_second:.1f} tokens/s")
        print(f"Model load time:    {s.load_seconds:.2f}s  (0 = was already loaded)")
        if s.first_token_seconds is not None:
            print(f"Time to first word: {s.first_token_seconds:.2f}s")
        if self.last_first_audio is not None:
            print(f"Time to first audio:{self.last_first_audio:6.2f}s")
        print(f"Total time:         {s.total_seconds:.2f}s")
        print(f"Memory:             {self.memory.turns} turn(s), {self.memory.total_chars()} chars")

    def print_history(self) -> None:
        if not self.memory.history:
            print("(empty)")
        for m in self.memory.history:
            who = "You" if m["role"] == "user" else "AI "
            print(f"{who}: {m['content']}")

    # ----- commands -----

    def handle_command(self, line: str) -> bool:
        """Returns False when the app should quit."""
        command, _, arg = line.partition(" ")
        command = command.lower()
        if command in ("/quit", "/exit"):
            return False
        if command == "/help":
            print(HELP)
        elif command == "/voice":
            if self.speaker is None:
                print("No voice loaded. See the message at startup.")
            else:
                self.voice_on = not self.voice_on
                print(f"Voice {'on' if self.voice_on else 'off'}.")
        elif command == "/clear":
            self.memory.clear()
            print("Conversation forgotten.")
        elif command == "/history":
            self.print_history()
        elif command == "/stats":
            self.print_stats()
        elif command == "/say":
            if self.speaker is None:
                print("No voice loaded.")
            elif arg.strip():
                self.speaker.say(arg)
                self.speaker.wait()
                print(f"  [made in {self.tts.last_synth_seconds:.2f}s]")
            else:
                print("Usage: /say Hello there")
        elif command == "/save":
            path = config.CONVERSATIONS_DIR / f"chat_{datetime.now():%Y%m%d_%H%M%S}.json"
            print(f"Saved to {self.memory.save(path)}")
        else:
            print("Unknown command. Type /help")
        return True

    def run(self) -> None:
        if not self.start():
            return
        print("\n" + HELP)
        while True:
            try:
                line = input("\nYou: ").strip()
            except KeyboardInterrupt:
                print()
                continue
            if not line:
                continue
            try:
                if line.startswith("/"):
                    if not self.handle_command(line):
                        break
                else:
                    self.ask(line)
            except (LLMError, TTSError) as exc:
                print(f"Error: {exc}")
        if self.speaker:
            self.speaker.close()
        print("Bye!")


if __name__ == "__main__":
    try:
        App().run()
    except EOFError:
        print("\nBye!")
