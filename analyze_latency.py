"""Summarize the timings saved in logs/turns.jsonl.

    python analyze_latency.py            # all turns
    python analyze_latency.py --last 20  # only the latest 20 turns
"""

import argparse

import config
from agent.latency import TurnLog, format_summary, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description="Show voice agent latency stats.")
    parser.add_argument("--last", type=int, default=None, help="only the latest N turns")
    parser.add_argument("--file", default=config.TURN_LOG_FILE)
    args = parser.parse_args()

    turns = TurnLog(args.file).read()
    if args.last:
        turns = turns[-args.last:]
    if not turns:
        print(f"No turns logged yet in {args.file}. Run main.py and talk to the agent first.")
        return

    ok = [t for t in turns if not t.get("error")]
    failed = len(turns) - len(ok)
    print(f"Turns: {len(turns)} ({len(ok)} ok, {failed} failed or interrupted)\n")
    print(format_summary(summarize(ok)))

    # Where does the time go? Average of each part of "first audio".
    parts = [t for t in ok if t.get("first_audio") is not None and t.get("llm_first_token") is not None]
    if parts:
        n = len(parts)
        stt = sum(t.get("stt_seconds") or 0 for t in parts) / n
        llm = sum(t["llm_first_token"] for t in parts) / n
        first_audio = sum(t["first_audio"] for t in parts) / n
        rest = max(first_audio - stt - llm, 0.0)
        print("\nWhere the wait comes from (average):")
        print(f"  Silence wait (VAD)       {config.SILENCE_SECONDS:5.2f}s  (setting: SILENCE_SECONDS)")
        print(f"  Speech-to-text           {stt:5.2f}s")
        print(f"  LLM first word           {llm:5.2f}s")
        print(f"  First sentence + TTS     {rest:5.2f}s")
        print(f"  ------------------------------")
        print(f"  You wait about           {config.SILENCE_SECONDS + first_audio:5.2f}s after you stop talking")

    errors = [t for t in turns if t.get("error") and t["error"] != "interrupted"]
    if errors:
        print("\nRecent errors:")
        for t in errors[-5:]:
            print(f"  {t['time']}  {t['error']}")


if __name__ == "__main__":
    main()
