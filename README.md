# Local Voice Agent — Week 4: The Complete Voice Assistant

This is the final week of my 4-week project to build a **voice assistant that runs fully on my own computer**. No cloud, no API keys, no data leaving my laptop.

**It's done.** I can now just talk to my computer and it talks back:

1. I speak.
2. It notices when I stop talking.
3. It turns my speech into text (Whisper).
4. It thinks of an answer (a local LLM with Ollama).
5. It speaks the answer out loud (Piper), starting before the full answer is even written.
6. Then it listens again.

It remembers the conversation, even after I restart it. It can wait for a wake phrase like **"Hey Jarvis"**. It keeps working when something goes wrong, writes a log of everything it does, and measures how long each step takes, so I know exactly where the waiting time comes from.

---

## Table of Contents

- [The 4-Week Journey](#the-4-week-journey)
- [What I Learned This Week](#what-i-learned-this-week)
- [How It All Fits Together](#how-it-all-fits-together)
- [The Agent Loop](#the-agent-loop)
- [Three Ways to Listen](#three-ways-to-listen)
- [Voice Commands](#voice-commands)
- [Memory That Survives a Restart](#memory-that-survives-a-restart)
- [Error Handling](#error-handling)
- [Logging](#logging)
- [Latency: Where Does the Waiting Time Go?](#latency-where-does-the-waiting-time-go)
- [The Echo Problem](#the-echo-problem)
- [Project Structure](#project-structure)
- [What Each New File Does](#what-each-new-file-does)
- [Setup](#setup)
- [How to Use It](#how-to-use-it)
- [My Results](#my-results)
- [Running the Tests](#running-the-tests)
- [Settings You Can Change](#settings-you-can-change)
- [Problems and How to Fix Them](#problems-and-how-to-fix-them)
- [Small Experiments to Try](#small-experiments-to-try)
- [What I'd Build Next](#what-id-build-next)
- [Looking Back](#looking-back)

---

## The 4-Week Journey

| Week | Topic | What I built | Write-up |
|------|-------|--------------|----------|
| 1 | Python + Audio | Mic recorder and playback tester | [WEEK1.md](docs/WEEK1.md) |
| 2 | Speech Recognition | Voice-to-text note taker | [WEEK2.md](docs/WEEK2.md) |
| 3 | Local LLM + Text-to-Speech | Type a question, hear the answer | [WEEK3.md](docs/WEEK3.md) |
| **4** | **Putting it all together** | **The complete voice agent (this page)** | |

Each week built on the one before. This week, I didn't need **any new Python packages**. Everything came from the parts I'd already built. The work was all about connecting them well, and making the result reliable.

---

## What I Learned This Week

- **Integrating components:** connecting separate parts so they work as one, without tangling them together
- **The agent loop:** listen → understand → think → speak → repeat, with clear decisions at each step
- **Dependency injection:** passing parts in from outside, so they're easy to swap and test
- **Memory** that is saved to a file and loaded again after a restart
- **Error handling:** which errors to retry, which to skip, and when to give up
- **Logging:** the difference between messages for the user (`print`) and records for the developer (`logging`)
- **Latency measurement:** timing every step, saving the numbers, and working out averages, medians, and percentiles
- **Wake phrase detection** with fuzzy text matching
- **Half-duplex audio:** why the agent must not listen while it's speaking

---

## How It All Fits Together

```
                     ┌───────────────────────────────────────────────┐
                     │                 VoiceAgent                    │
                     │           (agent/voice_agent.py)              │
                     │                                               │
   User(Speech) ──► Listener ──┼──► wake phrase? ──► command? ──► LLM ──► Speaker ──┼──► User(Speech)
         (ears)      │     (wakeword/)    (commands)  (brain)  (mouth) │
                     │                                   ▲            │
                     │                                   │            │
                     │                                Memory          │
                     │                           (saved to a file)    │
                     │                                               │
                     │   Every turn ──► logs/agent.log  (what happened)
                     │              ──► logs/turns.jsonl (how long it took)
                     └───────────────────────────────────────────────┘
```

| Part | Job | Built in |
|------|-----|----------|
| **Listener** (ears) | Record until silence, then turn speech into text | Weeks 1 + 2 |
| **LLM client** (brain) | Send the conversation to Ollama, stream the answer | Week 3 |
| **Memory** | Remember the conversation | Week 3, saved to a file in Week 4 |
| **Speaker** (mouth) | Turn sentences into speech and play them | Week 3 |
| **VoiceAgent** | Connect everything and run the loop | **Week 4** |

### Dependency injection (a fancy name for a simple idea)

`VoiceAgent` doesn't create its own parts. `main.py` creates them and **passes them in**:

```python
agent = VoiceAgent(listener, llm, memory, speaker=speaker, wake=wake, ...)
```

This sounds like a small detail, but it made a big difference:

- **The agent file is only about the loop.** It doesn't know how Whisper, Ollama, or Piper work.
- **Parts are easy to swap.** For example, `TextListener` lets you type instead of talk, and the agent doesn't need any change at all.
- **Testing is easy.** The tests pass in a fake listener, a fake LLM, and a fake speaker, then check what the agent does.

---

## The Agent Loop

Every time around the loop is called a **turn**. Here's what happens in one turn:

```
            ┌──────────────┐
      ┌────►│    Listen    │  beep, wait for speech, stop after silence, Whisper
      │     └──────┬───────┘
      │            │ nothing heard? ──────────────────────────────┐
      │            ▼                                              │
      │     ┌──────────────┐                                      │
      │     │ Wake phrase? │  (only in wake mode)                 │
      │     └──────┬───────┘                                      │
      │            │ no wake phrase? ─────────────────────────────┤
      │            ▼                                              │
      │     ┌──────────────┐                                      │
      │     │  Command?    │  "goodbye" → say bye, stop           │
      │     │              │  "forget everything" → clear memory  │
      │     └──────┬───────┘                                      │
      │            │ normal question                              │
      │            ▼                                              │
      │     ┌──────────────┐                                      │
      │     │ Think+Speak  │  stream LLM → sentences → Piper      │
      │     └──────┬───────┘                                      │
      │            ▼                                              │
      │     ┌──────────────┐                                      │
      │     │ Save & log   │  memory file, timings, log lines     │
      │     └──────┬───────┘                                      │
      │            │                                              │
      └────────────┴──────────────────────────────────────────────┘
```

The code for this is short and easy to read. `step()` in `agent/voice_agent.py` is basically the diagram above, written in Python.

---

## Three Ways to Listen

| Mode | Command | How it works | Best for |
|------|---------|--------------|----------|
| **Conversation** | `python main.py` | Always listening. After each answer, it beeps and listens again. | Hands-free chatting |
| **Push to talk** | `python main.py --mode push_to_talk` | Press Enter, then speak. | Noisy rooms |
| **Wake phrase** | `python main.py --mode wake` | Ignores everything until you say "Hey Jarvis". | Leaving it running in the background |

There's also **`--text`**, which lets you **type** instead of talk. It works with no microphone and no Whisper. It was very useful for testing the loop.

### How the wake phrase works

A "real" wake word engine (like openWakeWord or Porcupine) is a tiny model that listens all the time and uses very little CPU. I went with a simpler way that needs no extra library: **transcribe everything with Whisper, then check if the text starts with the wake phrase**.

The tricky part is that Whisper doesn't always write the wake phrase the same way:

```
"Hey Jarvis, what's the time?"
"Hey, Jarvis! What's the time?"
"hey travis what's the time"       ← Whisper misheard
```

So I use **fuzzy matching** (Python's built-in `difflib.SequenceMatcher`). It gives a similarity score from 0 to 1. "hey travis" vs "hey jarvis" scores about 0.9, so it still counts. The limit is `WAKE_MATCH_THRESHOLD = 0.75`.

Two other things help:

- **A hint for Whisper:** in wake mode, the wake phrase is given to Whisper as its "initial prompt" (from Week 2). This makes Whisper more likely to spell "Jarvis" correctly.
- **Follow-up time:** after an answer, you have 10 seconds to reply **without** saying the wake phrase again. That makes a conversation feel natural.

If you only say "Hey Jarvis", it answers **"Yes?"** and waits for your question.

The downside: Whisper has to transcribe **everything** it hears, even when you're not talking to it. That uses more CPU than a real wake word engine would.

---

## Voice Commands

Some phrases are handled by the agent itself, **without asking the LLM**:

| You say | What happens |
|---------|--------------|
| "Goodbye", "Bye", "Exit", "Stop listening" | Says goodbye and quits |
| "Forget everything", "New conversation", "Start over" | Clears the memory |
| "Stop", "Cancel", "Never mind" | Does nothing and listens again |

It only reacts to the **whole short phrase**, after removing little extra words like "please", "okay", or "thanks". So:

- "Okay, bye bye!" → quits 
- "How do I exit vim?" → goes to the LLM  (it would be very annoying if this quit the agent)

---

## Memory That Survives a Restart

In Week 3, the memory was lost every time the program closed. Now:

- After **every turn**, the conversation is saved to `conversations/memory.json`.
- On startup, it's **loaded again**: ` Remembered 4 turn(s) from last time`.
- `python main.py --fresh` starts with an empty memory.
- Saying **"forget everything"** clears it and saves the empty memory.

Two details:

- **Only the messages are loaded, not the old system prompt.** A new system prompt is built on every start, so **today's date is always correct**.
- The Week 3 trimming still applies. Only the latest 10 turns are kept, so the memory file never grows forever.

---

## Error Handling

A voice agent has many things that can fail: the microphone, Whisper, Ollama, Piper, the disk. My rule: **one failure should never crash the whole agent**. But it also shouldn't keep failing forever without telling anyone.

| What went wrong | What the agent does |
|-----------------|---------------------|
| Nobody spoke, or it was just noise | Nothing. Listens again quietly. |
| Whisper failed | Says "Sorry, I didn't catch that." and listens again |
| Microphone problem | Shows the problem, waits 1 second, tries again |
| Ollama failed **before** saying anything | **Retries once** after 1 second |
| Ollama failed **after** some words were spoken | **Doesn't retry** (it would repeat itself). Says sorry instead. |
| Piper failed on one sentence | Logs it and carries on with the next sentence |
| **5 failed turns in a row** | Says "I'm having too many problems" and stops |
| Something completely unexpected | Saves the full error details in the log, shuts down cleanly |

### Some things I thought about

- **Why only retry before any words?** If the LLM already said "The capital of France is" and then failed, a retry would start again from the beginning. You'd hear "The capital of France is... The capital of France is Paris." So once words have been spoken, it's better to apologise.
- **A failed question is removed from memory.** Otherwise the next request would contain a question with no answer, which confuses the model.
- **The error counter resets after every successful turn.** One problem an hour is fine. Five in a row means something is really broken (for example, Ollama was closed), and it's better to stop and say so.
- **If the voice is missing, the agent still works.** It just prints the answers instead. Only the LLM (and Whisper, unless you use `--text`) are required.

### Ctrl+C

| When you press it | What happens |
|-------------------|--------------|
| While it's **thinking or talking** | Stops the answer, stays running, listens again |
| While it's **listening** | Quits cleanly (saves memory, prints the timing summary) |

---

## Logging

Up to Week 3, I only used `print()`. That's fine for the user, but when something goes wrong at 11pm, "Error: something failed" isn't enough to fix it. So this week I added proper **logging**.

### print vs logging

| | `print()` | `logging` |
|---|-----------|-----------|
| **For** | The person using the agent | Me, the developer |
| **Goes to** | The screen | `logs/agent.log` |
| **Contains** | Friendly short messages | Timestamps, levels, full error tracebacks |

The user sees:

```
AI: Sorry, I can't think right now. Please check that Ollama is running.
```

The log file has the details:

```
2026-09-29 14:02:11 WARNING voice_agent.agent: LLM attempt 1 failed (Can't reach Ollama...), retrying
2026-09-29 14:02:12 ERROR   voice_agent.agent: LLM failed: Can't reach Ollama at http://localhost:11434...
```

### Log levels

Each log line has a **level**, from least to most serious:

| Level | Used for |
|-------|----------|
| `DEBUG` | Small details, like "ignored speech without the wake phrase" |
| `INFO` | Normal events, like each turn's timings |
| `WARNING` | Something went wrong, but the agent handled it |
| `ERROR` | Something failed |

`LOG_LEVEL = "INFO"` in `config.py` means DEBUG lines are skipped. Run `python main.py --debug` to see everything, including log lines on the screen.

### Rotating log file

`agent.log` could grow forever if the agent runs for weeks. So I use a **rotating** log file: when it reaches 1 MB, it's renamed to `agent.log.1` and a new file starts. Only the last 3 old files are kept.

### Turn log (JSON Lines)

The timings of each turn are also saved to `logs/turns.jsonl`. **JSON Lines** means one JSON object per line:

```json
{"turn": 1, "time": "2026-09-29T14:01:05", "user_text": "What's a black hole?", "stt_seconds": 0.41, "llm_first_token": 0.38, "first_audio": 1.62, ...}
{"turn": 2, "time": "2026-09-29T14:01:31", "user_text": "How big can they get?", ...}
```

Why this format:
- **Adding a line is quick**, and you never need to rewrite the whole file.
- If one line gets broken (say, the computer crashed mid-write), **the other lines are still fine**. My reader just skips broken lines.

---

## Latency: Where Does the Waiting Time Go?

**Latency** is the waiting time. For a voice agent, the number that matters is: **after I stop talking, how long until I hear the answer?**

### The parts of the wait

```
You stop talking
│
├── Silence wait ─────── the VAD waits SILENCE_SECONDS (1.2 s) to be sure you're done
├── Speech-to-text ───── Whisper turns your audio into text
├── LLM first word ───── Ollama reads the conversation and starts answering
├── First sentence ───── the LLM finishes the first sentence
└── TTS ──────────────── Piper turns that sentence into audio
│
 You hear the answer
```

### The surprise

Before I measured anything, I thought the LLM would be the slowest part. But the **silence wait** is often one of the biggest parts! The agent can't know you're finished until you've been quiet for a while. With `SILENCE_SECONDS = 1.2`, that's 1.2 seconds of waiting before any processing even starts.

Making it shorter feels faster, but then the agent may cut you off when you pause to think. It's a trade-off, and measuring it is the only way to choose well.

### What's measured every turn

| Measure | From → To |
|---------|-----------|
| `stt_seconds` | How long Whisper took |
| `llm_first_token` | Request sent → first piece of the answer |
| `first_audio` | End of recording → first sound played |
| `llm_total` | Request sent → last piece of the answer |
| `turn_seconds` | End of recording → end of the whole turn |

### Average, median, and P95

When the agent quits, it prints a summary:

```
=== Session timings ===
Stage                              Turns     Avg  Median     P95
Speech-to-text                        12   0.45s   0.41s   0.78s
LLM first word                        12   0.52s   0.39s   1.40s
First audio (after you stopped)       12   1.71s   1.55s   2.90s
...
```

*(These are example numbers. Yours will depend on your computer.)*

- **Average (Avg):** add them all up and divide. One very slow turn can pull it up a lot.
- **Median:** the middle value. Half the turns were faster, half were slower. This is the "normal" experience.
- **P95 (95th percentile):** 95% of turns were faster than this. It shows the **bad** cases, like the first turn after the model was unloaded.

Looking at the median and P95 together tells you much more than the average alone.

### Analyze all your past turns

```bash
python analyze_latency.py
python analyze_latency.py --last 20
```

This reads `logs/turns.jsonl` and also shows **where the wait comes from**, part by part:

```
Where the wait comes from (average):
  Silence wait (VAD)        1.20s  (setting: SILENCE_SECONDS)
  Speech-to-text            ...s
  LLM first word            ...s
  First sentence + TTS      ...s
  ------------------------------
  You wait about            ...s after you stop talking
```

---

## The Echo Problem

When I first connected everything, I found a funny problem: **the agent could hear itself**. The microphone picked up the agent's voice from the speakers, Whisper transcribed it, and the agent started answering its own answer. 

Real smart speakers solve this with **echo cancellation**, which is complicated signal processing. I used simpler fixes:

1. **Half-duplex:** the agent **never listens while it's speaking**. The loop waits until the speaker is completely finished before listening again. (Half-duplex means only one direction at a time, like a walkie-talkie.)
2. **A short pause after speaking** (`POST_SPEECH_DELAY = 0.3` seconds), so the last bit of sound fades out of the room first.
3. **Recalibrating the room noise before every listen** (from the Week 2 VAD), so leftover sound doesn't count as speech.
4. **Headphones** solve it completely, if you have them.

The downside of half-duplex: you can't interrupt the agent **by talking**. You have to press Ctrl+C. Interrupting by voice (called **barge-in**) would need proper echo cancellation. That's on my "next" list.

---

## Project Structure

Files marked **NEW** were added this week.

```
voice_agent/
│
├── main.py              # NEW - the complete voice agent (start here)
├── analyze_latency.py   # NEW - summarize saved timings
├── ask.py               # Week 3: type → LLM → speech
├── say.py               # Week 3: test Piper
├── note_taker.py        # Week 2: voice notes
├── evaluate_stt.py      # Week 2: test Whisper accuracy
├── notes_store.py       # Week 2
├── mic_tester.py        # Week 1: test mic and speakers
├── config.py            # All settings (Week 4 settings added)
├── requirements.txt
├── .gitignore
├── README.md
│
├── docs/
│   ├── WEEK1.md
│   ├── WEEK2.md
│   └── WEEK3.md
│
├── agent/               # NEW - the complete agent
│   ├── __init__.py
│   ├── voice_agent.py   # the agent loop
│   ├── listeners.py     # MicListener (voice) and TextListener (typing)
│   ├── commands.py      # "goodbye", "forget everything", ...
│   ├── latency.py       # timings, averages, percentiles, turn log
│   └── logging_setup.py # log file setup
│
├── wakeword/            # NEW
│   ├── __init__.py
│   └── detector.py      # "Hey Jarvis" detection
│
├── audio/               # Weeks 1 + 2 (ears and playback)
├── stt/                 # Week 2 (Whisper)
├── llm/                 # Week 3 (Ollama, memory, prompts)
├── tts/                 # Week 3 (Piper, sentence splitting, speaker)
│
├── tests/
│   ├── test_audio.py    # Week 1
│   ├── test_stt.py      # Week 2
│   ├── test_llm_tts.py  # Week 3
│   └── test_agent.py    # NEW - Week 4
│
├── logs/                # NEW - agent.log and turns.jsonl (not uploaded to Git)
├── conversations/       # memory.json and saved chats (not uploaded to Git)
├── models/              # Whisper models (not uploaded to Git)
├── voices/              # Piper voices (not uploaded to Git)
├── notes/               # Week 2 notes (not uploaded to Git)
└── temp/                # recordings (not uploaded to Git)
```

---

## What Each New File Does

### `main.py` — start here

1. Reads the command-line options (`--mode`, `--text`, `--fresh`, and so on).
2. Sets up logging.
3. Creates and **checks** each part, in order: brain (Ollama), ears (Whisper), mouth (Piper), memory. If a required part is missing, it explains how to fix it and exits. If the voice is missing, it carries on in text-only mode.
4. Creates the `VoiceAgent` and runs it.
5. If anything unexpected happens, the full error goes to the log file, and the user sees a short message.

### `agent/voice_agent.py` — the agent loop

The `VoiceAgent` class:
- `run()`: greets you, then loops `step()` until you quit
- `step()`: one turn: listen, check the wake phrase, check for commands, respond
- `respond()`: streams the LLM answer into the speaker (like Week 3), with retries, timings, and saving
- `say()`: speaks a fixed sentence, like the greeting or an apology
- `shutdown()`: saves memory, closes the speaker, prints the timing summary. It's safe to call twice. (When I first ran the whole agent, I found a case where it ran twice and printed the summary two times. I fixed it and added a test for it.)

### `agent/listeners.py` — the ears

- `MicListener`: beep → record until silence (Week 2) → Whisper (Week 2). Returns a `Heard` object with the text and timings, or `None` if nothing useful was heard.
- `TextListener`: reads typed text instead.

Both have the same `listen()` method, so the agent can't tell them apart. That's the point.

### `agent/commands.py` — voice commands

`detect_command(text)` returns `EXIT`, `CLEAR`, `CANCEL`, or `None`.

### `agent/latency.py` — measuring time

- `TurnMetrics`: a dataclass with all the timings of one turn
- `TurnLog`: saves and reads `logs/turns.jsonl`
- `percentile()`, `summarize()`, `format_summary()`: turn many turns into the summary table

### `agent/logging_setup.py` — logging

Sets up the rotating `logs/agent.log` file. It only prints log lines on the screen with `--debug`, so normal use stays clean.

### `wakeword/detector.py` — wake phrase

`WakePhraseDetector.match(text)` returns whether the wake phrase was found, how similar it was, and **what you said after it**. It allows up to 2 extra words before the phrase, like "Okay, hey Jarvis...".

### `analyze_latency.py` — timing report

Reads all saved turns and prints the summary, the breakdown of where the wait comes from, and recent errors.

---

## Setup

If you followed Weeks 1–3, **there's nothing new to install**. 

### Fresh setup

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv .venv
# Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Linux only: `sudo apt install libportaudio2`

Then:

1. **Ollama:** install it from [ollama.com](https://ollama.com), then run `ollama pull llama3.2:3b`
2. **Piper voice:** `python -m piper.download_voices en_US-lessac-medium --download-dir voices`
3. **Whisper** downloads itself the first time you run the agent.

### Check each part first (recommended)

If something doesn't work, these tools from earlier weeks help find which part is the problem:

```bash
python mic_tester.py          # Week 1: mic and speakers
python note_taker.py          # Week 2: Whisper
python say.py "Hello there"   # Week 3: Piper
python ask.py                 # Week 3: Ollama + Piper
```

---

## How to Use It

```bash
python main.py
```

You'll see the startup checks:

```
 Checking Ollama and model 'llama3.2:3b'...
   Model loaded in 2.1s
 Loading Whisper 'base.en'...
   Ready in 1.3s
 Loading Piper voice 'en_US-lessac-medium'...
   Ready in 0.4s
```

*(Your times will be different.)*

Then the agent greets you. After that:

1. Wait for the **beep** and ` Listening...`
2. Stay quiet for half a second (it's measuring the room noise).
3. Speak.
4. Stop talking. It answers out loud, then beeps and listens again.

Say **"goodbye"** to quit.

### All options

```bash
python main.py                      # hands-free conversation
python main.py --mode push_to_talk  # press Enter before each question
python main.py --mode wake          # start with "Hey Jarvis"
python main.py --text               # type instead of talking
python main.py --no-voice           # print answers, don't speak
python main.py --fresh              # ignore the saved memory
python main.py --debug              # show log lines on screen
```

Options can be combined, for example `python main.py --mode wake --fresh`.

---

## My Results

*(Fill these in after using the agent for a while. Then run `python analyze_latency.py`.)*

**My setup:** *(CPU, RAM, GPU if any)* · Whisper `base.en` · LLM `llama3.2:3b` · Voice `en_US-lessac-medium`

| Stage | Median | P95 |
|-------|--------|-----|
| Silence wait | 1.20s | 1.20s |
| Speech-to-text | | |
| LLM first word | | |
| First audio (after I stopped) | | |
| **Total wait after I stop talking** | | |

**What I changed to make it faster, and what happened:**

| Change | Before | After |
|--------|--------|-------|
| *(e.g. `SILENCE_SECONDS` 1.2 → 0.8)* | | |
| *(e.g. Whisper `base.en` → `tiny.en`)* | | |
| *(e.g. `llama3.2:3b` → `llama3.2:1b`)* | | |

---

## Running the Tests

```bash
python -m pytest
```

You should see:

```
76 passed
```

None of the tests need a microphone, Ollama, Whisper models, or a Piper voice.

The new Week 4 tests run the **real agent loop** with fake parts:

- **`FakeListener`** plays back a script of things "heard". It can also return silence, or raise an error, to test how the agent reacts.
- **`FakeLLM`** returns set answers. It can be told to fail a few times, or fail halfway through an answer.
- **`FakeSpeaker`** records every sentence the agent tried to say.

They check:

- **Conversations:** the second question is sent with the first question **and** answer, so follow-ups work
- **Silence** is ignored
- **Commands:** "goodbye" stops the loop, "forget everything" clears the memory (and the saved file)
- **Retries:** one failure before any words → retry works. Failure after words → no retry, apology instead
- **Giving up:** after too many errors in a row, the agent stops
- **Surviving errors:** a Whisper error and a microphone error, then the agent still answers the next question
- **Interrupting** with Ctrl+C while thinking: the turn stops, the question is removed from memory, and the agent keeps listening
- **Wake mode:** speech without the wake phrase is ignored. "Hey Jarvis" alone → "Yes?" → follow-up works without the phrase
- **Fuzzy wake matching:** "Hey, Travis!" matches, "Hey there" doesn't
- **Commands only match whole phrases:** "How do I exit vim?" does **not** quit
- **Latency math:** percentiles, summaries, and skipping broken lines in the turn log
- **Logging** writes to the file
- **Memory** is saved and the speaker is closed at the end
- **MicListener** with a fake recording and fake Whisper

Because every part was injected, testing the whole agent took no special tricks. This is where the design choices from the earlier weeks really paid off.

---

## Settings You Can Change

All in `config.py`. The Week 1–3 settings are explained in their write-ups.

### Agent

| Setting | Default | What it does |
|---------|---------|--------------|
| `AGENT_MODE` | `"conversation"` | `"conversation"`, `"push_to_talk"`, or `"wake"` |
| `GREETING` | `"Hi! I'm ready..."` | Said at startup. `None` = no greeting |
| `LISTEN_BEEP` | `True` | Beep before listening |
| `POST_SPEECH_DELAY` | `0.3` | Pause after speaking, so the mic doesn't hear the agent |

### Wake phrase

| Setting | Default | What it does |
|---------|---------|--------------|
| `WAKE_PHRASES` | `["hey jarvis"]` | Phrases that wake the agent (you can add more) |
| `WAKE_MATCH_THRESHOLD` | `0.75` | How similar the heard words must be (0–1) |
| `WAKE_FOLLOW_UP_SECONDS` | `10.0` | Time to reply without saying the wake phrase again |

### Memory

| Setting | Default | What it does |
|---------|---------|--------------|
| `REMEMBER_BETWEEN_SESSIONS` | `True` | Save and load memory |
| `MEMORY_FILE` | `conversations/memory.json` | Where memory is saved |

### Errors and logging

| Setting | Default | What it does |
|---------|---------|--------------|
| `LLM_RETRIES` | `1` | Retries for a failed LLM request |
| `MAX_CONSECUTIVE_ERRORS` | `5` | Stop after this many failed turns in a row |
| `LOG_LEVEL` | `"INFO"` | `"DEBUG"` for more detail |
| `LOGS_DIR` | `logs/` | Where the log files go |

### The biggest settings for speed

| Setting | Where | Effect |
|---------|-------|--------|
| `SILENCE_SECONDS` | Week 2 | Lower = replies sooner, but may cut you off |
| `WHISPER_MODEL` | Week 2 | `tiny.en` is fastest |
| `OLLAMA_MODEL` | Week 3 | `llama3.2:1b` is fastest |
| `SENTENCE_MAX_CHARS` | Week 3 | Lower = speech starts sooner |

---

## Problems and How to Fix Them

**It answers its own voice, or keeps talking to itself**
That's the echo problem. Use headphones, turn the speaker volume down, move the mic away from the speakers, or increase `POST_SPEECH_DELAY` to about `0.6`.

**It starts listening but never hears me**
Wait until you see ` Listening...` before speaking. The first half second is used to measure the room. Also check the mic with `python mic_tester.py` (option 3).

**It cuts me off when I pause**
Increase `SILENCE_SECONDS`, for example to `1.6`.

**It takes too long to answer**
Run `python analyze_latency.py` to see which part is slow, then change that part (see "The biggest settings for speed" above).

**Wake mode doesn't wake up**
- Check what Whisper heard with `python main.py --mode wake --debug`. The log shows the text and the match score.
- If the score is a bit under 0.75, lower `WAKE_MATCH_THRESHOLD` to about `0.65`.
- A wake phrase with more distinct sounds (like "hey computer") may work better for your voice.

**Wake mode wakes up by mistake**
Raise `WAKE_MATCH_THRESHOLD`, for example to `0.85`.

**It remembers something from yesterday that I don't want**
Say "forget everything", or start with `python main.py --fresh`.

**"The agent crashed"**
Look at the end of `logs/agent.log`. It has the full error details.

**It stopped with "too many problems"**
Usually Ollama was closed or crashed. Start it again. The reason is in `logs/agent.log`.

---

## Small Experiments to Try

- **Find your best `SILENCE_SECONDS`.** Try `0.6`, `0.9`, `1.2`, and `1.6`. Which one feels fastest without cutting you off?
- **Build your "speed recipe".** Try `tiny.en` + `llama3.2:1b` against `small.en` + `llama3.2:3b`. Compare the timings with `analyze_latency.py`, and write down which one you'd actually use.
- **Test the echo.** Use speakers (not headphones), and set `POST_SPEECH_DELAY = 0`. What happens?
- **Change the wake phrase.** Put your own name for the agent in `WAKE_PHRASES`. How well does Whisper recognise it? Does the initial prompt hint help?
- **Test long memory.** Tell it your favourite colour, restart it, and ask what your favourite colour is.
- **Break things on purpose.** Close Ollama while the agent is running, then ask a question. Read what happened in `logs/agent.log`. Start Ollama again and ask again.
- **Change the personality.** Edit the system prompt in `llm/prompts.py`, for example to make it a patient teacher, or a pirate. 

---

## What I'd Build Next

The four weeks are done, but there's a lot more I'd like to try:

- **Tools:** let the LLM use a calculator, check the time, or search my notes from Week 2. Ollama supports "tool calling", where the model can ask the program to run a function. This is where the `tools/` folder from my original plan would go.
- **A real wake word engine,** like openWakeWord, so the agent doesn't need to run Whisper on everything it hears.
- **A neural VAD,** like Silero VAD, which is better at telling speech from noise than my loudness-based one.
- **Barge-in:** interrupting the agent by talking. This needs echo cancellation.
- **Streaming speech-to-text,** so Whisper starts working **while** I'm still talking, instead of after.
- **Long-term memory:** save important facts ("my name is...", "I live in...") separately, so they're never trimmed away.
- **A small GUI** that shows when it's listening, thinking, and speaking.

---

## Looking Back

Four weeks ago, I didn't know what a sample rate was. Now I have a voice assistant that runs completely on my own laptop.

The biggest lessons for me:

- **Build small parts that each do one job, and test them alone.** In Week 4, connecting everything was mostly easy, because each part already worked on its own and had a clear job.
- **Measure, don't guess.** I was wrong about what was slow. The silence wait surprised me. Timing every step showed me what to change.
- **Plan for failure.** Things break all the time (the mic, the model, the network). A good program expects this and keeps going.
- **Tests with fakes are worth it.** They let me test code that needs a microphone or an AI model, with neither. They caught a real memory bug in Week 3, and in Week 4 every bug I found got its own test, so it can't come back.

Thanks for reading! If you try it, I'd love to hear what timings you get on your computer.
