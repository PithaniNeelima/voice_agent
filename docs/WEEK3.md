# Local Voice Agent — Week 3: Ask a Question, Hear the Answer

This is week 3 of my 4-week project to build a **voice assistant that runs fully on my own computer**. No cloud, no API keys.

So far:
- [Week 1](WEEK1.md): my program can **hear** me and **play** sound.
- [Week 2](WEEK2.md): it can **understand** what I say (speech-to-text with Whisper).

This week, I gave it a **brain** and a **voice**:

- **Brain:** a large language model (LLM) running locally with **Ollama**
- **Voice:** a text-to-speech (TTS) engine called **Piper**

The mini project is `ask.py`. I type a question, the local LLM writes an answer, and Piper speaks it out loud. The part I'm most proud of: **it starts speaking the first sentence while the LLM is still writing the rest**, so it feels much faster.

It also remembers the conversation, so I can ask follow-up questions like "why?" or "tell me more".

---

## Table of Contents

- [The Full 4-Week Plan](#the-full-4-week-plan)
- [What I Learned This Week](#what-i-learned-this-week)
- [How It Works (The Pipeline)](#how-it-works-the-pipeline)
- [LLM Basics (Explained Simply)](#llm-basics-explained-simply)
- [Ollama](#ollama)
- [Prompting](#prompting)
- [Conversation Context (Memory)](#conversation-context-memory)
- [Piper TTS](#piper-tts)
- [Speaking While the LLM Is Still Writing](#speaking-while-the-llm-is-still-writing)
- [Measuring Speed](#measuring-speed)
- [Project Structure](#project-structure)
- [What Each New File Does](#what-each-new-file-does)
- [Setup](#setup)
- [How to Use It](#how-to-use-it)
- [My Results](#my-results)
- [Running the Tests](#running-the-tests)
- [Settings You Can Change](#settings-you-can-change)
- [Problems and How to Fix Them](#problems-and-how-to-fix-them)
- [Small Experiments to Try](#small-experiments-to-try)
- [What's Next (Week 4)](#whats-next-week-4)

---

## The Full 4-Week Plan

| Week | Topic | Mini Project |
|------|-------|--------------|
| 1 | Python + Audio | [Mic recorder and playback tester](WEEK1.md) |
| 2 | Speech Recognition (Whisper) | [Voice-to-text note taker](WEEK2.md) |
| **3** | **Local LLM (Ollama) + Text-to-Speech (Piper)** | **Ask a question in text, hear a spoken answer (this week)** |
| 4 | Putting it all together | Complete local voice agent |

---

## What I Learned This Week

**LLMs**
- What an LLM actually does (it predicts the next piece of text)
- What tokens, context windows, temperature, and model size mean
- Why an LLM has no memory, and how chat apps fake it

**Ollama**
- How to download and run models locally
- How to talk to Ollama through its HTTP API
- How **streaming** works, and why it matters for a voice agent

**Prompting**
- What a system prompt is
- How to write one for answers that will be **spoken**, not read

**Text-to-speech**
- How Piper works and how to pick a voice
- How to clean LLM text so it sounds natural when spoken

**Python**
- Calling a web API with `requests`, including streamed responses
- **Threads and queues**: doing two jobs at the same time (making speech and playing speech)
- Testing HTTP code with a **fake server** running inside the test

---

## How It Works (The Pipeline)

```
 ⌨️  You type a question
     │
     ▼
 ┌─────────────────────────┐
 │ Conversation memory     │  llm/memory.py
 │ system prompt + earlier │  "Add the question to the chat so far"
 │ messages + new question │
 └─────────────────────────┘
     │  all messages
     ▼
 ┌─────────────────────────┐
 │ Ollama (local LLM)      │  llm/ollama_client.py
 │ streams the answer in   │  "The" " sky" " is" " blue" "." ...
 │ small pieces            │
 └─────────────────────────┘
     │  pieces of text
     ▼
 ┌─────────────────────────┐
 │ Sentence buffer         │  tts/text_cleaner.py
 │ collects pieces into    │  "The sky is blue."  ← ready!
 │ full sentences          │
 └─────────────────────────┘
     │  one sentence at a time
     ▼
 ┌─────────────────────────┐
 │ Speaker (2 threads)     │  tts/speaker.py + tts/piper_tts.py
 │ Piper makes the audio,  │
 │ then it's played        │
 └─────────────────────────┘
     │
     ▼
 🔊 Speakers
```

The key idea: **each step starts working as soon as it gets something**. It doesn't wait for the step before it to finish completely.

---

## LLM Basics (Explained Simply)

### What is an LLM?

An LLM (Large Language Model) is a program trained on a huge amount of text. At its core, it does one simple thing: **it guesses the next piece of text**.

You give it "The sky is", and it guesses " blue". Then it adds that to the text and guesses again: "The sky is blue", then ".". It keeps going, one piece at a time, until it decides the answer is finished.

That's why answers appear word by word in chat apps. It's not an animation. That's really how the model works.

### Tokens

The model doesn't read letters or whole words. It reads **tokens**, which are small pieces of text. A common word like "the" is one token. A long or rare word might be split into several tokens.

A rough rule for English: **1 token ≈ 4 characters ≈ ¾ of a word**. So 100 words is about 130 tokens.

Tokens matter because:
- speed is measured in **tokens per second**
- the model's memory limit is measured in tokens

### Context window

The **context window** is how much text the model can "see" at once: the system prompt, the whole conversation, and the answer it's writing. It's measured in tokens. I set it to 4096 tokens (`OLLAMA_NUM_CTX`).

If the conversation gets longer than this, the oldest parts won't fit. That's why my memory code removes old messages (see [Conversation Context](#conversation-context-memory)).

### Model size (parameters)

Model names often include a number like **3b**. That means **3 billion parameters**. Parameters are the numbers the model learned during training.

- More parameters = usually smarter, but slower and needs more memory
- For a voice agent, **speed matters a lot**, so small models (1B to 4B) are a good choice

### Quantization

Like the `int8` Whisper model in Week 2, Ollama models are usually **quantized**. Each number is stored with less detail (about 4 bits instead of 16), so the model is much smaller and faster, with only a small loss in quality. That's why a 3B model is only about a 2 GB download.

### Temperature

When the model picks the next token, it has a list of options with different chances. **Temperature** controls how "adventurous" it is:

| Temperature | Behaviour |
|-------------|-----------|
| 0 | Always picks the most likely token. Same question = same answer. |
| 0.7 | A good balance (my default) |
| 1.0+ | More creative and varied, but can go off-topic |

---

## Ollama

**Ollama** is a free app that downloads and runs LLMs on your own computer. It handles all the hard parts (loading the model, using your GPU if you have one) and gives you a simple way to use it.

### Useful commands

```bash
ollama pull llama3.2:3b     # download a model
ollama list                 # see downloaded models
ollama run llama3.2:3b      # chat with it in the terminal (good for a quick test)
ollama ps                   # see which models are loaded in memory right now
ollama serve                # start the server (if the app isn't running)
```

### The HTTP API

Ollama runs a small **server** on your computer at `http://localhost:11434`. "Server" just means a program that waits for requests. `localhost` means "this computer", so nothing goes over the internet.

My code sends a request to `/api/chat` with JSON like this:

```json
{
  "model": "llama3.2:3b",
  "messages": [
    {"role": "system", "content": "You are a helpful voice assistant..."},
    {"role": "user", "content": "Why is the sky blue?"}
  ],
  "stream": true,
  "keep_alive": "30m",
  "options": {"temperature": 0.7, "num_ctx": 4096}
}
```

I wrote my own small client with the `requests` library instead of using the official `ollama` Python package. It's only a little more code, and I wanted to understand what actually goes over the wire.

### Streaming

With `"stream": true`, Ollama sends back the answer **in small pieces as soon as each one is ready**. Each piece is one line of JSON:

```
{"message": {"role": "assistant", "content": "The"}, "done": false}
{"message": {"role": "assistant", "content": " sky"}, "done": false}
{"message": {"role": "assistant", "content": " looks"}, "done": false}
...
{"done": true, "eval_count": 42, "eval_duration": 812000000, ...}
```

The last line has `"done": true` and includes timing stats. Ollama reports times in **nanoseconds** (1 second = 1,000,000,000 nanoseconds), so the code divides by 10⁹.

Without streaming, I'd have to wait for the whole answer before doing anything. With streaming, I can print and **speak** the first sentence almost straight away.

### Loading and keep_alive

Loading a model into memory takes a few seconds. So:

- **At startup**, the app sends a request with an **empty message list**. Ollama loads the model but doesn't write anything. This way, the first real answer isn't slow.
- **`keep_alive: "30m"`** tells Ollama to keep the model in memory for 30 minutes after the last use. (The Ollama default is 5 minutes.)

---

## Prompting

### Message roles

Every message has a **role**:

| Role | Who wrote it | Purpose |
|------|--------------|---------|
| `system` | Me (the developer) | Hidden instructions: how the model should behave |
| `user` | The person using the app | The questions |
| `assistant` | The model | Its earlier answers |

### A system prompt for spoken answers

This was the most interesting part of the week. LLMs are trained to write for screens: long answers, **bold text**, bullet lists, headings. That sounds terrible when read out loud. Imagine a voice saying "asterisk asterisk important asterisk asterisk".

So my system prompt (in `llm/prompts.py`) asks for:

- **Short answers**: one to three sentences unless I ask for more
- **The direct answer first**, then details only if they help
- **No markdown**, bullet points, tables, code blocks, or emojis
- **Units and symbols written the way people say them**: "five kilometers", not "5 km"
- **Admitting when it's not sure**, instead of guessing

### Telling the model the date

An LLM has **no idea what today's date is**. It only knows what was in its training data. So `build_system_prompt()` adds today's date to the system prompt every time the app starts. Without this, a question like "what day is it?" gets a confident, wrong answer.

---

## Conversation Context (Memory)

### The surprising part: LLMs don't remember anything

Each request to the model is completely separate. If I ask "What's the capital of France?" and then "How big is it?", the model has no idea what "it" means... unless I send the first question and answer again.

So that's what chat apps do: **every request sends the whole conversation again**.

```
Request 1:  [system] [user: capital of France?]
Request 2:  [system] [user: capital of France?] [assistant: Paris.] [user: How big is it?]
Request 3:  [system] [...everything above...] [assistant: About 2 million people.] [user: ...]
```

### Why I trim the memory

The conversation grows with every question. If it gets too long:
- it won't fit in the context window
- every answer gets slower, because the model has to read more text first

So `ConversationMemory` keeps only the latest turns (1 turn = 1 question + 1 answer). It has two limits:

- `MEMORY_MAX_TURNS = 10`: keep at most 10 turns
- `MEMORY_MAX_CHARS = 12000`: keep the total size under about 3,000 tokens

When a limit is reached, the **oldest turn** is removed. The system prompt is always kept.

### A bug my tests caught

My first version removed old messages **one at a time**. A test showed this could leave an **answer at the front without its question**. The model would then see a reply to something that was never asked. I changed it to always remove a **whole turn** (question and answer together). This is exactly why I write tests.

### Other details

- If an answer fails or I press Ctrl+C, the unanswered question is **removed from memory**, so it doesn't confuse the next question.
- `/clear` forgets everything.
- `/save` saves the conversation as JSON in `conversations/`.

---

## Piper TTS

**TTS** means **Text-To-Speech**. **Piper** is a free, fast neural TTS that runs offline. It sounds much more natural than old robotic voices, and it's fast enough to run on a normal CPU (even a Raspberry Pi).

### Voices

A Piper voice is two files:

```
voices/en_US-lessac-medium.onnx        ← the model
voices/en_US-lessac-medium.onnx.json   ← its settings (like the sample rate)
```

The name tells you about the voice:

```
en_US  -  lessac  -  medium
  │         │          │
language  voice     quality: x_low, low, medium, or high
          name
```

`medium` is a good balance between sound quality and speed. Medium voices use a **22,050 Hz** sample rate. That's different from the 16,000 Hz I use for recording, but that's fine: the player simply uses the voice's own rate.

A few English voices to try: `en_US-lessac-medium` (my default), `en_US-amy-medium`, `en_GB-alan-medium`, `en_US-ryan-high`.

### Speaking speed

`PIPER_LENGTH_SCALE` controls speed. It's a bit backwards: it sets how **long** each sound lasts.

- `0.8` = faster
- `1.0` = normal
- `1.2` = slower

---

## Speaking While the LLM Is Still Writing

This is the most important trick of the week, and it makes a huge difference.

### Without streaming

```
LLM writes the whole answer ██████████████████ (4 s)
                                                 Piper makes all audio ████ (1 s)
                                                                            🔊 speaking...
You wait: 5 seconds of silence 😴
```

### With streaming (what I built)

```
LLM writes:     [sentence 1]█████[sentence 2]█████[sentence 3]█████
Piper makes:            [1]██        [2]██         [3]██
Speakers play:              🔊 sentence 1 🔊 sentence 2   🔊 sentence 3
                ↑
You wait: about 1 second 🙂
```

Three parts make this work:

### 1. The sentence buffer

The LLM sends tiny pieces like `"The"`, `" sky"`, `" is"`. Piper needs whole sentences to sound natural. `SentenceBuffer` collects the pieces and gives back a sentence **as soon as it's complete**.

It's smarter than just splitting at every full stop:

- **Abbreviations:** "Dr. Smith" and "e.g. this" are not sentence ends
- **Numbers:** "3.50" is not a sentence end (no space after the dot)
- **Initials:** "J. K. Rowling" stays together
- **Line breaks** count as sentence ends, so each list item is spoken separately
- **Very long sentences** (over 200 characters) are split at a comma, so speech can start sooner
- **Code blocks** between ` ``` ` marks are skipped completely, even if the marks arrive split across two pieces

### 2. Cleaning text for speech

Even with a good system prompt, the LLM sometimes uses markdown. `clean_for_speech()` removes it before Piper sees it:

| LLM wrote | Piper says |
|-----------|------------|
| `**Drink** water` | Drink water |
| `## Tips` | Tips |
| `- Tea` | Tea |
| `[the docs](https://...)` | the docs |
| `https://example.com` | a link |
| `Great idea 😀` | Great idea |

It's careful not to break words like `my_var_name`, where the underscores are part of the name.

### 3. The speaker with two threads

A **thread** lets a program do more than one thing at the same time. `Speaker` uses two threads, connected by **queues** (a queue is a waiting line: first in, first out):

```
say("Hi.") ──► [text queue] ──► synth thread ──► [audio queue] ──► play thread ──► 🔊
                                  (Piper)                           (sounddevice)
```

- While **sentence 1 is playing**, **sentence 2 is already being made**. So there's almost no gap between sentences.
- The main program just calls `speaker.say(sentence)` and carries on reading the LLM's answer. It never waits.

### Stopping in the middle (Ctrl+C)

If I press Ctrl+C while it's answering:
- the connection to Ollama is closed, so Ollama **stops writing**
- the speaker **stops playing** and throws away any sentences still waiting

To throw away the waiting sentences safely, every `stop()` increases a counter called the **generation**. Any sentence from an older generation is ignored, even if a thread was already working on it.

If Piper fails on one sentence, the error is saved and shown, but the threads **keep running**. One bad sentence doesn't break the whole app.

---

## Measuring Speed

After each answer, the app shows a line like this:

```
  [first word 0.45s | first audio 1.10s | 18.3 tokens/s | total 3.20s]
```

| Number | What it means | Why it matters |
|--------|---------------|----------------|
| **first word** | Time until the LLM sent its first piece | How fast the model starts |
| **first audio** | Time until I **heard** the first sound | **What actually matters in a voice agent** |
| **tokens/s** | How fast the LLM writes | Faster = shorter waits |
| **total** | Time until the LLM finished writing | Less important, since speech has already started |

`/stats` shows even more, including how many tokens the model had to **read** (the whole conversation). This number grows as the conversation gets longer, which is one more reason to trim memory.

---

## Project Structure

Files marked **NEW** were added this week.

```
voice_agent/
│
├── ask.py               # NEW - Week 3 mini project
├── say.py               # NEW - quick Piper test
├── note_taker.py        # Week 2 mini project
├── evaluate_stt.py      # Week 2 accuracy tool
├── notes_store.py       # Week 2
├── mic_tester.py        # Week 1 mini project
├── config.py            # All settings (Week 3 settings added)
├── requirements.txt
├── .gitignore
├── README.md
│
├── docs/
│   ├── WEEK1.md
│   └── WEEK2.md
│
├── audio/               # Week 1 + 2 (unchanged)
│
├── stt/                 # Week 2 (unchanged)
│
├── llm/                 # NEW - the "brain"
│   ├── __init__.py
│   ├── exceptions.py    # LLMError
│   ├── ollama_client.py # talks to Ollama, streams answers
│   ├── memory.py        # conversation memory
│   └── prompts.py       # system prompt
│
├── tts/                 # NEW - the "voice"
│   ├── __init__.py
│   ├── exceptions.py    # TTSError
│   ├── piper_tts.py     # Piper wrapper
│   ├── text_cleaner.py  # clean text + split into sentences
│   └── speaker.py       # speak in the background (2 threads)
│
├── tests/
│   ├── test_audio.py    # Week 1
│   ├── test_stt.py      # Week 2
│   └── test_llm_tts.py  # NEW - Week 3
│
├── models/              # Whisper models (not uploaded to Git)
├── voices/              # Piper voices (not uploaded to Git)
├── conversations/       # Saved chats (not uploaded to Git)
├── notes/               # Saved notes (not uploaded to Git)
└── temp/                # Recordings (not uploaded to Git)
```

---

## What Each New File Does

### `ask.py` — the main program

Checks that Ollama is running and the model is downloaded, loads the model and the voice, then waits for questions. While the answer streams in, it **prints** each piece and **speaks** each finished sentence.

If the Piper voice is missing, it doesn't crash. It tells you how to download it and carries on in **text-only** mode.

### `say.py` — quick Piper test

Tests Piper on its own, without the LLM:

```bash
python say.py "Hello, this is my local voice."
python say.py "Hello" --speed 0.8
python say.py "Hello" --out temp/hello.wav
```

It also prints how long Piper took, and its RTF (from Week 2: processing time ÷ audio length).

### `llm/ollama_client.py` — talking to Ollama

- `check()`: is Ollama running, and is the model downloaded? If not, it tells you the exact command to fix it.
- `preload()`: loads the model into memory at startup.
- `chat(messages, on_token)`: sends the conversation and streams back the answer. `on_token` is called for every piece of text. It returns the full answer and a `ChatStats` object with all the timings.

All the different network problems (Ollama not running, timeout, model missing, an error in the middle of the answer) become one clear error type, `LLMError`, with a helpful message.

### `llm/memory.py` — conversation memory

The `ConversationMemory` class. It stores messages, builds the list to send (system prompt first), trims old turns, and can save and load conversations as JSON.

### `llm/prompts.py` — the system prompt

The voice assistant rules described in [Prompting](#prompting), plus today's date.

### `tts/piper_tts.py` — Piper wrapper

- `load()`: loads the voice. If the files are missing, the error message shows the exact download command.
- `synthesize(text)`: cleans the text, runs Piper, and returns the audio and sample rate.
- `save(text, path)`: saves speech as a WAV file (it reuses `save_wav` from Week 1).

Like the Whisper wrapper in Week 2, you can pass in a **fake voice** for testing.

### `tts/text_cleaner.py` — preparing text for speech

`clean_for_speech()` and `SentenceBuffer`, described in [Speaking While the LLM Is Still Writing](#speaking-while-the-llm-is-still-writing).

### `tts/speaker.py` — speaking in the background

The two-thread `Speaker`. Its main methods:
- `say(text)`: add a sentence to the queue
- `wait()`: wait until everything has been spoken
- `stop()`: stop right now and forget the queue
- `close()`: shut the threads down when the app ends

---

## Setup

### 1. Install Python packages

```bash
pip install -r requirements.txt
```

New this week:
- **requests**: talks to Ollama's HTTP API
- **piper-tts**: the text-to-speech engine

### 2. Install Ollama and download a model

Download Ollama from [ollama.com](https://ollama.com) and install it. Then:

```bash
ollama pull llama3.2:3b
```

This is about a 2 GB download. On a slower or older computer, try `llama3.2:1b` instead, and change `OLLAMA_MODEL` in `config.py`.

Quick test that it works:

```bash
ollama run llama3.2:3b "Say hello in one sentence."
```

### 3. Download a Piper voice

```bash
python -m piper.download_voices en_US-lessac-medium --download-dir voices
```

Run `python -m piper.download_voices` with no voice name to see all available voices.

Test it:

```bash
python say.py "Hello! My voice is working."
```

After these downloads, **everything works offline**.

---

## How to Use It

```bash
python ask.py
```

Type a question and press Enter:

```
You: Why is the sky blue?
AI: Sunlight is made of many colors, and the air scatters blue light much more than
red light, so blue reaches our eyes from every direction in the sky.
  [first word 0.41s | first audio 1.05s | 21.4 tokens/s | total 2.30s]

You: Why not purple then?
AI: ...
```

*(Your answer and numbers will be different. They depend on the model and your computer.)*

The second question works because of the conversation memory: the model knows "then" refers to the sky.

### Commands

| Command | What it does |
|---------|--------------|
| `/voice` | Turn speaking on or off |
| `/clear` | Forget the conversation |
| `/history` | Show what the model remembers |
| `/stats` | Show detailed timings for the last answer |
| `/say TEXT` | Speak some text with Piper (no LLM) |
| `/save` | Save the conversation to `conversations/` |
| `/help` | Show the commands |
| `/quit` | Exit |

Press **Ctrl+C** while it's answering to stop it.

---

## My Results

*(Fill in after running on your own computer. Ask the same 3–5 questions for each model.)*

| LLM model | First word | First audio | Tokens/s | Answer quality |
|-----------|------------|-------------|----------|----------------|
| `llama3.2:1b` | | | | |
| `llama3.2:3b` | | | | |
| *(another model)* | | | | |

| Piper voice | Sounds natural? | Speed (RTF from `say.py`) |
|-------------|-----------------|---------------------------|
| `en_US-lessac-medium` | | |
| *(another voice)* | | |

My computer: *(CPU, RAM, GPU if any)*

---

## Running the Tests

```bash
python -m pytest
```

You should see:

```
49 passed
```

The tests don't need Ollama, a Piper voice, or speakers. The new Week 3 tests check:

- **Text cleaning:** markdown, links, and emojis are removed, but `snake_case` names are kept.
- **Sentence buffer:** sentences come out while the stream is still going. Abbreviations, numbers, initials, list items, long sentences, and split code fences are all handled.
- **Memory:** message order, trimming by turns and by size, removing a failed question, and saving and loading.
- **Ollama client with a fake server:** the test starts a tiny **fake Ollama server** on my computer that streams back answers just like the real one. This tests my real HTTP code from start to end: streaming, stats, a missing model, an error in the middle of the answer, and Ollama not running at all.
- **Piper wrapper with a fake voice:** audio chunks are joined correctly, markdown is cleaned before speaking, and a missing voice gives the download command.
- **Speaker with fake playback:** sentences play in the right order, `stop()` throws away waiting sentences, and the threads survive errors.

The fake server was new for me. It's more work than a simple fake object, but it tests much more, because it goes through real network code.

---

## Settings You Can Change

All in `config.py`.

### LLM (Ollama)

| Setting | Default | What it does |
|---------|---------|--------------|
| `OLLAMA_URL` | `"http://localhost:11434"` | Where Ollama is running |
| `OLLAMA_MODEL` | `"llama3.2:3b"` | Which model to use |
| `OLLAMA_TEMPERATURE` | `0.7` | 0 = same answer every time, higher = more creative |
| `OLLAMA_NUM_CTX` | `4096` | Context window size in tokens |
| `OLLAMA_KEEP_ALIVE` | `"30m"` | How long the model stays loaded after use |
| `OLLAMA_TIMEOUT` | `120` | Seconds to wait before giving up |
| `MEMORY_MAX_TURNS` | `10` | How many question-answer pairs to remember |
| `MEMORY_MAX_CHARS` | `12000` | Size limit for memory (about 3,000 tokens) |

### Voice (Piper)

| Setting | Default | What it does |
|---------|---------|--------------|
| `PIPER_VOICE` | `"en_US-lessac-medium"` | Which voice to use |
| `PIPER_LENGTH_SCALE` | `1.0` | Speed: lower = faster, higher = slower |
| `PIPER_VOLUME` | `1.0` | Volume |
| `PIPER_USE_CUDA` | `False` | Use an NVIDIA GPU (needs `onnxruntime-gpu`) |
| `SPEAK_ANSWERS` | `True` | Start with voice on or off |
| `SENTENCE_MAX_CHARS` | `200` | Split sentences longer than this |

You can also edit the system prompt in `llm/prompts.py`.

---

## Problems and How to Fix Them

**"Can't reach Ollama... Is it running?"**
Start the Ollama app, or run `ollama serve` in another terminal.

**"Model 'llama3.2:3b' is not downloaded"**
Run `ollama pull llama3.2:3b`. Run `ollama list` to see the exact names of the models you have.

**"Piper voice not found"**
Download it (see [Setup](#setup)). Check that **both** files are in `voices/`: the `.onnx` file and the `.onnx.json` file.

**The first answer is slow, the rest are fast**
That's the model loading into memory. The app preloads it at startup to help. If it happens again after a break, the model was unloaded. Increase `OLLAMA_KEEP_ALIVE`.

**Answers are slow in general**
- Try a smaller model like `llama3.2:1b`.
- Run `/clear`. A long conversation means more text for the model to read each time.
- Close other heavy programs. LLMs use a lot of memory.

**Answers are too long, or full of lists and symbols**
Small models don't always follow the system prompt perfectly. Make the rules in `llm/prompts.py` stricter, or try a different model. `clean_for_speech()` removes most symbols anyway.

**The model writes a long "thinking" section before answering**
Some models (called "reasoning" or "thinking" models) do this. It's too slow for a voice agent. Use a normal model like `llama3.2`.

**The voice is too fast or too slow**
Change `PIPER_LENGTH_SCALE` (lower = faster).

**There are gaps between sentences**
This can happen on slower computers when Piper takes longer to make a sentence than it takes to play the one before. Try a `low` quality voice, which is faster.

**"Out of memory" error from Ollama**
The model is too big for your computer. Try a smaller model, or a smaller `OLLAMA_NUM_CTX`.

---

## Small Experiments to Try

- Ask the same question with `OLLAMA_TEMPERATURE = 0` three times, then with `1.2`. How different are the answers?
- Remove the "no markdown" rule from the system prompt. How much worse does it sound?
- Remove the date line from the system prompt, restart, and ask "What's today's date?"
- Set `SPEAK_ANSWERS = True` and compare **first word** and **first audio** in the stats. How much delay does Piper add?
- Set `SENTENCE_MAX_CHARS = 60`. Does speech start sooner? Does it sound choppier?
- Set `MEMORY_MAX_TURNS = 1`. Ask a question, then a follow-up with "it". Does the model still understand?
- Try `llama3.2:1b` vs `llama3.2:3b` vs another model. Fill in the [My Results](#my-results) table.
- Try `en_US-lessac-medium` vs a `low` or `high` voice with `say.py`. Compare how they sound and their RTF.

---

## What's Next (Week 4)

All the parts now exist on their own:

| Part | Week |
|------|------|
| 🎤 Hear (record until silence) | Week 1 + 2 |
| 📝 Understand (Whisper) | Week 2 |
| 🧠 Think (Ollama + memory) | Week 3 |
| 🔊 Speak (Piper) | Week 3 |

Next week, I'll **connect them all into one loop**: speak → Whisper → LLM → Piper → listen again. I'll also work on:

- **The agent loop:** keep listening and answering, turn after turn
- **Memory** that lasts between sessions
- **Error handling** so one failure doesn't stop the agent
- **Logging** to a file, so I can see what happened later
- **Latency measurement** for every step, to find what's slow

That will be the complete local voice agent.
