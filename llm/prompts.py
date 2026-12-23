"""System prompts.

The system prompt is a hidden first message that tells the model how to behave.
The user never sees it, but it shapes every answer.
"""

from datetime import date

# Answers will be SPOKEN, so we ask for short, plain sentences.
# Markdown like **bold** or bullet lists sounds strange when read out loud.
VOICE_ASSISTANT_PROMPT = """You are a helpful voice assistant running locally on the user's own computer.
Your answers are read out loud by a text-to-speech voice, so follow these rules:
- Keep answers short: one to three sentences, unless the user asks for more detail.
- Give the direct answer first, then add detail only if it helps.
- Use plain spoken language. Never use markdown, bullet points, tables, headings, code blocks or emojis.
- Write symbols and units the way people say them, for example "5 km" becomes "five kilometers".
- If you are not sure about something, say so briefly instead of guessing.
Today's date is {today}."""


def build_system_prompt(template: str = VOICE_ASSISTANT_PROMPT, today: date | None = None) -> str:
    """Fill in today's date. LLMs don't know the current date unless we tell them."""
    return template.format(today=(today or date.today()).strftime("%A, %d %B %Y"))
