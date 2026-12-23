"""Prepare LLM text for speaking.

Two jobs:
1. clean_for_speech(): remove things that sound bad when read out loud
   (markdown symbols, links, emojis).
2. SentenceBuffer: the LLM streams text in tiny pieces ("The", " sky", " is").
   We collect the pieces and hand out COMPLETE sentences, so each sentence
   can be spoken as soon as it's finished, without waiting for the whole answer.
"""

import re

# Words that end with a dot but don't end a sentence.
ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
                 "e.g", "i.e", "approx", "fig", "no", "vol"}

_EMOJI = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0000FE0F\U0000200D]")
# Sentence end: . ! or ? (maybe followed by a closing quote/bracket) and then a space,
# or a line break (LLMs often put each list item on its own line).
_BOUNDARY = re.compile(r"[.!?]+[\"')\]]*\s+|\n+")


def clean_for_speech(text: str) -> str:
    text = re.sub(r"`([^`]*)`", r"\1", text)                          # `code` -> code
    text = text.replace("`", "")
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)              # [text](url) -> text
    text = re.sub(r"https?://\S+", "a link", text)                    # bare URLs
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.M)         # # Heading
    text = re.sub(r"^\s*(?:[-*+\u2022]|\d+[.)])\s+", "", text, flags=re.M)  # - item / 1. item
    # **bold**, *italic*, __bold__, _italic_ (but not snake_case_words)
    text = re.sub(r"(?<!\w)(\*\*|__|\*|_)(?=\S)(.+?)(?<=\S)\1(?!\w)", r"\2", text)
    text = text.replace("*", "")
    text = _EMOJI.sub("", text)
    return " ".join(text.split())


class SentenceBuffer:
    def __init__(self, max_chars: int = 200):
        self.max_chars = max_chars
        self._raw = ""        # text not yet checked for ``` code fences
        self._text = ""       # speakable text waiting to become a sentence
        self._in_code = False

    def add(self, piece: str) -> list[str]:
        """Add a streamed piece. Returns any sentences that are now complete."""
        self._raw += piece
        self._skip_code_blocks()
        return self._pop_sentences()

    def flush(self) -> list[str]:
        """Call at the end of the answer: returns whatever text is left."""
        if not self._in_code:
            self._text += self._raw
        self._raw = ""
        self._in_code = False
        rest = clean_for_speech(self._text)
        self._text = ""
        return [rest] if rest else []

    def _skip_code_blocks(self) -> None:
        """Code blocks are useless when spoken, so drop everything between ``` fences.

        A fence can arrive split over two pieces ("``" + "`"), so we hold back
        up to two trailing backticks until we know what they are.
        """
        while True:
            fence = self._raw.find("```")
            if self._in_code:
                if fence == -1:
                    self._raw = self._raw[-2:]
                    return
                self._raw = self._raw[fence + 3:]
                self._in_code = False
            else:
                if fence == -1:
                    held = len(self._raw) - len(self._raw.rstrip("`"))
                    held = min(held, 2)
                    self._text += self._raw[:len(self._raw) - held]
                    self._raw = self._raw[len(self._raw) - held:]
                    return
                self._text += self._raw[:fence] + "\n"
                self._raw = self._raw[fence + 3:]
                self._in_code = True

    def _pop_sentences(self) -> list[str]:
        sentences = []
        while True:
            cut = self._find_boundary(self._text)
            if cut is None:
                if len(self._text) <= self.max_chars:
                    break
                cut = self._soft_cut(self._text)
            sentence, self._text = self._text[:cut], self._text[cut:]
            cleaned = clean_for_speech(sentence)
            if cleaned:
                sentences.append(cleaned)
        return sentences

    @staticmethod
    def _find_boundary(text: str) -> int | None:
        for match in _BOUNDARY.finditer(text):
            if match.group().startswith("."):
                words = text[:match.start()].split()
                last = words[-1].lower() if words else ""
                # "Dr. Smith", "e.g. this", "J. K. Rowling" -> not the end of a sentence
                if last in ABBREVIATIONS or (len(last) == 1 and last.isalpha()):
                    continue
            return match.end()
        return None

    def _soft_cut(self, text: str) -> int:
        """Very long sentence: cut after a comma or space so speech can start."""
        window = text[:self.max_chars]
        for mark in (", ", "; ", ": ", " "):
            pos = window.rfind(mark)
            if pos > 0:
                return pos + len(mark)
        return self.max_chars
