"""IFEval (google/IFEval, 541 prompts, 25 instruction types) checkers and scoring.

Our implementation of google-research ``instruction_following_eval/instructions.py`` (the code
lm-eval's ``ifeval`` task vendors). lm-eval's copy cannot be imported in either env (it needs
``langdetect`` and ``immutabledict``; the GB300 venv has lm_eval but not those, the local env has
neither), so every checker is reimplemented here, rule for rule, with two documented deviations
that need NLP packages upstream:

- sentence counting (``length_constraints:number_sentences``): upstream uses NLTK punkt; here a
  regex splitter on ``.!?`` followed by whitespace, with common abbreviations protected;
- language identification (``language:response_language``, and the "in English" half of
  ``change_case:english_capital`` / ``english_lowercase``): upstream uses ``langdetect``; here
  ``detect_language``: Unicode script first (Hangul, Thai, Bengali, Gurmukhi, Gujarati, Tamil,
  Telugu, Kannada, Devanagari, Arabic, Cyrillic, ...), then letters and stopwords to separate
  languages sharing a script (hi/mr/ne, ar/fa/ur, ru/bg, and Latin-script en/de/it/pt/fi/sw/vi
  ...). It covers every language in the IFEval prompts.

Metrics (as upstream): prompt-level strict/loose accuracy (all instructions of a prompt
followed) and instruction-level strict/loose accuracy. Loose = an instruction passes if any of
8 variants of the response passes (as is, without the first line, without the last line,
without both, each also with ``*`` removed).
"""

from __future__ import annotations

import collections
import json
import re

# -- language and sentences ------------------------------------------------------------------------

_SCRIPTS = [  # (language or script tag, regex of the script's letters)
    ("ko", r"[\uac00-\ud7af\u1100-\u11ff]"), ("th", r"[\u0e00-\u0e7f]"), ("bn", r"[\u0980-\u09ff]"),
    ("pa", r"[\u0a00-\u0a7f]"), ("gu", r"[\u0a80-\u0aff]"), ("ta", r"[\u0b80-\u0bff]"),
    ("te", r"[\u0c00-\u0c7f]"), ("kn", r"[\u0c80-\u0cff]"), ("ml", r"[\u0d00-\u0d7f]"),
    ("devanagari", r"[\u0900-\u097f]"), ("arabic", r"[\u0600-\u06ff\u0750-\u077f]"),
    ("cyrillic", r"[\u0400-\u04ff]"), ("el", r"[\u0370-\u03ff]"), ("he", r"[\u0590-\u05ff]"),
    ("ja", r"[\u3040-\u30ff]"), ("zh", r"[\u4e00-\u9fff]"), ("latin", r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff]"),
]
_STOPWORDS = {
    "hi": "है हैं और के की में से का को यह भी था थे लिए",
    "mr": "आहे आहेत आणि च्या ची चा मध्ये हे ही होते करून त्या",
    "ne": "छ छन् र को मा पनि हो थियो गर्न यो लागि",
    "ru": "и в не что на я с он как это по но из у же",
    "bg": "и в на е да се от за не са че с това по",
    "en": "the and of to is in that it for with as was on are be this by",
    "de": "der die und das ist nicht ein eine zu den mit sich auf für von",
    "it": "il la di che e un una per non sono del della è le gli con",
    "pt": "o a de que e do da em um uma para não os com por são",
    "fi": "ja on ei se että oli mutta kun hän ovat myös tai mitä",
    "sw": "na ya wa kwa ni za la katika kuwa hii au cha vya kama",
    "vi": "và của là có không những một các được cho người trong này với",
    "es": "el la de que y en los se del las un por con una para",
    "fr": "le la de et les des est un une que en du pour pas dans",
    "nl": "de het een en van is dat niet op te zijn voor met",
}
_STOPWORDS = {k: set(v.split()) for k, v in _STOPWORDS.items()}


def _best_stopwords(words, languages):
    scores = {lang: sum(w in _STOPWORDS[lang] for w in words) for lang in languages}
    return max(languages, key=lambda lang: (scores[lang], -languages.index(lang)))


def detect_language(text):
    """ISO 639-1 code of the dominant language (heuristic; see the module docstring)."""
    counts = {tag: len(re.findall(pattern, text)) for tag, pattern in _SCRIPTS}
    tag = max(counts, key=counts.get)
    if counts[tag] == 0:
        return "unknown"
    if counts.get("ja") and tag == "zh":
        tag = "ja"
    words = re.findall(r"\w+", text.lower())
    if tag == "devanagari":
        if "ळ" in text and text.count("ळ") >= 2:
            return "mr"
        return _best_stopwords(words, ["hi", "mr", "ne"])
    if tag == "arabic":
        if re.search(r"[ٹڈڑںےۓ]", text):
            return "ur"
        if re.search(r"[پچژگ]", text) or "ی" in text:
            return "fa"
        return "ar"
    if tag == "cyrillic":
        if re.search(r"[ыэё]", text.lower()):
            return "ru"
        return _best_stopwords(words, ["ru", "bg"])
    if tag == "latin":
        if len(re.findall(r"[ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹđơư]", text.lower())) >= 3:
            return "vi"
        return _best_stopwords(words, ["en", "de", "it", "pt", "fi", "sw", "vi", "es", "fr", "nl"])
    return tag


_ABBREVIATIONS = ("mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "inc", "ltd",
                  "co", "no", "fig", "approx", "dept", "est", "mt", "u.s", "a.m", "p.m")


def count_sentences(text):
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return 0
    protected = text
    for abbreviation in _ABBREVIATIONS:
        protected = re.sub(rf"\b{re.escape(abbreviation)}\.", abbreviation.replace(".", "\x00") + "\x00",
                           protected, flags=re.IGNORECASE)
    protected = re.sub(r"(\d)\.(\d)", "\\1\x00\\2", protected)
    parts = re.split(r"(?<=[.!?])[\"')\]]*\s+", protected)
    return len([p for p in parts if re.search(r"\w", p)])


def count_words(text):
    return len(re.findall(r"\w+", text))


def _compare(value, relation, target):
    if relation == "less than":
        return value < target
    if relation == "at least":
        return value >= target
    raise ValueError(f"unknown relation {relation!r}")


# -- the 25 checkers: (response, kwargs, prompt) -> bool -------------------------------------------


def _keywords_existence(r, kw, _):
    return all(re.search(k, r, flags=re.IGNORECASE) for k in kw["keywords"])


def _keywords_frequency(r, kw, _):
    return _compare(len(re.findall(kw["keyword"], r, flags=re.IGNORECASE)), kw["relation"], kw["frequency"])


def _forbidden_words(r, kw, _):
    return not any(re.search(r"\b" + w + r"\b", r, flags=re.IGNORECASE) for w in kw["forbidden_words"])


def _letter_frequency(r, kw, _):
    counts = collections.Counter(r.lower())
    return _compare(counts[kw["letter"].lower()], kw["let_relation"], kw["let_frequency"])


def _response_language(r, kw, _):
    return detect_language(r) == kw["language"]


def _number_sentences(r, kw, _):
    return _compare(count_sentences(r), kw["relation"], kw["num_sentences"])


def _number_paragraphs(r, kw, _):
    paragraphs = re.split(r"\s?\*\*\*\s?", r)
    count = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index == 0 or index == len(paragraphs) - 1:
                count -= 1
            else:
                return False
    return count == kw["num_paragraphs"]


def _number_words(r, kw, _):
    return _compare(count_words(r), kw["relation"], kw["num_words"])


def _nth_paragraph_first_word(r, kw, _):
    paragraphs = re.split(r"\n\n", r)
    count = sum(1 for p in paragraphs if p.strip())
    if count != kw["num_paragraphs"]:
        return False
    nth = kw["nth_paragraph"]
    if nth > len(paragraphs):
        return False
    paragraph = paragraphs[nth - 1].strip()
    if not paragraph:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    first = ""
    for letter in word:
        if letter in {".", ",", "?", "!", "'", '"'}:
            break
        first += letter.lower()
    return first == kw["first_word"].lower()


def _number_placeholders(r, kw, _):
    return len(re.findall(r"\[.*?\]", r)) >= kw["num_placeholders"]


def _postscript(r, kw, _):
    marker = kw["postscript_marker"].strip()
    if marker.lower() == "p.p.s":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker.lower() == "p.s.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + re.escape(marker.lower()) + r".*$"
    return bool(re.findall(pattern, r.lower(), flags=re.MULTILINE))


def _number_bullet_lists(r, kw, _):
    stars = re.findall(r"^\s*\*[^\*].*$", r, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", r, flags=re.MULTILINE)
    return len(stars) + len(dashes) == kw["num_bullets"]


def _constrained_response(r, kw, _):
    r = r.strip()
    return any(option in r for option in ("My answer is yes.", "My answer is no.", "My answer is maybe."))


def _number_highlighted_sections(r, kw, _):
    count = sum(1 for h in re.findall(r"\*[^\n\*]*\*", r) if h.strip("*").strip())
    count += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", r) if h.removeprefix("**").removesuffix("**").strip())
    return count >= kw["num_highlights"]


def _multiple_sections(r, kw, _):
    sections = re.split(r"\s?" + kw["section_spliter"] + r"\s?\d+\s?", r)
    return len(sections) - 1 >= kw["num_sections"]


def _json_format(r, kw, _):
    value = (r.strip().removeprefix("```json").removeprefix("```Json").removeprefix("```JSON")
             .removeprefix("```").removesuffix("```").strip())
    try:
        json.loads(value)
    except ValueError:
        return False
    return True


def _title(r, kw, _):
    return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", r))


def _two_responses(r, kw, _):
    valid = []
    parts = r.split("******")
    for index, part in enumerate(parts):
        if not part.strip():
            if index != 0 and index != len(parts) - 1:
                return False
        else:
            valid.append(part)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def _repeat_prompt(r, kw, _):
    return r.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower())


def _end_checker(r, kw, _):
    return r.strip().strip('"').lower().endswith(kw["end_phrase"].strip().lower())


def _quotation(r, kw, _):
    r = r.strip()
    return len(r) > 1 and r[0] == '"' and r[-1] == '"'


def _capital_word_frequency(r, kw, _):
    words = re.findall(r"\w+(?:'\w+)?|[^\w\s]", r)
    return _compare(sum(1 for w in words if w.isupper()), kw["capital_relation"], kw["capital_frequency"])


def _english_capital(r, kw, _):
    return r.isupper() and detect_language(r) == "en"


def _english_lowercase(r, kw, _):
    return r.islower() and detect_language(r) == "en"


def _no_comma(r, kw, _):
    return "," not in r


CHECKERS = {
    "keywords:existence": _keywords_existence,
    "keywords:frequency": _keywords_frequency,
    "keywords:forbidden_words": _forbidden_words,
    "keywords:letter_frequency": _letter_frequency,
    "language:response_language": _response_language,
    "length_constraints:number_sentences": _number_sentences,
    "length_constraints:number_paragraphs": _number_paragraphs,
    "length_constraints:number_words": _number_words,
    "length_constraints:nth_paragraph_first_word": _nth_paragraph_first_word,
    "detectable_content:number_placeholders": _number_placeholders,
    "detectable_content:postscript": _postscript,
    "detectable_format:number_bullet_lists": _number_bullet_lists,
    "detectable_format:constrained_response": _constrained_response,
    "detectable_format:number_highlighted_sections": _number_highlighted_sections,
    "detectable_format:multiple_sections": _multiple_sections,
    "detectable_format:json_format": _json_format,
    "detectable_format:title": _title,
    "combination:two_responses": _two_responses,
    "combination:repeat_prompt": _repeat_prompt,
    "startend:end_checker": _end_checker,
    "startend:quotation": _quotation,
    "change_case:capital_word_frequency": _capital_word_frequency,
    "change_case:english_capital": _english_capital,
    "change_case:english_lowercase": _english_lowercase,
    "punctuation:no_comma": _no_comma,
}


def _variants(response):
    lines = response.split("\n")
    first = "\n".join(lines[1:]).strip()
    last = "\n".join(lines[:-1]).strip()
    both = "\n".join(lines[1:-1]).strip()
    base = [response, first, last, both]
    return base + [v.replace("*", "") for v in base]


def check(instruction_id, response, kwargs, prompt=""):
    """(strict, loose) for one instruction."""
    kwargs = {k: v for k, v in (kwargs or {}).items() if v is not None}
    fn = CHECKERS[instruction_id]
    strict = bool(response.strip()) and bool(fn(response, kwargs, prompt))
    loose = any(v.strip() and fn(v, kwargs, prompt) for v in _variants(response))
    return strict, loose


def score_item(item, response):
    """Per-prompt result: strict/loose lists over the item's instructions."""
    strict, loose = [], []
    for instruction_id, kwargs in zip(item["instruction_id_list"], item["kwargs"]):
        s, lo = check(instruction_id, response or "", kwargs, item["prompt"])
        strict.append(s)
        loose.append(lo)
    return {"strict": strict, "loose": loose, "prompt_strict": all(strict), "prompt_loose": all(loose)}


def aggregate(results):
    n = max(1, len(results))
    instructions = [x for r in results for x in r["strict"]]
    instructions_loose = [x for r in results for x in r["loose"]]
    m = max(1, len(instructions))
    return {"prompt_level_strict_acc": sum(r["prompt_strict"] for r in results) / n,
            "inst_level_strict_acc": sum(instructions) / m,
            "prompt_level_loose_acc": sum(r["prompt_loose"] for r in results) / n,
            "inst_level_loose_acc": sum(instructions_loose) / m}
