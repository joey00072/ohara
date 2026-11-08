"""Answer extraction and equivalence for GSM8K, MATH-500 and AIME (no sympy, no math-verify).

Extraction: the last ``\\boxed{...}`` / ``\\fbox{...}`` (balanced braces); Minerva's
"Final Answer: The final answer is X. I hope it is correct."; "The answer is X" (GSM8K CoT);
the last number as a fallback where the task allows it.

Equivalence (``is_equiv``), in order:

1. string match after normalization: Hendrycks MATH ``strip_string`` (``\\left``/``\\right``,
   ``dfrac``/``tfrac``, degrees, ``\\%``, ``$``, units after ``\\text{ ``, ``x=`` prefixes,
   ``\\frac12`` / ``a/b`` / ``\\sqrt3`` repairs, spaces) plus ``\\text{..}``/``\\mathrm{..}``
   unwrapping, thousands separators and a trailing period;
2. numeric match: both sides evaluate as real numbers (integers, decimals, ``\\frac``,
   ``\\sqrt``, ``\\pi``, ``+-*/^``, implicit products, mixed numbers like ``2\\frac{1}{2}``),
   within a relative 1e-6;
3. comma lists: tuples/intervals elementwise with the same brackets; bare lists (sets of
   solutions) as an unordered match;
4. a lone letter choice (``(C)`` == ``C``).

AIME answers are integers 0-999 (``025`` == ``25``); GSM8K golds are the number after ``####``.
"""

from __future__ import annotations

import math
import re

# -- extraction ------------------------------------------------------------------------------------


def last_boxed(text):
    """Contents of the last ``\\boxed{..}`` / ``\\fbox{..}`` (or ``\\boxed 5``); None if absent."""
    if not text:
        return None
    index = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if index < 0:
        return None
    rest = text[index:]
    rest = rest[len("\\boxed"):] if rest.startswith("\\boxed") else rest[len("\\fbox"):]
    if rest.startswith(" ") and not rest.lstrip().startswith("{"):
        return rest.strip().split("$")[0].split()[0] if rest.strip() else None
    rest = rest.lstrip()
    if not rest.startswith("{"):
        return None
    depth = 0
    for i, ch in enumerate(rest):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return rest[1:i]
    return None


_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
_MINERVA = re.compile(r"Final Answer: The final answer is(.*?)\. I hope it is correct\.", re.S)
_THE_ANSWER = re.compile(r"[Tt]he (?:final )?answer is[:\s]*(.+?)(?:\.\s|\.$|\n|$)")


def last_number(text):
    """The last number in ``text`` (commas dropped, trailing ``.`` removed); None if none."""
    if not text:
        return None
    found = _NUMBER.findall(text)
    if not found:
        return None
    value = found[-1].replace(",", "").rstrip(".")
    return value or None


def extract_answer(text, style="boxed"):
    """``style``: ``boxed`` (boxed only), ``minerva`` (Final Answer line, then boxed),
    ``gsm8k`` (boxed, "The answer is", last number), ``aime`` (boxed, then last integer)."""
    if text is None:
        return None
    if style == "minerva":
        match = _MINERVA.findall(text)
        if match:
            return match[-1].strip()
        return last_boxed(text)
    boxed = last_boxed(text)
    if boxed is not None or style == "boxed":
        return boxed
    if style == "gsm8k":
        match = _THE_ANSWER.findall(text)
        if match:
            number = last_number(match[-1])
            if number is not None:
                return number
        return last_number(text)
    if style == "aime":
        found = re.findall(r"\d+", text)
        return found[-1] if found else None
    raise ValueError(f"unknown style {style!r}")


def gsm8k_gold(answer):
    return answer.split("####")[-1].strip().replace(",", "")


# -- normalization (Hendrycks MATH strip_string + extras) ------------------------------------------


def _fix_fracs(string):
    substrs = string.split("\\frac")
    new = substrs[0]
    for substr in substrs[1:]:
        new += "\\frac"
        if substr[:1] == "{":
            new += substr
            continue
        if len(substr) < 2:
            return string
        a, b = substr[0], substr[1]
        if b != "{":
            new += "{" + a + "}{" + b + "}" + substr[2:]
        else:
            new += "{" + a + "}" + b + substr[2:]
    return new


def _fix_a_slash_b(string):
    match = re.fullmatch(r"(-?\d+)/(\d+)", string)
    return f"\\frac{{{match[1]}}}{{{match[2]}}}" if match else string


def _fix_sqrt(string):
    return re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", string)


def _unwrap_text(string):
    previous = None
    while previous != string:
        previous = string
        string = re.sub(r"\\(?:text|textbf|textit|mathrm|mathbf|mbox|operatorname)\s*\{([^{}]*)\}", r"\1", string)
    return string


def normalize(answer):
    if answer is None:
        return None
    s = str(answer).strip()
    s = s.replace("\n", "").replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", " ")
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\displaystyle", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("°", "").replace("\\circ", "")
    s = s.replace("\\$", "").replace("$", "")
    if "\\text{ " in s:  # Hendrycks remove_right_units
        s = s.split("\\text{ ")[0]
    s = _unwrap_text(s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    if s.count("=") == 1 and len(s.split("=")[0].strip()) <= 2:
        s = s.split("=")[1]
    s = _fix_sqrt(s).replace(" ", "")
    s = _fix_fracs(s)
    s = _fix_a_slash_b(s)
    s = s.rstrip(".")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    if s == "0.5":
        s = "\\frac{1}{2}"
    return s


# -- numeric evaluation ------------------------------------------------------------------------------


class _Parser:
    """Recursive-descent evaluator for numeric LaTeX: raises ValueError on anything else."""

    def __init__(self, text):
        self.s, self.i = text, 0

    def peek(self):
        return self.s[self.i] if self.i < len(self.s) else ""

    def eat(self, token):
        if self.s.startswith(token, self.i):
            self.i += len(token)
            return True
        return False

    def parse(self):
        value = self.expr()
        if self.i != len(self.s):
            raise ValueError(f"trailing {self.s[self.i:]!r}")
        return value

    def expr(self):
        value = self.term()
        while True:
            if self.eat("+"):
                value += self.term()
            elif self.eat("-"):
                value -= self.term()
            else:
                return value

    def term(self):
        value = self.factor()
        while True:
            if self.eat("*"):
                value *= self.factor()
            elif self.eat("/"):
                value /= self.factor()
            elif self.peek() and (self.peek().isdigit() or self.peek() in "({\\." or self.s.startswith("pi", self.i)):
                value *= self.factor()  # implicit product: 2\sqrt{3}, 3pi, 2(4)
            else:
                return value

    def factor(self):
        if self.eat("-"):
            return -self.factor()
        if self.eat("+"):
            return self.factor()
        return self.power()

    def power(self):
        base = self.atom()
        if self.eat("^"):
            exponent = self.atom()
            if abs(exponent) > 1000 or abs(base) > 1e100:
                raise ValueError("too large")
            return base ** exponent
        return base

    def group(self):
        if not self.eat("{"):
            return self.atom()
        value = self.expr()
        if not self.eat("}"):
            raise ValueError("unclosed {")
        return value

    def atom(self):
        match = re.compile(r"\d+(?:\.\d*)?|\.\d+").match(self.s, self.i)
        if match:
            self.i = match.end()
            return float(match.group(0))
        if self.eat("("):
            value = self.expr()
            if not self.eat(")"):
                raise ValueError("unclosed (")
            return value
        if self.peek() == "{":
            return self.group()
        if self.eat("\\frac"):
            numerator = self.group()
            return numerator / self.group()
        if self.eat("\\sqrt"):
            root = 2.0
            if self.eat("["):
                root = self.expr()
                if not self.eat("]"):
                    raise ValueError("unclosed [")
            value = self.group()
            if value < 0:
                raise ValueError("negative root")
            return value ** (1.0 / root)
        if self.eat("\\pi") or self.eat("pi"):
            return math.pi
        raise ValueError(f"unexpected {self.s[self.i:self.i + 8]!r}")


def to_number(text):
    """A float for a numeric LaTeX/plain answer, else None."""
    if text is None:
        return None
    s = normalize(text) if not isinstance(text, (int, float)) else str(text)
    if s is None or s == "":
        return None
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = re.sub(r"(?<![\d.}])(\d+)\\frac\{(\d+)\}\{(\d+)\}", r"(\1+\2/\3)", s)  # mixed number
    if re.search(r"[a-zA-Z]", s.replace("\\frac", "").replace("\\sqrt", "").replace("\\pi", "").replace("pi", "")):
        return None
    try:
        value = _Parser(s).parse()
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None
    return value if isinstance(value, float) and math.isfinite(value) else None


def _numbers_equal(a, b):
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)


def _split_top(s):
    """Split on commas outside any brackets."""
    parts, depth, current = [], 0, ""
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    parts.append(current)
    return parts


def _scalar_equiv(a, b):
    if a == b:
        return True
    x, y = to_number(a), to_number(b)
    if x is not None and y is not None:
        return _numbers_equal(x, y)
    letter = re.compile(r"^\(?([A-Ea-e])\)?$")
    ma, mb = letter.match(a), letter.match(b)
    return bool(ma and mb and ma[1].upper() == mb[1].upper())


def is_equiv(prediction, gold):
    """True when ``prediction`` (an extracted answer string) matches ``gold``."""
    if prediction is None or gold is None:
        return False
    a, b = normalize(prediction), normalize(gold)
    if a is None or b is None or a == "":
        return False
    if _scalar_equiv(a, b):
        return True
    # Strip a \{...\} set wrapper on both sides.
    a2, b2 = re.sub(r"^\\\{(.*)\\\}$", r"\1", a), re.sub(r"^\\\{(.*)\\\}$", r"\1", b)
    brackets = re.compile(r"^([\(\[])(.*)([\)\]])$")
    ma, mb = brackets.match(a2), brackets.match(b2)
    if ma and mb:
        if (ma[1], ma[3]) != (mb[1], mb[3]):
            return False
        pa, pb = _split_top(ma[2]), _split_top(mb[2])
        return len(pa) == len(pb) > 1 and all(_scalar_equiv(x, y) for x, y in zip(pa, pb))
    pa, pb = _split_top(a2), _split_top(b2)
    if len(pa) == len(pb) > 1 and not ma and not mb:
        remaining = list(pb)
        for x in pa:
            hit = next((k for k, y in enumerate(remaining) if _scalar_equiv(x, y)), None)
            if hit is None:
                return False
            remaining.pop(hit)
        return True
    return False


def aime_equiv(prediction, gold):
    """AIME: integer answers; ``025`` == ``25``; anything non-integer is wrong."""
    if prediction is None:
        return False
    value = to_number(prediction)
    return value is not None and value == int(value) and int(value) == int(str(gold).strip())
