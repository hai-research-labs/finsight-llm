"""Show-your-work answers: parse operands + formula, recompute, check sources.

The model writes calculations in a fixed format:

    Inputs:
    A = $391,035 million [Source 1]
    B = $383,285 million [Source 2]
    Formula: (A - B) / B * 100
    Answer: 2.0% [Source 1, Source 2]

The service never trusts the model's arithmetic. It parses the inputs,
checks that each input figure appears in the source it cites, evaluates
the formula with a tiny safe evaluator (no eval()), and replaces the
model's answer with the recomputed value.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from string import ascii_uppercase

from finsight.checks.units import SCALES, has_other_unit, written_unit

_INPUT_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*(?P<value>.+?)\s*"
    r"\[(?P<src>Source\s+\d+(?:\s*,\s*(?:Source\s+)?\d+)*)\]\s*$",
    re.MULTILINE,
)
# The same line without its letter: "Net income, FY2026: $10,088 million [Source 2]".
_UNNAMED_INPUT_RE = re.compile(
    r"^[ \t]*(?!(?:Inputs|Formula|Answer)\s*:)(?P<label>[A-Za-z][^:=\[\n]*):"
    r"\s*(?P<value>[^\[\n]*\d[^\[\n]*?)\s*"
    r"\[(?P<src>Source\s+\d+(?:\s*,\s*(?:Source\s+)?\d+)*)\][ \t]*$",
    re.MULTILINE,
)
_FORMULA_RE = re.compile(r"^\s*Formula:\s*(?P<f>.+?)\s*$", re.MULTILINE)
_INPUTS_RE = re.compile(r"^\s*Inputs:", re.MULTILINE)
_ANSWER_RE = re.compile(r"^\s*Answer:\s*(?P<a>.+?)\s*$", re.MULTILINE)
_NUMBER_RE = re.compile(r"\(?-?\$?\s*\d[\d,]*(?:\.\d+)?\)?")
# An input must be one figure, not arithmetic ("(1,656 + 2,083) / 2"): the
# calculator does the arithmetic, and only single figures can be checked.
_ARITHMETIC_RE = re.compile(r"\d\s*[-+*/]\s*[\($]?\s*\d")
_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}\b)")
_PERCENT_RE = re.compile(r"%|\bper\s?cent\b", re.IGNORECASE)  # "13.3%", "13.3 percent"
_CITATION_RE = re.compile(r"\[Source[^\]]*\]")
# Numbers a formula may use without a source: averages, percentages, unit
# conversions, days in a year. Any other literal must appear in the sources.
CONSTANTS = frozenset({1.0, 2.0, 3.0, 4.0, 5.0, 12.0, 100.0, 365.0, 1e3, 1e6, 1e9})

_BINARY: Mapping[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


class CalculationError(ValueError):
    """The show-your-work block could not be parsed or evaluated."""


@dataclass(frozen=True)
class Operand:
    name: str
    text: str  # as written by the model, e.g. "$391,035 million"
    value: float
    source: int  # 1-based [Source n]; the first one when several are cited
    label: str = ""  # "Net income, FY2026" when the model names the line item
    also: tuple[int, ...] = ()  # further sources cited: [Source 1, Source 2]

    @property
    def sources(self) -> tuple[int, ...]:
        return (self.source, *self.also)


def _operand(name: str, value: str, source: str) -> Operand:
    """'Net income, FY2026: $4,997 million' -> label + figure. The figure is read
    after the colon, so the year in the label is never taken as the number."""
    label, _, figure = value.rpartition(":")
    figure = figure.strip()
    cited = [int(n) for n in re.findall(r"\d+", source)]
    return Operand(name, figure, parse_number(figure), cited[0], label.strip(), tuple(cited[1:]))


@dataclass(frozen=True)
class Calculation:
    operands: tuple[Operand, ...]
    formula: str
    model_answer: str | None

    @property
    def is_percent(self) -> bool:
        return bool(re.search(r"\*\s*100\b", self.formula)) or (
            self.model_answer is not None and _in_percent(self.model_answer)
        )


def _in_percent(text: str) -> bool:
    return _PERCENT_RE.search(text) is not None


def parse_number(text: str) -> float:
    """First number in text: '$1,234.5 million' -> 1234.5, '(56)' -> -56."""
    m = _NUMBER_RE.search(text)
    if not m:
        raise CalculationError(f"no number in {text!r}")
    token = m.group(0)
    negative = (token.startswith("(") and token.endswith(")")) or "-" in token
    digits = re.sub(r"[^\d.]", "", token)
    value = float(digits)
    return -value if negative else value


def parse(answer: str) -> Calculation | None:
    """Parse a show-your-work block. None if the answer has no formula (plain lookup)."""
    formula = _FORMULA_RE.search(answer)
    if formula is None:
        # Inputs without a formula or a result: the model ran out of room before the end.
        if _INPUTS_RE.search(answer) and answer_line(answer) is None:
            raise CalculationError("the calculation is not finished")
        return None
    operands = tuple(
        _operand(m.group(1), m.group("value"), m.group("src")) for m in _INPUT_RE.finditer(answer)
    ) or _unnamed_operands(answer[: formula.start()])
    for op in operands:
        if _ARITHMETIC_RE.search(op.text):
            raise CalculationError(f"input {op.name} is not a single figure: {op.text!r}")
    if not operands:
        raise CalculationError("formula without inputs")
    names = [o.name for o in operands]
    if len(set(names)) != len(names):
        raise CalculationError(f"duplicate input names {names}")
    final = _ANSWER_RE.search(answer)
    expression = _labels_to_names(clean_formula(formula.group("f")), operands)
    return Calculation(operands, expression, final.group("a") if final else None)


def _unnamed_operands(inputs: str) -> tuple[Operand, ...]:
    """Inputs written without "A =", "B =": they are named in their order."""
    return tuple(
        _operand(name, f"{m.group('label')}: {m.group('value')}", m.group("src"))
        for name, m in zip(ascii_uppercase, _UNNAMED_INPUT_RE.finditer(inputs), strict=False)
    )


def _labels_to_names(formula: str, operands: Sequence[Operand]) -> str:
    """'Net income / Revenue * 100' -> 'A / B * 100' when A and B are labelled
    'Net income, 2026' and 'Revenue, 2026'. Longest labels first. An item that two inputs
    share ('Revenue' of 2025 and of 2026) stands for neither unless its year is written."""
    names = {op.name for op in operands}
    written: dict[str, set[str]] = {}
    for op in operands:
        for text in {op.label.strip().lower(), op.label.split(",")[0].strip().lower()}:
            written.setdefault(text, set()).add(op.name)
    for text in sorted(written, key=len, reverse=True):
        if not text or text in {name.lower() for name in names}:
            continue
        pattern = rf"(?<!\w){re.escape(text)}(?!\w)"
        if len(written[text]) > 1:
            if re.search(pattern, formula, re.IGNORECASE):
                raise CalculationError(f"{text!r} in the formula can be more than one input")
            continue
        formula = re.sub(pattern, next(iter(written[text])), formula, flags=re.IGNORECASE)
    return formula


def clean_formula(formula: str) -> str:
    """'(A - 15,179) / B [Source 1]' -> '(A - 15179) / B': thousands separators
    and citations are how people write numbers, not syntax errors."""
    formula = _CITATION_RE.sub("", formula)
    return _THOUSANDS_COMMA.sub("", formula.replace("\u00d7", "*").replace("\u00f7", "/")).strip()


def formula_literals(formula: str) -> list[float]:
    """Numeric literals written into the formula itself."""
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"bad formula {formula!r}") from exc
    return [
        float(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, int | float)
    ]


def evaluate(formula: str, variables: Mapping[str, float]) -> float:
    """Evaluate + - * / and parentheses over named variables and literals. Nothing else."""
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"bad formula {formula!r}") from exc

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise CalculationError(f"unknown input {node.id!r}")
            return variables[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -walk(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            right = walk(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise CalculationError("division by zero")
            return _BINARY[type(node.op)](walk(node.left), right)
        raise CalculationError(f"unsupported expression in {formula!r}")

    return walk(tree)


def _as_percent(calc: Calculation) -> Calculation:
    """'A / B' answered as a percentage -> 'A / B * 100'.

    The model sometimes leaves out the factor, and 0.133 was then shown as "0.13%". The
    answer must be written as a percentage ("%" or "percent"), no input may be a percentage
    already, and the formula must be a pure ratio: doubling every input leaves its value
    unchanged."""
    if (
        not _in_percent(calc.model_answer or "")
        or 100.0 in formula_literals(calc.formula)
        or any(_in_percent(o.text) for o in calc.operands)
    ):
        return calc
    values = {o.name: o.value for o in calc.operands}
    value = evaluate(calc.formula, values)
    doubled = evaluate(calc.formula, {name: 2 * v for name, v in values.items()})
    if not math.isclose(value, doubled, rel_tol=1e-9):
        return calc
    top = ast.parse(calc.formula, mode="eval").body
    simple = isinstance(top, ast.BinOp) and isinstance(top.op, ast.Mult | ast.Div)
    formula = calc.formula if simple else f"({calc.formula})"
    return replace(calc, formula=f"{formula} * 100")


def _values(calc: Calculation) -> dict[str, float]:
    """The inputs as numbers that can be calculated with: "$300 million" and "$1.2 billion"
    become 300 and 1200. Amounts are brought to the unit of the answer, or for a ratio to any
    one unit. When that is not clear, there is no result, because it could be 1,000 times off."""
    values = {o.name: o.value for o in calc.operands}
    used = [o for o in calc.operands if re.search(rf"\b{re.escape(o.name)}\b", calc.formula)]
    if any(has_other_unit(o.text) for o in used):
        raise CalculationError("an input has a unit that is not read")
    units = {o.name: unit for o in used if (unit := written_unit(o.text))}
    if not units:
        return values
    bare = (o for o in used if o.name not in units and "$" in o.text)
    if any("per share" not in f"{o.label} {o.text}".lower() for o in bare):
        raise CalculationError("one amount has a unit and another has none")
    target = written_unit(calc.model_answer or "")
    mixed = len(set(units.values())) > 1
    if not mixed and target in (None, *units.values()):
        return values

    def result(factor: float) -> float:
        return evaluate(
            calc.formula, {n: v * factor if n in units else v for n, v in values.items()}
        )

    once, twice = result(1), result(2)
    ratio = math.isclose(once, twice, rel_tol=1e-9)
    amount = math.isclose(2 * once, twice, rel_tol=1e-9)
    if ratio and not mixed:
        return values
    converts = {1e3, 1e6, 1e9} & set(formula_literals(calc.formula))
    if converts and not mixed:
        return values  # the formula changes the unit itself: "(A - B) / 1000"
    others = [o for o in used if o.name not in units and not _in_percent(o.text)]
    if converts or (mixed and others) or not (ratio or (amount and target)):
        raise CalculationError("the inputs are in different units")
    common = SCALES[target] if amount and target else 1.0
    return {n: v * SCALES[units[n]] / common if n in units else v for n, v in values.items()}


def _digits(text: str) -> str:
    return re.sub(r"[^\d.]", "", text).rstrip(".")


def ungrounded_operands(calc: Calculation, sources: Sequence[str]) -> list[Operand]:
    """Operands whose figure does not appear in the source they cite, and figures
    typed into the formula that are neither CONSTANTS nor found in any source
    (reported with name = the literal and source = 0)."""
    bad = []
    in_sources = {_digits(t) for s in sources for t in _NUMBER_RE.findall(s)}
    for value in formula_literals(calc.formula):
        literal = f"{value:.0f}" if value.is_integer() else str(value)
        if value not in CONSTANTS and literal not in in_sources:
            bad.append(Operand(literal, literal, value, 0))
    for op in calc.operands:
        if not all(1 <= i <= len(sources) for i in op.sources):
            bad.append(op)
            continue
        number = _NUMBER_RE.search(op.text)
        wanted = _digits(number.group(0)) if number else ""
        found = {_digits(t) for i in op.sources for t in _NUMBER_RE.findall(sources[i - 1])}
        if wanted not in found:
            bad.append(op)
    return bad


def _decimals(text: str | None, default: int) -> int:
    if text:
        m = re.search(r"\d[\d,]*\.(\d+)", text)
        if m:
            return len(m.group(1))
        if re.search(r"\d", text):
            return 1 if _in_percent(text) else 0
    return default


def format_result(calc: Calculation, value: float) -> str:
    decimals = _decimals(calc.model_answer, default=1 if calc.is_percent else 2)
    body = f"{value:,.{decimals}f}"
    return f"{body}%" if calc.is_percent else body


@dataclass(frozen=True)
class Checked:
    calculation: Calculation
    value: float
    answer: str  # recomputed, formatted
    model_was_right: bool
    ungrounded: tuple[Operand, ...]


def check(answer: str, sources: Sequence[str]) -> Checked | None:
    """Parse, ground and recompute. None for answers without a formula."""
    calc = parse(answer)
    if calc is None:
        return None
    calc = _as_percent(calc)
    value = evaluate(calc.formula, _values(calc))
    shown = format_result(calc, value)
    model_number = _NUMBER_RE.search(calc.model_answer or "")
    model_right = model_number is not None and _digits(model_number.group(0)) == _digits(shown)
    return Checked(calc, value, shown, model_right, tuple(ungrounded_operands(calc, sources)))


def rewrite(answer: str, checked: Checked) -> str:
    """Replace the model's Answer line value with the recomputed one, keeping citations.
    The Formula line is replaced only when the factor 100 was added to it."""
    written = parse(answer)
    if written is not None and written.formula != checked.calculation.formula:
        formula = f"Formula: {checked.calculation.formula}"
        answer = _FORMULA_RE.sub(lambda _: formula, answer, count=1)
    cites = sorted({i for o in checked.calculation.operands for i in o.sources})
    tag = "[" + ", ".join(f"Source {n}" for n in cites) + "]"
    line = f"Answer: {_with_units(checked)} {tag}"
    if _ANSWER_RE.search(answer):
        return _ANSWER_RE.sub(lambda _: line, answer, count=1)
    return f"{answer.rstrip()}\n{line}"


def _with_units(checked: Checked) -> str:
    """The recomputed value in the model's own wording: '$6,773 million' stays
    '$<value> million', so units and currency are not lost."""
    model = _CITATION_RE.sub("", checked.calculation.model_answer or "").strip()
    number = re.search(r"-?\d[\d,]*(?:\.\d+)?(?:%|\s*per\s?cent\b)?", model, re.IGNORECASE)
    if number is None:
        return checked.answer
    return model[: number.start()] + checked.answer + model[number.end() :]


def answer_line(text: str) -> str | None:
    """What stands after "Answer:", or None."""
    m = _ANSWER_RE.search(text)
    return m.group("a") if m else None


def final_answer(text: str) -> str:
    """The Answer line of a show-your-work block, else the whole text.

    Evaluation scores this, so an input figure that happens to equal the gold
    answer is not counted as a correct result.
    """
    line = answer_line(text) if _FORMULA_RE.search(text) else None
    return text if line is None else line
