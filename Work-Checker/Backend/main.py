import ast
import asyncio
import base64
import difflib
import gc
import hashlib
import io
import json
import os
import re
import select
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFile, ImageFilter, ImageFont, ImageOps
from pydantic import BaseModel

from db import get_conn, init_db


ImageFile.LOAD_TRUNCATED_IMAGES = True

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# NVIDIA NIM Configuration (only NVIDIA_API_KEY is required)
# Guardrail: automatically ignore stale weak-model overrides (lightning/nano/mini)
# Vision cascade: Qwen 4 35B VL -> Nemotron 3.5 Super VL 120B
# Text cascade:   Nemotron 3.5 Super VL 120B -> Qwen 4 35B -> Nemotron 3 Ultra 550B
# ---------------------------------------------------------------------------
def _env_model(var_name: str, default: str) -> str:
    val = os.getenv(var_name, "").strip()
    if not val or any(w in val.lower() for w in ("lightning", "nano", "mini")):
        return default
    return val


NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "").strip()
NVIDIA_BASE_URL = os.getenv(
    "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1/chat/completions"
).strip()
NVIDIA_VISION_MODEL = _env_model(
    "NVIDIA_VISION_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"
)
NVIDIA_VISION_FALLBACK = _env_model("NVIDIA_VISION_FALLBACK", "qwen/qwen4-35b-a3b")
NVIDIA_TEXT_MODEL = _env_model(
    "NVIDIA_TEXT_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"
)
NVIDIA_TEXT_FALLBACK = _env_model("NVIDIA_TEXT_FALLBACK", "qwen/qwen4-35b-a3b")
NVIDIA_TEXT_FALLBACK_2 = _env_model(
    "NVIDIA_TEXT_FALLBACK_2", "nvidia/nemotron-3-ultra-550b-a55b"
)
NVIDIA_ENABLE_THINKING = os.getenv("NVIDIA_ENABLE_THINKING", "false").strip().lower() in (
    "1",
    "true",
    "yes",
)

NVIDIA_VISION_CASCADE = [
    m for m in dict.fromkeys((NVIDIA_VISION_MODEL, NVIDIA_VISION_FALLBACK)) if m
]
NVIDIA_TEXT_CASCADE = [
    m
    for m in dict.fromkeys(
        (NVIDIA_TEXT_MODEL, NVIDIA_TEXT_FALLBACK, NVIDIA_TEXT_FALLBACK_2)
    )
    if m
]

ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
]

# Memory & image guardrails tuned for Render Free (512 MB RAM, 0.1 vCPU)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_FULL_IMAGE_DIM = 1600
PIPELINE_VERSION = "v9-prose-math-fix"
MAX_AI_IMAGE_DIM = 1024
MAX_ZOOM_CROP_WIDTH = 860
MAX_CACHE_ENTRIES = 6
MAX_STORED_UPLOADS = 15
SYMPY_WORKER_MAX_CALLS = 15

LANGUAGE_INSTRUCTIONS = {
    "en-GB": "Use British English spelling and terminology (e.g. 'factorise', 'brackets', 'centre').",
    "en-US": "Use American English spelling and terminology (e.g. 'factor', 'parentheses', 'center').",
    "en-AU": "Use Australian English spelling and terminology.",
    "en-IN": "Use Indian English spelling and curriculum terminology.",
    "en-CA": "Use Canadian English spelling and terminology.",
    "ar": "Write all prose in Modern Standard Arabic. Keep math inside $...$ in standard LaTeX and expected_answer/accepted_answers in plain ASCII.",
    "zh-CN": "Write all prose in Simplified Mandarin Chinese. Keep math inside $...$ in standard LaTeX and expected_answer/accepted_answers in plain ASCII.",
    "ru": "Write all prose in Russian. Keep math inside $...$ in standard LaTeX and expected_answer/accepted_answers in plain ASCII.",
    "es": "Write all prose in Spanish. Keep math inside $...$ in standard LaTeX and expected_answer/accepted_answers in plain ASCII.",
    "hi": "Write all prose in Hindi (Devanagari script). Keep math inside $...$ in standard LaTeX and expected_answer/accepted_answers in plain ASCII.",
    "fr": "Write all prose in French. Keep math inside $...$ in standard LaTeX and expected_answer/accepted_answers in plain ASCII.",
    "de": "Write all prose in German. Keep math inside $...$ in standard LaTeX and expected_answer/accepted_answers in plain ASCII.",
    "pt": "Write all prose in Portuguese. Keep math inside $...$ in standard LaTeX and expected_answer/accepted_answers in plain ASCII.",
    "id": "Write all prose in Indonesian. Keep math inside $...$ in standard LaTeX and expected_answer/accepted_answers in plain ASCII.",
    "bn": "Write all prose in Bengali. Keep math inside $...$ in standard LaTeX and expected_answer/accepted_answers in plain ASCII.",
}

BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

_RESAMPLE_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS

_RE_FENCED_PY = re.compile(r"\x60{3}(?:python)?\s*\n(.*?)\x60{3}", re.DOTALL | re.IGNORECASE)
_RE_OPEN_PY = re.compile(r"\x60{3}(?:python)?\s*\n(.*)", re.DOTALL | re.IGNORECASE)
_RE_PY_START = re.compile(r"^\s*(?:import |from |def |verify_|[a-zA-Z_]\w*(?:\s*,\s*[a-zA-Z_]\w*)*\s*=)")
_RE_SP_HELPER = re.compile(r"\b(?:sp|sympy)\.(verify_(?:integral|derivative|equiv|equations|values)|integrate)\b")
_RE_LINE_ID = re.compile(r"^\s*\[(\d+)\]")
_RE_DEF_WORD = re.compile(r"\b(?:let|given|where|suppose|put|substitute|define|def|if|prove|find|solve|calculate)\b", re.IGNORECASE)
_RE_HARD_OPS = re.compile(
    r"\\(?:int|iint|sum|prod|lim|frac|dfrac|sqrt|sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|log|ln|partial|nabla|matrix)\b"
    r"|d/d[a-z]|\b(?:def|for|while|class|return)\b",
    re.IGNORECASE,
)
_RE_LOGIC_RISK = re.compile(
    r"(?:<=|>=|<|>|\\le\b|\\ge\b|\\neq\b|\\pm\b|±|\\sqrt\b|\\int_|\\lim\b|\\sum_|=\s*0\b|\b0\s*=|"
    r"\b(?:solve|roots?|domain|range|inequality|prove|show\s+that|def|for|while|if|elif|else|return|class|true|false|and|or|not|xor)\b|"
    r"\b\d+(?:\.\d+)?\s*(?:m/s|km/h|m/s\^2|kg|mol|kJ|Pa|Hz|ohm|°C|ms|cm|mm|km|mL|g|L|J|W|N|V|A|K|s|Wb|T)\b)",
    re.IGNORECASE,
)
_RE_STATUS_LINE = re.compile(r"Line\s*\[?(?:line\s*)?(\d+)\]?\s*:\s*(MATCH|MISMATCH)\b", re.IGNORECASE)
_RE_MATCH_LINE = re.compile(r"Line\s*\[?(?:line\s*)?(\d+)\]?\s*:\s*MATCH\b", re.IGNORECASE)
_RE_SKIP_LINE = re.compile(r"Line\s*\[?(?:line\s*)?\d+\]?\s*:\s*SKIP\b", re.IGNORECASE)
_RE_THINK_TAG = re.compile(r"<(think|thought)>.*?</\1>", re.DOTALL | re.IGNORECASE)
_RE_CHANNEL_TAG = re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL | re.IGNORECASE)
_RE_JSON_LATEX_COLLISION = re.compile(
    r"(?<!\\)\\(frac|forall|right|Rightarrow|rightarrow|rho|rangle|theta|tan|times|to|text|tau|"
    r"therefore|triangle|beta|bar|binom|begin|big|nu|neq|nabla|notin|newline|underline|uparrow)"
)
_RE_JSON_BAD_ESCAPE = re.compile(r'(?<!\\)\\(?!["\\/bfnrtu])')
_RE_WS = re.compile(r"\s+")
_RE_ALNUM_TOKENS = re.compile(r"[a-z0-9]+")
_RE_MISTAKE_NOISE = re.compile(r"\\(?:left|right|cdot|times|frac|dfrac|tfrac|log|ln|,|;|quad)\b")
_RE_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_RE_CODE_SPLIT = re.compile(r"(`{1,3}[^`]+`{1,3})")
_RE_INLINE_PAREN_TEX = re.compile(r"\\\((.+?)\\\)")
_RE_BLOCK_BRACKET_TEX = re.compile(r"\\\[(.+?)\\\]")
_RE_DOUBLE_DOLLAR = re.compile(r"\$\$(.+?)\$\$")
_RE_SINGLE_DOLLAR = re.compile(r"\$([^$]+?)\$")
_RE_PROMPT_PREFIX = re.compile(
    r"^(Evaluate|Integrate|Differentiate|Solve|Simplify|Factor|Compute|Calculate|Expand|Determine|"
    r"Find(?:\s+the\s+(?:derivative|integral|value|limit)\s+of)?|What\s+is)\s+(.+)$",
    re.IGNORECASE,
)
_RE_LEADING_DELIM = re.compile(
    r"^(Differentiate|Integrate|Solve|Simplify|Evaluate|Factor|Compute|Calculate|Expand|Determine|Find)\s*[;:]\s*",
    re.IGNORECASE,
)
_RE_MATH_SIGNAL = re.compile(
    r"\\(?:frac|dfrac|tfrac|sqrt|int|iint|iiint|oint|sum|prod|lim|sin|cos|tan|cot|sec|csc|"
    r"arcsin|arccos|arctan|ln|log|exp|pm|mp|times|div|cdot|leq|le|geq|ge|neq|ne|approx|"
    r"infty|pi|theta|alpha|beta|gamma|delta|lambda|mu|sigma|omega|Delta|rightarrow|Rightarrow|left|right)\b"
    r"|\^|\*\*|\bsqrt\s*\(|\bAbs\s*\(|<=|>=|!=|\+-|\+/-"
)
_RE_PROSE_ARC_FUNC = re.compile(r"\b(?:arc|a)(sin|cos|tan|cot|sec|csc)\b", re.IGNORECASE)
_RE_UNSOLVABLE_DRILL = re.compile(
    r"\b(?:prove|show\s+that|verify\s+that|demonstrate\s+that|explain\s+why|describe\s+how|"
    r"where\s+must|what\s+is\s+missing|what\s+should\s+be\s+placed)\b",
    re.IGNORECASE,
)
_RE_NON_ANSWER = re.compile(r"^(?:proved|proven|qed|q\.e\.d\.|shown|verified|true|n/a|none)$", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Universal STEM Prompts (Domain-General, Neuro-Symbolic Grounded)
# ---------------------------------------------------------------------------
STAGE1_TRANSCRIBE_PROMPT = """You are reading a student's handwritten or typed STEM or Computer Science solution sheet from top to bottom.
If two images are provided, Image 1 is the HIGH-RESOLUTION ZOOMED TOP HALF and Image 2 is the HIGH-RESOLUTION ZOOMED BOTTOM HALF of the exact same page with a slight vertical overlap in the middle—read EVERY line directly from these zoomed halves and deduplicate any overlapping middle line cleanly so every line appears exactly once in strict top-to-bottom order.

Transcribe every logical problem statement and solution step cleanly in ONE compact JSON response:

- "lines": List of {"id": 1, "text": "..."} in strict top-to-bottom order (id = 1, 2, 3, ...).
  * IGNORE blank margins, scratched-out/crossed-out words, faint reverse-page ink bleed-through, and printed notebook metadata ("Date", "Page", page numbers).
  * MERGE multi-line wrapped question statements at the top into ONE single entry (id = 1).
  * For math/physics/chemistry derivations and code: keep EVERY distinct equation, step, or code statement as its own separate entry (id = 2, 3, ...). If one long equation wraps onto a continuation line (e.g. a trailing "× (...)" directly underneath), merge that wrapped continuation into the same equation entry.
  * For pure text theory/conceptual answers (Physics, Chemistry, Biology): keep the question/heading (if written) as id = 1, and group each distinct logical sentence, law statement, or bullet point as its own entry (id = 2, 3, ...). Preserve the student's actual scientific terms and conceptual claims faithfully—NEVER silently replace a wrong scientific term (e.g. "stroma" vs "thylakoid", "endothermic" vs "exothermic", "oxidation" vs "reduction").
  * Transcribe VERBATIM as clean plain text/LaTeX (or exact code):
    - Inspect EVERY glyph in the zoomed strips with extreme care: powers of 10 (e.g. 10^{-2} vs 10^{-3} vs 10^{-4} vs 10^{-6}), exponents, stacked fractions, inverse superscripts (^{-1} vs no ^{-1}), primes, subscripts, radicals, +/- signs, decimal points, physical units, chemical subscripts/charges, and code operators (=, ==, <=, <).
    - Calibrate the student's handwriting across ALL lines (especially line 1 and the boxed/final answer) to disambiguate lookalike glyphs (open-top 4 vs 3/5/h/9 — especially in exponents like 10^{-4} vs 10^{-3} — 6 vs 5/0 — especially in array sizes like new int[6] vs new int[5] — and 2 vs z, 1 vs 7/l, 5 vs s, t vs +, u vs v, n vs h).
    - For handwritten code (Java/C++/Python), transcribe EVERY brace { and } faithfully—including stylized curly closing braces } written inline right after a semicolon (e.g. 'return; }' or 'ST[pt] = ele; }').
    - NEVER silently auto-correct a genuine mistake! Transcribe EXACTLY what the student wrote (wrong exponent, dropped sign, missing ^{-1}, wrong coefficient, wrong unit, wrong scientific fact, or off-by-one loop bound).

FIRST emit a brief `"handwriting_profile"` (under 20 words) naming this writer's specific glyph quirks (e.g. open-top 4, looped 6, S-curved `}`, slanted `1`, cursive ligatures) so every subsequent line is calibrated to their exact handwriting.

Output ONLY valid JSON:
{"handwriting_profile":"...","lines":[{"id":1,"text":"..."},{"id":2,"text":"..."}]}"""

LOCATE_LINE_PROMPT = """You are locating ONE specific handwritten or typed line on a STEM solution sheet that has a 0-1000 coordinate ruler grid overlaid on it:
- BLUE horizontal gridlines and BLUE left/right edge numbers show Y (0 = top edge, 1000 = bottom edge).
- ORANGE vertical gridlines and ORANGE top/bottom edge numbers show X (0 = left edge, 1000 = right edge).

Locate the EXACT single line matching the Target text (use Previous/Next line context to be 100% certain).
Read its tight bounding box DIRECTLY off the blue Y ruler and orange X ruler, enclosing the FULL horizontal span (from leftmost symbol or '=' sign to rightmost digit/unit) and FULL vertical height (including stacked fractions, exponents, superscripts, and any wrapped continuation like '× (...)' belonging to this same equation).
Place ymin right at the top of this line's ink and ymax right at the bottom of THIS line's ink—NEVER stretch ymax down onto the next separate '=' equation line below, and NEVER include neighboring lines above or below.

Output ONLY valid JSON:
{"ymin": 500, "xmin": 150, "ymax": 560, "xmax": 820}"""

VERIFY_PROMPT = (
    "Write ONE compact, executable Python 3 SymPy verification script covering EVERY computational/mathematical step line [2]..[N] "
    "(plain integer keys matching EXACT [k] line numbers, literal student expressions/numbers—NEVER fix student mistakes, Rational(p, q) for fractions, ** for powers, ZERO comments).\n"
    "Pre-imported globals (call helpers directly WITHOUT any sp. prefix!): sp, math, Latin/Greek symbols (a..z, A..Z, alpha..tau, C1..C3, mu0, eps0), "
    "trig/inverse-trig (sin..csc, asin..acsc, arcsin..arccsc), hyperbolic, log/ln/sqrt/exp/pi/E/Rational/Abs/diff/integrate/limit/oo/factorial/binomial, and 5 helpers:\n"
    "1. Indefinite integral (NEVER call symbolic integrate manually—pass raw integrand for 'integral' steps and antiderivative for 'result' steps; for u-substitution steps, substitute u back in terms of x or pass subs={u: g(x)}): verify_integral(integrand, {k: ('integral'|'result', expr), ...}, var=x, subs=None)\n"
    "2. Explicit derivative (single function y = f(x)): verify_derivative(original_expr, {k: expr, ...}, var=x)\n"
    "   - Pass RHS expression verbatim; use diff(...) when the student writes an unevaluated d(...)/dx.\n"
    "3. Pure identity / algebraic simplification with NO equation constraints or parameters: verify_equiv(target_expr, {k: expr, ...})\n"
    "   - NEVER use verify_equiv when Line [1] gives an equation LHS = RHS or a parameter like 'a' — use verify_equations instead!\n"
    "4. Equation chain / solving / substitution proof / implicit differentiation (ANY sheet where Line [1] has LHS = RHS or 'if ... = ..., prove ...'):\n"
    "   Use ONE verify_equations(subs_dict, {1: (given_lhs, given_rhs), k: (lhs_k, rhs_k), ...}) call covering ALL equation lines [1]..[N].\n"
    "   - ALWAYS include key 1 (the given relation) so subs_dict is validated first.\n"
    "   - subs_dict MUST satisfy Line [1] and all substitutions: pick free real values in the valid domain (e.g. alpha=0.7, beta=0.3 -> x=sin(0.7), y=sin(0.3)) and COMPUTE dependent parameters (e.g. a=(sqrt(1-x**2)+sqrt(1-y**2))/(x-y), dydx=sqrt((1-y**2)/(1-x**2))); NEVER guess arbitrary values for constrained parameters.\n"
    "   - NEVER write diff(y, x) when y is a Symbol (SymPy evaluates it to 0); represent dy/dx as the symbol dydx computed in subs_dict.\n"
    "   - If ONE line has multiple chained equations (A = B => C = D), pass a list of pairs: k: [(lhs1, rhs1), (lhs2, rhs2)].\n"
    "   - Translate inverse functions LITERALLY (cot^{-1}(a) -> acot(a), whereas cot(a) -> cot(a) — NEVER silently add acot/asin if the student dropped ^{-1}!).\n"
    "5. Numeric Physics/Chemistry (kinematics, circuits, magnetism, thermodynamics, stoichiometry, pH, molarity), definite integrals/limits, combinatorics, probability, and CS execution traces:\n"
    "   verify_values({k: (student_numeric_val, true_numeric_val), ...})\n"
    "   - ALWAYS use verify_values (with pure Python floats/numbers, NOT strings!) for numeric Physics/Chemistry substitutions and computed values. Standard textbook approximations (like pi=3.14) automatically pass within 1.5% tolerance; real arithmetic or power-of-10 exponent errors are caught immediately.\n"
    "6. Purely conceptual prose with nothing computable: output ONLY SKIP.\n"
    "CRITICAL RULES:\n"
    "- Every dict key k MUST match the EXACT [k] line number above (NEVER renumber or shift keys).\n"
    "- Skip prose-only connective lines (e.g. 'differentiating both sides', 'rate of change equals:') — omit their key.\n"
    "- Output EXECUTABLE code only (NEVER comment out the verify_* call! NEVER call sp.solve() or sp.simplify() on slow transcendental expressions). Use ONE helper call covering ALL computational lines through N.\n"
    "Output ONLY one fenced Python code block (or SKIP)."
)

ZOOM_LINE_PROMPT = (
    "You are performing a careful, independent transcription of ONE zoomed-in line from a student's handwritten or typed STEM/CS work.\n"
    "If two images are provided, Image 1 is the LEFT half and Image 2 is the RIGHT half of the same line with overlap (do not duplicate overlapped symbols).\n"
    "Read the actual ink strokes directly from the cropped image(s)—do NOT guess from memory. "
    "Pay special attention to visually confusable handwritten glyphs (such as powers of 10 like 10^{-2} vs 10^{-3} vs 10^{-4}, open-top 4 vs 5/h/9, 2 vs z, 1 vs 7/l, 0 vs 6, minus vs equals, exponents, inverse superscripts ^{-1}, primes, fractions, radicals, units, and code operators). "
    "Use the surrounding notation context ONLY to calibrate the student's handwriting style and symbol names—NEVER fix a genuine mathematical, scientific, or coding error.\n"
    "If this single equation wraps onto a continuation line (e.g. a trailing '× (...)' directly underneath), join it into ONE line separated by a space. "
    "ALWAYS wrap stacked fractions in parentheses as (numerator)/(denominator) (e.g. ((2A - 1A)/(0.1s))) so grouping is exact. "
    "If another separate equation line (starting with '=') peeks in at the bottom of the crop, IGNORE it. "
    "Output ONLY the single verbatim transcribed line (no line number prefix, no commentary, no $$ wrapper)."
)

SYSTEM_PROMPT = """You are a strict, authoritative STEM and Computer Science grader and Socratic tutor. Output ONLY valid JSON.

CORE GRADING RULES (ZERO FALSE POSITIVES):
1. AUTHORITATIVE SYMPY VERIFIER: Treat MATCH and MISMATCH results in the SymPy log as 100% mathematically authoritative ground truth.
   - NEVER dispute or override a confirmed MISMATCH.
   - NEVER flag a line marked MATCH as a computational error unless there is a concrete non-symbolic flaw (lost/extraneous roots, division by zero, reversed inequality sign, wrong physical units/dimensions, wrong chemical balancing/charges, or a real code edge-case bug).
   - ALWAYS identify the FIRST erroneous step line (never the given problem statement [1], and never a downstream consequence of an earlier error).
2. HANDWRITING, SPELLING & TEXTBOOK CONVENTIONS (NEVER FALSE-FLAG):
   - NEVER flag spelling mistakes, grammar slips, handwriting typos, or standard abbreviations (e.g. "propotional", "mitocondria", "magnatic", "temp.", "conc.", "eqm") when the intended scientific term is clear. Spelling is NEVER an error.
   - NEVER flag standard textbook constant approximations such as $\\pi \\approx 3.14$ or $22/7$, $g \\approx 9.8$ or $10\\text{ m/s}^2$, $e \\approx 2.718$, $R \\approx 8.31$, or normal 2-3 significant-figure rounding (within ~1.5% of the exact value).
   - Never flag an isolated visually ambiguous glyph swap if surrounding lines use the original symbol consistently.
   - Never penalize valid alternative methods, skipped trivial arithmetic steps, equivalent algebraic/trig forms, or omitted "+ C" in intermediate steps if the final step is valid.
   - Never flag prose-only transition sentences unless they state a false claim.
2B. THEORY & CONCEPT-BASED TEXT ANSWERS (PHYSICS / CHEMISTRY / BIOLOGY):
   - When the sheet is a text/theory/conceptual answer (definitions, laws, mechanisms, explanations, comparisons, biological processes, physical chemistry principles):
     * COMPLETELY IGNORE spellings, grammar, and messy handwriting. Judge ONLY the actual scientific theory, factual accuracy, cause-and-effect reasoning, and conceptual completeness.
     * Priority 1 (Factual / Conceptual Error): Flag the exact line containing a wrong scientific claim, inverted cause-and-effect, wrong law/mechanism, wrong site/organelle/enzyme/reactant/product, wrong equilibrium/polarity shift, or wrong proportionality.
     * Priority 2 (Missing Key Theoretical Point / Mandatory Condition): If every written statement is true, check if the answer omits a MANDATORY scientific condition or essential conceptual point required for correctness (e.g. Ohm's law omitting "at constant temperature", Boyle's law omitting "at constant temperature", Lenz's law omitting "opposes the cause producing it", Le Chatelier omitting "shifts to counteract the stress", or missing a critical stage/product in a biological or chemical mechanism). If a key conceptual point is missing, set has_error=true, flag the final answer/conclusion line where the explanation falls short, and clearly explain the missing theoretical point in hidden_explanation.
     * If the scientific theory is accurate and covers all essential conceptual points (regardless of spelling errors), set has_error=false.
2C. HANDWRITTEN CODE (JAVA / C++ / PYTHON):
   - ONLY ignore a lone missing closing `}` when the opening `{` IS clearly present (stylized handwriting/OCR slip), OR a stray missing `.` in `import java.util.*` or missing `;`.
   - NEVER excuse a COMPLETELY UNBRACED multi-statement `if` or `else` block (neither `{` nor `}` written) in Java/C/C++! In Java/C/C++, an unbraced `if` or `else` controls ONLY the single immediately following statement:
     * Example: `if (pt >= 5) println("Stack overflow"); return; else ...` is a REAL fatal control-flow/syntax error because `return;` falls outside the `if` (detaching `else` / returning unconditionally).
     * Example: `else ele = ST[pt]; pt--; println(...);` is a REAL runtime bug because `pt--` and `println` fall outside the `else` and execute unconditionally even on underflow.
   - Always flag such unbraced multi-statement control-flow bugs, wrong overflow/underflow bounds, wrong pointer update order, or off-by-one loop bounds (`<` vs `<=`).
3. NO-ERROR CASE:
   - Set has_error=false ONLY if EVERY step line up to and including the final answer is valid.
   - When has_error=false, set error_line_transcription=null, error_line_ids=[], error_tag=null, error_display_name=null, hidden_explanation=null, practice_scratchpad="", practice_problems=[].
4. ERROR CASE:
   - Put the plain integer line number(s) of the FIRST erroneous step in error_line_ids and copy that line verbatim into error_line_transcription.
   - subject MUST be one of: "Mathematics", "Physics", "Chemistry", "Biology", "Computer Science".
   - topic = concise specific subtopic; error_tag = reusable snake_case tag; error_display_name = clear 2-5 word title.
   - hidden_explanation: crisp, crystal-clear 1-2 sentences comparing the erroneous line directly against the previous valid line and showing the exact right value or transformation.
5. SOCRATIC MICRO-DRILLS (TARGET THE EXACT ERROR STEP — NEVER CLONE LINE [1]):
   - Generate EXACTLY TWO short, single-line, ATOMIC practice problems (under 15 words each, NO newlines) that isolate and test ONLY the specific micro-operation/rule that broke between the previous valid line and the erroneous line—with fresh numbers/expressions.
   - NEVER repeat or clone the full multi-step main question from Line [1], and NEVER reuse the exact same numbers/constants from the student's calculation—always swap in completely different numbers!
     * Example (Algebra/Factoring slip inside a long integral): If the error is dropping a factor when pulling a fraction out of a square root or simplifying $3 \\cdot \\frac{1}{2} \\cdot (\\frac{1}{3})^2$, ask them to simplify a fresh radical scaling or coefficient product (e.g. "Simplify $4 \\cdot \\frac{1}{2} \\cdot (\\frac{1}{4})^2$ as a fraction." or "Find $k$ if $5\\sqrt{x^2 - \\frac{1}{25}} = k\\sqrt{25x^2 - 1}$."), NOT to solve another full integral!
     * Example (Sign/Exponent/Power-of-10 slip in Physics or Chemistry): Ask ONLY for the isolated power-of-10 product, unit conversion, or sign step (e.g. "Compute $(2 \\times 10^{-2}) \\times (3 \\times 10^{-3})$."), NOT another multi-step word problem.
     * Example (Inverse-function or inner-derivative slip): Ask ONLY for that single inverse evaluation or inner derivative step, NOT the whole multi-line derivation.
     * Example (CS logic/control-flow/loop bug): Give a tiny 2-3 line code snippet with concrete numbers and ask ONLY for its exact numeric output, final variable value, iteration count, or corrected boolean condition (e.g. "If `x = -1; if (x == -1) a = 0; else a = 5; x--;` what is `x`?"). NEVER ask trivia/prose-phrase questions like "Where must the brace go?" or "What is missing before else?"!
     * Example (Physics/Chemistry/Biology theory or missing-concept error): Ask a crisp conceptual recall or application question with a 1-3 word scientific answer (e.g. "In which part of the chloroplast does the light reaction occur?" -> "thylakoid"; "Which physical quantity must stay constant for Ohm's law?" -> "temperature"; "If pressure rises on $\\text{N}_2 + 3\\text{H}_2 \\rightleftharpoons 2\\text{NH}_3$, which side does equilibrium shift?" -> "right"). Include clean synonyms in accepted_answers.
   - Keep expected_answer SHORT, clean, and easy to type (an integer, simplified fraction, decimal, scientific notation like 6e-5, or a single short term—NEVER a long multi-term antiderivative or integral symbol).
   - NEVER write "Prove...", "Show that...", "Verify that...", or open-ended essay questions! Every question MUST ask for a concrete, typeable answer.
   - Solve BOTH problems completely from scratch inside practice_scratchpad FIRST, checking every sign, exponent, and coefficient, so expected_answer and accepted_answers are 100% verified.
   - NO-SPOILER RULE: Neither the questions nor the hints may mention or reveal what went wrong on the student's uploaded sheet. Keep each hint under 18 words, nudging only the next step for THAT micro-drill.
   - CLEAN FORMATTING: Wrap ONLY mathematical formulas/symbols in single $...$ (NEVER $$...$$ and NEVER put English prose sentences inside $...$). Escape all backslashes properly in JSON. Never put a semicolon or colon right after the action verb (write "Simplify $...$", NOT "Simplify; $...$"). Use proper LaTeX math typography everywhere in question, hint, and hidden_explanation: write $\\theta$, $\\phi$, $\\alpha$, $\\beta$, $\\pi$, $\\Delta$, $\\mu$, $\\lambda$, $\\omega$, $\\sin^{-1}$, $\\cot^{-1}$, $\\frac{a}{b}$ (NEVER write plain English words like "theta", "phi", "alpha", "pi" or raw "arcsin"/"arccot" inside math expressions). Use PLAIN ASCII ONLY in expected_answer and accepted_answers (NEVER unicode × or superscripts like 10^{-3} inside expected_answer — write "1.256e-3 T" or "0.001256 T"). Keep answer_format_hint generic.

6. REFERENCE RUBRIC (WHEN NO SYMPY LOG IS PRESENT):
   - Always fill `"reference_rubric"` FIRST before deciding `"has_error"`:
     * For Physics/Chemistry/Biology theory/conceptual sheets: list the 2-4 mandatory scientific facts/conditions required for a complete, accurate answer, then check every student line against that rubric.
     * For Computer Science code: dry-run the edge cases (empty/underflow state, full/overflow state, loop start & end indices) step-by-step in `"reference_rubric"` before deciding `"has_error"`.
     * When SymPy already verified the sheet, keep `"reference_rubric": ""`.

JSON SCHEMA:
{"reference_rubric":str,"has_error":bool,"error_line_transcription":str|null,"error_line_ids":[int],"subject":str,"topic":str,"error_tag":str|null,"error_display_name":str|null,"hidden_explanation":str|null,"practice_scratchpad":str,"practice_problems":[{"id":1,"question":str,"answer_format_hint":str,"hint":str,"expected_answer":str,"accepted_answers":[str]},{"id":2,"question":str,"answer_format_hint":str,"hint":str,"expected_answer":str,"accepted_answers":[str]}]}"""

DRILL_PROMPT = """You are a precise STEM and Computer Science tutor. Generate EXACTLY TWO fresh, short, single-line, ATOMIC micro-drills (under 15 words each, NO newlines; hint under 18 words) isolating ONLY the specific weak error pattern—NOT long multi-step textbook problems.
Keep each expected_answer short and easy to type (a number, simplified fraction, scientific notation, or single short algebraic term). NEVER write "Prove...", "Show that...", or open-ended questions—each problem MUST have a concrete, typeable answer.
Solve and verify both answers step-by-step in practice_scratchpad first. Wrap math in single $...$ (NEVER $$...$$) with proper LaTeX typography ($\\theta$, $\\phi$, $\\alpha$, $\\beta$, $\\pi$, $\\Delta$, $\\sin^{-1}$, $\\cot^{-1}$, $\\frac{a}{b}$ — NEVER plain words "theta"/"phi" or raw arcsin/arccot). Write clean phrasing like "Simplify $...$" (no semicolon after the verb). Plain ASCII ONLY in expected_answer and accepted_answers (use e-notation like 1.2e-4 for small/large numbers, never unicode ×). Generic answer_format_hint only.
Output ONLY valid JSON:
{"practice_scratchpad":str,"practice_problems":[{"id":1,"question":str,"answer_format_hint":str,"hint":str,"expected_answer":str,"accepted_answers":[str]},{"id":2,"question":str,"answer_format_hint":str,"hint":str,"expected_answer":str,"accepted_answers":[str]}]}"""

VISUAL_RECHECK_PROMPT = """Second-pass visual & logical audit (first pass found NO errors). Compare the image directly against transcription [1]..[N].
Check strictly for:
(1) Silent OCR auto-correction of a real student mistake (wrong power of 10, wrong sign, wrong coefficient, missing exponent or inverse ^{-1}, wrong denominator/numerator, wrong chemical subscript/coefficient, wrong code operator, or wrong final answer).
(2) Any concrete non-symbolic flaw (lost/extraneous roots, division by zero, flipped inequality, wrong units/dimensions, wrong integration/summation limits, or code edge-case bug).
For text theory answers (Physics/Chemistry/Biology), inspect actual scientific theory accuracy and missing mandatory conceptual points/conditions—STRICTLY IGNORE spelling mistakes, grammar slips, or abbreviations. For code, ignore minor single-character punctuation/brace nitpicks and check only real logic/control-flow/bounds bugs. Ignore standard textbook approximations (pi = 3.14, g = 9.8/10). Never flag given line [1].
Output ONLY valid JSON:
{"confirmed_clean":bool,"subject":"Mathematics"|"Physics"|"Chemistry"|"Biology"|"Computer Science","topic":str,"ocr_autocorrected_line_id":int|null,"logical_error_line_id":int|null,"reason":str|null}"""

LOGIC_RECHECK_PROMPT = """Adversarial logical & domain audit (first pass found NO errors). Inspect steps [2]..[N] across Mathematics, Physics, Chemistry, Biology, or Computer Science for subtle flaws numeric sampling can miss:
- Lost or extraneous roots (missing ±, squaring both sides without checking, dividing by an expression that can equal 0)
- Reversed or dropped inequality signs, domain violations (log/sqrt of negative, division by zero)
- Missing inverse function notation (e.g. writing f(a) instead of f^{-1}(a)) or constant-of-integration / boundary-condition errors
- Physical unit/dimensional inconsistency, vector direction/sign convention errors, unbalanced chemical equations or wrong charge conservation
- Computer science off-by-one bounds (`<` vs `<=`), unbraced multi-statement if/else execution bugs, mutation/aliasing, integer vs float division, or base-case bugs
- Physics/Chemistry/Biology theory errors: factually wrong scientific claims, inverted mechanisms, or omitted mandatory conditions/key conceptual points (STRICTLY IGNORE spelling or grammar mistakes)
Ignore standard textbook constant approximations (pi = 3.14, g = 9.8/10). Do NOT dispute SymPy MATCH lines unless there is a concrete domain, root, sign, unit, or logic flaw. Never flag line [1].
Output ONLY valid JSON:
{"confirmed_clean":bool,"subject":"Mathematics"|"Physics"|"Chemistry"|"Biology"|"Computer Science","topic":str,"error_line_id":int|null,"reason":str|null}"""

CLAIM_AUDIT_PROMPT = """You are visually auditing a claimed error on a student's handwritten STEM or Computer Science sheet (no SymPy proof was available).
Image 1 is the full page; Image 2 (if provided) is a HIGH-RES ZOOMED CROP centered on the flagged line and its immediate neighboring lines above and below.
Compare the claimed error DIRECTLY against the actual ink strokes—inspect BOTH the zoomed crop AND every earlier declaration/given line it relies on (for example: array size `new int[6]` vs `new int[5]`, initial variable values, inline closing braces `}` written right after a semicolon like `return; }` — note that handwritten `}` often looks like a stylized curly S-curve or hook matching the student's other `}` braces on the page — loop bounds `<` vs `<=`, signs, exponents, coefficients, and units).
Ignore faint ink bleeding through from the back of the page.

Decide:
- If the claimed error is merely a SPELLING MISTAKE, grammar slip, or minor handwritten punctuation/single-brace nitpick (e.g. missing lone `}` right after `return;` before `else`, or missing `.` in `import java.util.*`) rather than a genuine scientific theory/missing-point error or real code logic/control-flow bug, set "error_confirmed": false and explain why in "reason" (and include any OCR corrections in "ocr_corrections").
- If the claimed error is a FALSE ALARM caused by an OCR misread on the flagged line OR an earlier line (e.g. `new int[6]` misread as `new int[5]`, or a missed inline `}` right after `return;`), set "error_confirmed": false and list EVERY misread line in "ocr_corrections" with its exact verbatim text from the image.
- Otherwise, if the claimed conceptual, theoretical, missing-point, or code logic error is GENUINELY present, set "error_confirmed": true and "ocr_corrections": [].

Output ONLY valid JSON:
{"error_confirmed":bool,"ocr_corrections":[{"id":10,"text":"..."}],"reason":str}"""

VERIFY_HARNESS = '''
import math
import sympy as sp

a, b, c, d, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t, u, v, w, x, y, z = sp.symbols(
    "a b c d f g h i j k l m n o p q r s t u v w x y z", real=True
)
A, B, C, D, F, G, H, I, J, K, L, M, N, P, Q, R, S, T, U, V, W, X, Y, Z = sp.symbols(
    "A B C D F G H I J K L M N P Q R S T U V W X Y Z", real=True
)
alpha, beta, gamma, delta, epsilon, theta, phi, psi, omega, lam, mu, rho, sigma, tau = sp.symbols(
    "alpha beta gamma delta epsilon theta phi psi omega lam mu rho sigma tau", real=True
)
sqrt, log, ln = sp.sqrt, sp.log, sp.log
sin, cos, tan, cot, sec, csc = sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc
asin, acos, atan, acot, asec, acsc = sp.asin, sp.acos, sp.atan, sp.acot, sp.asec, sp.acsc
arcsin, arccos, arctan, arccot = sp.asin, sp.acos, sp.atan, sp.acot
arcsec, arccsc = sp.asec, sp.acsc
sinh, cosh, tanh = sp.sinh, sp.cosh, sp.tanh
C1, C2, C3, c1, c2, c3, K1, K2, mu0, eps0, dydx = sp.symbols("C1 C2 C3 c1 c2 c3 K1 K2 mu0 eps0 dydx", real=True)
C_1, C_2 = C1, C2
e, exp, pi, E, Abs, Rational = sp.E, sp.exp, sp.pi, sp.E, sp.Abs, sp.Rational
diff, limit, oo, factorial, binomial = (
    sp.diff, sp.limit, sp.oo, sp.factorial, sp.binomial
)

def integrate(expr, *args, **kwargs):
    """Fast, timeout-proof integrate (never hangs in slow symbolic Risch):
    - Indefinite integral -> unevaluated sp.Integral (instant FTC diff in verify_integral).
    - Numeric definite integral -> fast numerical quadrature via .evalf() in milliseconds.
    - Parameterized definite integral -> unevaluated sp.Integral (evaluated numerically once parameters are substituted).
    """
    expr_s = sp.sympify(expr)
    if args and any(isinstance(arg, (tuple, list)) and len(arg) == 3 for arg in args):
        integ = sp.Integral(expr_s, *args)
        if not integ.free_symbols:
            try:
                val = complex(integ.evalf())
                if abs(val.imag) < 1e-6 and math.isfinite(val.real):
                    return sp.Float(val.real)
            except Exception:
                pass
        return integ
    return sp.Integral(expr_s, *args) if args else sp.Integral(expr_s, x)

_CONST_NAMES = {"C", "C1", "C2", "C3", "C_1", "C_2", "c", "c1", "c2", "c3", "c_1", "k", "K", "K1", "K2"}

def _line_num(k_id):
    if isinstance(k_id, int):
        return k_id
    digits = "".join(ch for ch in str(k_id) if ch.isdigit())
    return int(digits) if digits else 0

def _strip_abs(expr):
    return expr.replace(sp.Abs, lambda arg: arg)

def _zero_extra_consts(expr, keep_names):
    expr = sp.sympify(expr)
    for sym in list(expr.free_symbols):
        if sym.name not in keep_names and sym.name in _CONST_NAMES:
            expr = expr.subs(sym, 0)
    return expr

def _apply_subs(expr, subs_map):
    expr = sp.sympify(expr)
    by_name = {(sk.name if hasattr(sk, "name") else str(sk)): sv for sk, sv in subs_map.items()}
    replace_map = {sym: by_name[sym.name] for sym in expr.free_symbols if sym.name in by_name}
    return expr.subs(replace_map)

def _pretty_expr(expr):
    try:
        return str(_strip_abs(expr))[:220]
    except Exception:
        return str(expr)[:220]

def _eval_real(expr, subs_map):
    val = complex(_apply_subs(expr, subs_map).evalf())
    if abs(val.imag) > 1e-4 or not math.isfinite(val.real):
        raise ValueError("non-real or non-finite")
    return val.real

def _pick_point_dicts(exprs, count=2):
    sym_names = sorted({sym.name for e in exprs for sym in sp.sympify(e).free_symbols})
    if not sym_names:
        return [{}]
    pools = [
        [0.37, 0.61, 0.79, 0.23, 0.53, 0.83, 0.19, 0.71],
        [1.73, 2.41, 3.19, 4.07, 5.23, 6.17, 2.89, 3.71],
        [2.63, 3.47, 4.31, 5.57, 6.41, 7.19, 1.93, 4.87],
        [-0.41, 0.59, -0.73, 0.29, -0.17, 0.83, -0.67, 0.47],
        [0.43, 1.87, 0.67, 2.53, 0.81, 3.29, 0.29, 4.13],
        [0.037, 0.061, 0.079, 0.023, 0.053, 0.083, 0.019, 0.071],
        [0.013, 0.029, 0.041, 0.017, 0.031, 0.047, 0.011, 0.039],
        [12.37, 17.61, 23.79, 31.23, 41.53, 53.83, 19.19, 27.71],
        [105.37, 127.61, 143.79, 161.23, 181.53, 203.83, 119.19, 137.71],
        [-2.37, -3.61, -4.79, -5.23, -6.53, -7.83, -1.91, -4.13],
        [-12.37, -17.61, -23.79, -31.23, -41.53, -53.83, -19.19, -27.71],
        [-105.37, -127.61, -143.79, -161.23, -181.53, -203.83, -119.19, -137.71],
    ]
    valid = []
    for pool in pools:
        subs_map = {name: pool[i % len(pool)] + 0.03 * (i // len(pool)) for i, name in enumerate(sym_names)}
        try:
            for e in exprs:
                _eval_real(sp.sympify(e), subs_map)
            valid.append(subs_map)
            if len(valid) >= count:
                break
        except Exception:
            continue
    return valid

def _fmt_pts(subs_map):
    return ", ".join(f"{name}={val:.2f}" for name, val in list(subs_map.items())[:3])

def _diff_by_name(expr, var):
    var_name = var.name if hasattr(var, "name") else str(var)
    syms = list(expr.free_symbols)
    for it in expr.atoms(sp.Integral):
        for lim in it.limits:
            if len(lim) >= 1 and hasattr(lim[0], "name"):
                syms.append(lim[0])
    target_sym = next((s for s in syms if s.name == var_name), sp.Symbol(var_name, real=True))
    return sp.diff(expr, target_sym)

def _same_expr(e1, e2):
    try:
        pts = _pick_point_dicts([e1, e2])
        if not pts:
            return False
        for pt in pts:
            v1, v2 = _eval_real(e1, pt), _eval_real(e2, pt)
            if abs(v1 - v2) > max(1e-5, 1e-3 * abs(v2)):
                return False
        return True
    except Exception:
        return False

def _apply_integral_subs(expr, kind, var, subs_map):
    if not subs_map:
        return expr, False
    by_name = {(sk.name if hasattr(sk, "name") else str(sk)): sp.sympify(sv) for sk, sv in subs_map.items()}
    # Check if expr references any substituted variable (e.g. u = 3*x)
    expr_syms = {s.name for s in expr.free_symbols}
    for it in expr.atoms(sp.Integral):
        for lim in it.limits:
            if len(lim) >= 1 and hasattr(lim[0], "name"):
                expr_syms.add(lim[0].name)
    matched_sub = next((name for name in by_name if name in expr_syms), None)
    if matched_sub is None:
        return expr, False
    sub_expr = by_name[matched_sub]
    sub_sym = sp.Symbol(matched_sub, real=True)
    if kind == "result":
        return _apply_subs(expr, by_name), False
    # Integral step in dummy var u: apply chain rule (d/du [expr] * du/dx) or (raw_integrand(u) * du/dx)
    base_u = _diff_by_name(_strip_abs(expr), sub_sym) if expr.has(sp.Integral) else expr
    return _apply_subs(base_u, by_name) * _diff_by_name(sub_expr, var), True

def verify_integral(integrand, steps, var=x, subs=None):
    target = sp.sympify(integrand)
    var_name = var.name if hasattr(var, "name") else str(var)
    keep_names = {sym.name for sym in target.free_symbols} | {var_name}
    pts = _pick_point_dicts([target])
    prev_k, prev_expr = None, None
    for k_id in sorted(steps, key=_line_num):
        item = steps[k_id]
        kind, raw_expr = item if (isinstance(item, tuple) and len(item) == 2) else ("result", item)
        try:
            expr = _zero_extra_consts(raw_expr, keep_names)
            expr_sub, already_diffed = _apply_integral_subs(expr, kind, var, subs)
            extra_syms = {s.name for s in expr_sub.free_symbols} - keep_names
            if extra_syms and var_name not in {s.name for s in expr_sub.free_symbols}:
                raise ValueError(f"unsubstituted variable {sorted(extra_syms)[0]}")
            if already_diffed:
                check_expr = expr_sub
            else:
                check_expr = _diff_by_name(_strip_abs(expr_sub), var) if (kind == "result" or expr_sub.has(sp.Integral)) else expr_sub
            step_pts = _pick_point_dicts([target, check_expr]) or pts
            if not step_pts:
                raise ValueError("no valid real test point")
            ok, last_got, last_exp, last_pt = True, 0.0, 0.0, step_pts[0]
            for pt in step_pts:
                last_pt = pt
                last_exp = _eval_real(target, pt)
                last_got = _eval_real(check_expr, pt)
                if abs(last_got - last_exp) > max(1e-5, 1e-3 * abs(last_exp)):
                    ok = False
                    break
            if ok:
                print(f"Line [{k_id}]: MATCH (got={last_got:.4f}, expected={last_exp:.4f})")
                prev_k, prev_expr = k_id, expr
            else:
                ratio = f", ratio={last_got / last_exp:.4f}x" if abs(last_exp) > 1e-9 else ""
                print(f"Line [{k_id}]: MISMATCH (at {_fmt_pts(last_pt)}: got={last_got:.4f}, expected={last_exp:.4f}{ratio})")
                if prev_expr is not None:
                    print(f"  -> Previous valid Line [{prev_k}] simplified: {_pretty_expr(prev_expr)}")
                print(f"  -> Erroneous Line [{k_id}] simplified: {_pretty_expr(expr)}")
        except Exception as e:
            print(f"Line [{k_id}]: SKIP ({e})")

def verify_derivative(original_expr, steps, var=x):
    orig = _strip_abs(sp.sympify(original_expr))
    target = _diff_by_name(orig, var)
    filtered, seen_deriv = {}, False
    for k_id in sorted(steps, key=_line_num):
        raw_expr = steps[k_id][1] if (isinstance(steps[k_id], tuple) and len(steps[k_id]) == 2) else steps[k_id]
        if not seen_deriv:
            try:
                if _same_expr(sp.sympify(raw_expr), orig):
                    print(f"Line [{k_id}]: MATCH (function setup)")
                    continue
            except Exception:
                pass
        seen_deriv = True
        filtered[k_id] = steps[k_id]
    verify_equiv(target, filtered)

def verify_equiv(target_expr, steps, var=None):
    target = sp.sympify(target_expr)
    prev_k, prev_expr = 1, target
    target_syms = {s.name for s in target.free_symbols}
    for k_id in sorted(steps, key=_line_num):
        raw_expr = steps[k_id][1] if (isinstance(steps[k_id], tuple) and len(steps[k_id]) == 2) else steps[k_id]
        try:
            expr = sp.sympify(raw_expr)
            expr_syms = {s.name for s in expr.free_symbols}
            if target_syms and expr_syms and target_syms.isdisjoint(expr_syms):
                raise ValueError(
                    "Invalid verify_equiv on constrained equation with disjoint variables; "
                    "use ONE verify_equations(subs_dict, {1: (lhs1, rhs1), ...}) call instead."
                )
            step_pts = _pick_point_dicts([target, expr])
            if not step_pts:
                raise ValueError("no valid real test point")
            ok, last_got, last_exp, last_pt = True, 0.0, 0.0, step_pts[0]
            for pt in step_pts:
                last_pt = pt
                last_exp = _eval_real(target, pt)
                last_got = _eval_real(expr, pt)
                if abs(last_got - last_exp) > max(1e-5, 1e-3 * abs(last_exp)):
                    ok = False
                    break
            if ok:
                print(f"Line [{k_id}]: MATCH (got={last_got:.4f}, expected={last_exp:.4f})")
                prev_k, prev_expr = k_id, expr
            else:
                ratio = f", ratio={last_got / last_exp:.4f}x" if abs(last_exp) > 1e-9 else ""
                print(f"Line [{k_id}]: MISMATCH (at {_fmt_pts(last_pt)}: got={last_got:.4f}, expected={last_exp:.4f}{ratio})")
                print(f"  -> Previous valid Line [{prev_k}] simplified: {_pretty_expr(prev_expr)}")
                print(f"  -> Erroneous Line [{k_id}] simplified: {_pretty_expr(expr)}")
        except ValueError as ve:
            if "Invalid verify_equiv" in str(ve):
                raise
            print(f"Line [{k_id}]: SKIP ({ve})")
        except Exception as e:
            print(f"Line [{k_id}]: SKIP ({e})")

def _check_eq_pairs(pairs, subs_dict):
    last_l, last_r = 0.0, 0.0
    for lhs, rhs in pairs:
        last_l = _eval_real(sp.sympify(lhs), subs_dict)
        last_r = _eval_real(sp.sympify(rhs), subs_dict)
        scale = max(abs(last_l), abs(last_r))
        tol = (0.005 * scale) if scale > 0 else 1e-9
        if abs(last_l - last_r) > tol:
            return False, (lhs, rhs), last_l, last_r
    return True, None, last_l, last_r

def verify_equations(subs_dict, steps, given=None):
    if given is not None:
        g_pairs = given if isinstance(given, list) else [given]
        ok_g, _, gl, gr = _check_eq_pairs(g_pairs, subs_dict)
        if not ok_g:
            raise ValueError(
                f"Invalid subs_dict: does not satisfy given relation ({gl:.4g} != {gr:.4g}); "
                "compute dependent parameters from free variables."
            )

    ordered_ids = sorted(steps, key=_line_num)
    for k_id in ordered_ids:
        item = steps[k_id]
        pairs = item if isinstance(item, list) else [item]
        try:
            ok, bad_pair, last_l, last_r = _check_eq_pairs(pairs, subs_dict)
            if _line_num(k_id) == 1:
                if not ok:
                    raise ValueError(
                        f"Invalid subs_dict: does not satisfy Line [1] given relation ({last_l:.4g} != {last_r:.4g}); "
                        "compute dependent parameters from free variables."
                    )
                print(f"Line [1]: MATCH (given relation verified: lhs={last_l:.4g}, rhs={last_r:.4g})")
                continue
            if ok:
                print(f"Line [{k_id}]: MATCH (lhs={last_l:.4g}, rhs={last_r:.4g})")
            else:
                print(f"Line [{k_id}]: MISMATCH (lhs={last_l:.4g}, rhs={last_r:.4g})")
                if bad_pair is not None:
                    print(f"  -> Failed equation on Line [{k_id}]: {bad_pair[0]} != {bad_pair[1]}")
        except ValueError as ve:
            if "Invalid subs_dict" in str(ve):
                raise
            print(f"Line [{k_id}]: SKIP ({ve})")
        except Exception as e:
            print(f"Line [{k_id}]: SKIP ({e})")

def _to_real_float(val):
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val) if math.isfinite(float(val)) else None
    if isinstance(val, sp.Basic) and not val.free_symbols:
        c = complex(val.evalf())
        if abs(c.imag) < 1e-6 and math.isfinite(c.real):
            return c.real
    return None

def verify_values(steps):
    for k_id in sorted(steps, key=_line_num):
        got, exp_val = steps[k_id]
        try:
            g_num, e_num = _to_real_float(got), _to_real_float(exp_val)
            if g_num is not None and e_num is not None:
                # Pure relative tolerance (1.5%) works accurately at ANY scale (1e-34 to 1e+24),
                # accepting standard textbook rounding (e.g. pi=3.14) while catching 10x exponent errors.
                tol = (0.015 * abs(e_num)) if e_num != 0.0 else 1e-9
                ok = abs(g_num - e_num) <= tol
                if ok:
                    print(f"Line [{k_id}]: MATCH (got={g_num:.6g}, expected={e_num:.6g})")
                else:
                    ratio = f", ratio={g_num / e_num:.4g}x" if abs(e_num) > 1e-30 else ""
                    print(f"Line [{k_id}]: MISMATCH (got={g_num:.6g}, expected={e_num:.6g}{ratio})")
            else:
                ok = got == exp_val
                print(f"Line [{k_id}]: {'MATCH' if ok else 'MISMATCH'} (got={got}, expected={exp_val})")
        except Exception as e:
            print(f"Line [{k_id}]: SKIP ({e})")
'''

_SYMPY_WORKER_LOOP = r'''
import gc, io, json, re, signal, sys
from sympy.core.cache import clear_cache
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_REAL_OUT, _REAL_ERR = sys.stdout, sys.stderr
_BASE_NS = dict(globals())

_W_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_W_LOCALS = {
    "ln": sp.log, "log": sp.log, "sqrt": sp.sqrt, "Abs": sp.Abs, "abs": sp.Abs,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "cot": sp.cot, "sec": sp.sec, "csc": sp.csc,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "acot": sp.acot, "asec": sp.asec, "acsc": sp.acsc,
    "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan, "arccot": sp.acot, "arcsec": sp.asec, "arccsc": sp.acsc,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "exp": sp.exp, "pi": sp.pi, "e": sp.E, "E": sp.E,
}
_W_CHAR_MAP = str.maketrans({
    "π": "pi", "√": "sqrt", "×": "*", "÷": "/", "−": "-", "²": "^2", "³": "^3",
    "θ": "theta", "φ": "phi", "ϕ": "phi", "α": "alpha", "β": "beta", "γ": "gamma",
    "δ": "delta", "ε": "epsilon", "λ": "lambda", "μ": "mu", "ω": "omega", "σ": "sigma",
    "τ": "tau", "ρ": "rho", "Δ": "Delta", "Φ": "Phi", "Ω": "Omega", "°": "",
})
_W_RE_LATEX_GREEK = re.compile(r"\\(alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|phi|varphi|chi|psi|omega|Delta|Theta|Lambda|Pi|Sigma|Phi|Psi|Omega)\b")
_W_RE_WS = re.compile(r"\s+")
_W_RE_TRAILING_C = re.compile(r"\+\s*c\s*$", re.IGNORECASE)
_W_RE_LATEX_FRAC = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_W_RE_LATEX_FUNC = re.compile(r"\\(ln|log|sqrt|sin|cos|tan|cot|sec|csc|exp|arcsin|arccos|arctan|arccot)")
_W_RE_INV_TRIG_PAREN = re.compile(r"\b(sin|cos|tan|cot|sec|csc)\s*\^\s*\(?-1\)?\s*\(", re.IGNORECASE)
_W_RE_INV_TRIG_ARG = re.compile(r"\b(sin|cos|tan|cot|sec|csc)\s*\^\s*\(?-1\)?\s+([a-zA-Z0-9_.]+)", re.IGNORECASE)
_W_RE_ABS_BARS = re.compile(r"\|([^|]+)\|")
_W_RE_SCI_NUM = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+|(?:\s*[*×x]\s*10\^\{?[+-]?\d+\}?))?(?:/\d+(?:\.\d+)?)?)\s*([a-zA-Z°/%^0-9·\-\s]*)\s*$")

def _w_clean_math(expr_str):
    s = _W_RE_TRAILING_C.sub("", expr_str.strip()).translate(_W_CHAR_MAP)
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "").replace("\\cdot", "*").replace("{", "(").replace("}", ")")
    s = _W_RE_LATEX_FRAC.sub(r"((\1)/(\2))", s)
    s = _W_RE_LATEX_GREEK.sub(r"\1", _W_RE_LATEX_FUNC.sub(r"\1", s))
    s = _W_RE_INV_TRIG_PAREN.sub(lambda m: f"a{m.group(1)}(", s)
    s = _W_RE_INV_TRIG_ARG.sub(lambda m: f"a{m.group(1)}({m.group(2)})", s)
    return _W_RE_ABS_BARS.sub(r"Abs(\1)", s).strip()

def _w_numeric_unit_match(user_ans, expected_ans):
    mu, me = _W_RE_SCI_NUM.match(user_ans), _W_RE_SCI_NUM.match(expected_ans)
    if not (mu and me) or _W_RE_WS.sub("", mu.group(2).lower()) != _W_RE_WS.sub("", me.group(2).lower()):
        return False
    try:
        u_str = _w_clean_math(mu.group(1)).replace("^", "**")
        e_str = _w_clean_math(me.group(1)).replace("^", "**")
        u_val = float(sp.sympify(u_str).evalf())
        e_val = float(sp.sympify(e_str).evalf())
        tol = (0.015 * abs(e_val)) if e_val != 0.0 else 1e-9
        return abs(u_val - e_val) <= tol
    except Exception:
        return False

def _w_grade_equiv(user_ans, expected_ans):
    if _w_numeric_unit_match(user_ans, expected_ans):
        return True
    try:
        u, e = _w_clean_math(user_ans), _w_clean_math(expected_ans)
        if not u or not e:
            return False
        u_expr = parse_expr(u, local_dict=_W_LOCALS, transformations=_W_TRANSFORMS)
        e_expr = parse_expr(e, local_dict=_W_LOCALS, transformations=_W_TRANSFORMS)
        if sp.simplify(u_expr - e_expr) == 0:
            return True
        if u_expr.is_number and e_expr.is_number:
            u_num, e_num = complex(u_expr.evalf()), complex(e_expr.evalf())
            if abs(u_num.imag) < 1e-4 and abs(e_num.imag) < 1e-4:
                tol = (0.015 * abs(e_num.real)) if e_num.real != 0.0 else 1e-9
                return abs(u_num.real - e_num.real) <= tol
        syms = sorted(u_expr.free_symbols | e_expr.free_symbols, key=lambda s: s.name)
        if 1 <= len(syms) <= 4:
            checked = 0
            for pool in (
                (0.37, 0.61, 0.79, 0.23),
                (2.41, 3.19, 4.07, 5.23),
                (1.73, 2.89, 3.71, 4.63),
                (-0.41, 0.59, -0.73, 0.29),
            ):
                subs_map = {sym: pool[i] for i, sym in enumerate(syms)}
                try:
                    uv, ev = complex(u_expr.subs(subs_map).evalf()), complex(e_expr.subs(subs_map).evalf())
                    if abs(uv.imag) > 1e-4 or abs(ev.imag) > 1e-4:
                        continue
                    tol = (0.005 * abs(ev.real)) if ev.real != 0.0 else 1e-9
                    if abs(uv.real - ev.real) > tol:
                        return False
                    checked += 1
                    if checked == 2:
                        return True
                except Exception:
                    continue
        return False
    except Exception:
        return None

def _on_alarm(signum, frame):
    raise TimeoutError("verification timed out")

signal.signal(signal.SIGALRM, _on_alarm)

for _raw in sys.stdin:
    _raw = _raw.strip()
    if not _raw:
        continue
    try:
        _req = json.loads(_raw)
    except Exception:
        continue

    if _req.get("mode") == "ping":
        _REAL_OUT.write(json.dumps({"ok": True}) + "\n")
        _REAL_OUT.flush()
        continue

    if _req.get("mode") == "grade":
        _match = None
        try:
            signal.alarm(4)
            _match = _w_grade_equiv(_req.get("user_ans", ""), _req.get("expected_ans", ""))
        except Exception:
            _match = None
        finally:
            signal.alarm(0)
            clear_cache()
            gc.collect()
        _REAL_OUT.write(json.dumps({"ok": True, "match": _match}) + "\n")
        _REAL_OUT.flush()
        continue

    _buf_out, _buf_err, _ok = io.StringIO(), io.StringIO(), False
    try:
        _code = _req["code"]
        _ns = dict(_BASE_NS)
        sys.stdout, sys.stderr = _buf_out, _buf_err
        signal.alarm(7)
        exec(_code, _ns, _ns)
        _ok = True
    except Exception as _e:
        _buf_err.write(f"{type(_e).__name__}: {_e}\n")
    finally:
        signal.alarm(0)
        sys.stdout, sys.stderr = _REAL_OUT, _REAL_ERR
        clear_cache()
        gc.collect()
    _REAL_OUT.write(json.dumps({
        "ok": _ok,
        "stdout": _buf_out.getvalue()[:1500],
        "stderr": _buf_err.getvalue()[:500],
    }) + "\n")
    _REAL_OUT.flush()
'''

ALLOWED_VERIFY_IMPORTS = {"math", "cmath", "sympy", "fractions", "decimal", "itertools"}
BANNED_VERIFY_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "input",
    "breakpoint", "getattr", "setattr", "delattr", "globals", "locals", "vars",
}


class _SympyWorker:
    """Single pre-warmed, sandboxed SymPy subprocess shared by verifier and answer grader.
    Pre-warms in a background thread during startup so the first user check takes ~0.03s
    instead of waiting 12-15s for `import sympy` on Render Free's 0.1 vCPU.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._calls = 0
        self._warm = False
        self._script = VERIFY_HARNESS + "\n" + _SYMPY_WORKER_LOOP

    def is_warm(self) -> bool:
        return self._warm and self._proc is not None and self._proc.poll() is None

    def _spawn(self) -> subprocess.Popen:
        self._calls = 0
        return subprocess.Popen(
            [sys.executable, "-u", "-c", self._script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd="/tmp",
        )

    def _kill_locked(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
            self._calls = 0
            self._warm = False

    def close(self) -> None:
        with self._lock:
            self._kill_locked()

    def warm_async(self) -> None:
        def _bg():
            try:
                with self._lock:
                    resp = self._exchange_locked({"mode": "ping"}, timeout=8.0)
                    if resp and resp.get("ok"):
                        self._warm = True
                print("--> SymPy worker pre-warmed and ready.")
            except Exception as e:
                print("--> SymPy pre-warm note:", e)

        threading.Thread(target=_bg, daemon=True).start()

    def _exchange_locked(self, payload: dict, timeout: float) -> Optional[dict]:
        cold_start = self._proc is None or self._proc.poll() is not None
        if cold_start:
            self._proc = self._spawn()
        proc = self._proc
        wait_timeout = (timeout + 25.0) if cold_start else timeout
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            ready, _, _ = select.select([proc.stdout], [], [], wait_timeout)
            if not ready:
                print(f"--> SymPy timed out after {wait_timeout:.0f}s (cold_start={cold_start}); recycling worker.")
                self._kill_locked()
                return {"_timeout": True}
            line = proc.stdout.readline()
            if not line:
                try:
                    err_txt = (proc.stderr.read() or "").strip() if proc.stderr else ""
                    if err_txt:
                        print("--> SymPy worker crashed:", err_txt[-400:])
                except Exception:
                    pass
                self._kill_locked()
                return None
            if payload.get("mode") != "ping":
                self._calls += 1
            resp = json.loads(line)
            self._warm = True
            if self._calls >= SYMPY_WORKER_MAX_CALLS:
                self._kill_locked()
            return resp
        except Exception as e:
            print("--> SymPy worker reset:", e)
            self._kill_locked()
            return None

    def run(self, code: str, timeout: float = 10.0) -> Tuple[str, str]:
        with self._lock:
            resp = self._exchange_locked({"mode": "verify", "code": code}, timeout)
            if resp is None:
                return "", "Worker closed unexpectedly"
            if resp.get("_timeout"):
                return "", "TimeoutError: verification timed out"
            out = resp.get("stdout", "").strip()[:1500]
            err = resp.get("stderr", "").strip()[:400]
            if resp.get("ok") and out:
                return out, ""
            if err:
                print("--> SymPy runtime note:", err.splitlines()[-1])
            return out, err

    def grade_equiv(self, user_ans: str, expected_ans: str, timeout: float = 5.0) -> Optional[bool]:
        with self._lock:
            resp = self._exchange_locked(
                {"mode": "grade", "user_ans": user_ans, "expected_ans": expected_ans},
                timeout,
            )
            if not resp or resp.get("_timeout"):
                return None
            return resp.get("match")


_sympy_worker = _SympyWorker()
_http_client: Optional[httpx.AsyncClient] = None
_TABLE_COLS: Dict[str, Set[str]] = {}
_MODEL_COOLDOWN_UNTIL: Dict[str, float] = {}
_ANALYSIS_CACHE: "OrderedDict[Tuple[str, str, str], Tuple[Optional[list], str, str]]" = OrderedDict()
_CHECK_LOCK = asyncio.Semaphore(1)


def _cache_get(key: Tuple[str, str, str]):
    val = _ANALYSIS_CACHE.get(key)
    if val is not None:
        _ANALYSIS_CACHE.move_to_end(key)
    return val


def _cache_put(key: Tuple[str, str, str], val: Tuple[Optional[list], str, str]) -> None:
    _ANALYSIS_CACHE[key] = val
    _ANALYSIS_CACHE.move_to_end(key)
    while len(_ANALYSIS_CACHE) > MAX_CACHE_ENTRIES:
        _ANALYSIS_CACHE.popitem(last=False)


def _refresh_table_cols() -> None:
    with get_conn() as conn:
        for table in ("check_sessions", "skill_mastery", "drill_sessions"):
            _TABLE_COLS[table] = {
                r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }


def _prune_old_uploads() -> None:
    try:
        files = sorted(UPLOAD_DIR.glob("*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[MAX_STORED_UPLOADS:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _http_client
    init_db()
    _refresh_table_cols()
    timeout = httpx.Timeout(connect=10.0, read=95.0, write=30.0, pool=10.0)
    limits = httpx.Limits(max_keepalive_connections=8, max_connections=16)
    _http_client = httpx.AsyncClient(timeout=timeout, limits=limits)
    _sympy_worker.warm_async()
    try:
        yield
    finally:
        await _http_client.aclose()
        _http_client = None
        _sympy_worker.close()


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


class SubmitRequest(BaseModel):
    session_id: str
    answer_1: str
    answer_2: str


class PracticeSkillRequest(BaseModel):
    error_tag: Optional[str] = None
    language: str = "en-GB"


class SubmitDrillRequest(BaseModel):
    drill_id: str
    answer_1: str
    answer_2: str


def _lang_directive(language: str) -> str:
    return LANGUAGE_INSTRUCTIONS.get(language, LANGUAGE_INSTRUCTIONS["en-GB"])


def _get_http_client() -> httpx.AsyncClient:
    if _http_client is None:
        raise HTTPException(status_code=503, detail="HTTP client not initialized.")
    return _http_client


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()


def _extract_python_code(raw_reply: str) -> str:
    m = _RE_FENCED_PY.search(raw_reply)
    if m:
        return m.group(1).strip()
    m_open = _RE_OPEN_PY.search(raw_reply)
    if m_open:
        return m_open.group(1).strip()
    lines = raw_reply.strip().splitlines()
    for i, ln in enumerate(lines):
        if _RE_PY_START.match(ln):
            return "\n".join(lines[i:]).strip()
    return raw_reply.strip()


def run_safe_python_verifier(raw_reply: str) -> Tuple[str, str]:
    if not raw_reply or raw_reply.strip().upper().startswith("SKIP"):
        return "", ""
    code = _extract_python_code(raw_reply)
    if not code or code.upper() == "SKIP":
        return "", ""
    code = _RE_SP_HELPER.sub(r"\1", code)

    try:
        tree = ast.parse(code)
        if not tree.body:
            return "", "SyntaxError: script contained only comments with no executable verify_* call"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] not in ALLOWED_VERIFY_IMPORTS:
                        return "", f"Disallowed import: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                if (node.module or "").split(".")[0] not in ALLOWED_VERIFY_IMPORTS:
                    return "", f"Disallowed import: {node.module}"
            elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                return "", f"Disallowed private attribute: {node.attr}"
            elif isinstance(node, ast.Name) and (
                node.id in BANNED_VERIFY_NAMES or (node.id.startswith("_") and node.id != "_")
            ):
                return "", f"Disallowed identifier: {node.id}"
        verify_call_count = sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id.startswith("verify_")
        )
        if verify_call_count >= 3:
            return "", (
                f"Too many separate verify_* calls ({verify_call_count}); "
                "use ONE single verify_equations(subs_dict, {1: (lhs1, rhs1), ...}) call covering all lines."
            )
    except SyntaxError as e:
        print("--> Stage 1.5 syntax error:", e)
        return "", f"SyntaxError: {e}"

    print("--> Stage 1.5 script:\n", code)
    return _sympy_worker.run(code)


def _apply_model_thinking_params(payload: dict, model_name: str, enable_thinking: bool) -> None:
    low_name = model_name.lower()
    if "nemotron-3-ultra" in low_name:
        payload["reasoning_effort"] = "medium" if enable_thinking else "none"
    elif "kimi" in low_name:
        payload["reasoning_effort"] = "low" if enable_thinking else "none"
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}


async def _llm_chat(
    client: httpx.AsyncClient,
    system_prompt: str,
    user_content: str,
    *,
    images: Optional[List[str]] = None,
    max_tokens: int = 4096,
    json_mode: bool = False,
    thinking_level: str = "LOW",
    stage_label: str = "NVIDIA NIM",
    raise_on_error: bool = False,
    prefer_strong_vl: bool = False,
    preferred_model: Optional[str] = None,
    allow_fallback: bool = True,
    timeout_override: Optional[float] = None,
) -> str:
    api_key = NVIDIA_API_KEY or os.getenv("NVIDIA_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="NVIDIA_API_KEY is not configured on the server.",
        )

    messages: List[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if images:
        base_vision = (
            [m for m in dict.fromkeys((NVIDIA_TEXT_MODEL, NVIDIA_VISION_MODEL, NVIDIA_VISION_FALLBACK)) if m]
            if prefer_strong_vl
            else list(NVIDIA_VISION_CASCADE)
        )
        ordered = (
            [preferred_model] + [m for m in base_vision if m != preferred_model]
            if preferred_model
            else base_vision
        )
        content_parts: List[dict] = [{"type": "text", "text": user_content}]
        for b64_img in images:
            image_url = (
                b64_img
                if b64_img.startswith("data:")
                else f"data:image/jpeg;base64,{b64_img}"
            )
            content_parts.append(
                {"type": "image_url", "image_url": {"url": image_url}}
            )
        messages.append({"role": "user", "content": content_parts})
    else:
        ordered = list(NVIDIA_TEXT_CASCADE)
        messages.append({"role": "user", "content": user_content})

    now = time.monotonic()
    if not allow_fallback and ordered:
        # Single-shot optional peer (e.g. Stage 1B consensus): skip immediately if on cooldown
        if _MODEL_COOLDOWN_UNTIL.get(ordered[0], 0.0) > now:
            return ""
        models_to_try = [ordered[0]]
    else:
        models_to_try = [m for m in ordered if _MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now] + [
            m for m in ordered if _MODEL_COOLDOWN_UNTIL.get(m, 0.0) > now
        ]

    lvl = (thinking_level or "LOW").upper()
    enable_thinking = (lvl == "HIGH") or (NVIDIA_ENABLE_THINKING and lvl == "MEDIUM")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    last_status, last_text = 500, ""
    t0 = time.monotonic()

    for m_idx, model_name in enumerate(models_to_try):
        payload: dict = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max(max_tokens, 4096) if enable_thinking else max_tokens,
            "temperature": 0.6 if enable_thinking else 0.15,
            "stream": False,
        }
        _apply_model_thinking_params(payload, model_name, enable_thinking)

        has_fallback_left = m_idx < len(models_to_try) - 1
        if timeout_override is not None:
            req_timeout = timeout_override
        elif has_fallback_left:
            req_timeout = 24.0 if enable_thinking else (20.0 if max_tokens >= 2500 else 15.0)
        else:
            req_timeout = 38.0 if enable_thinking else 30.0

        max_attempts = 1 if (not allow_fallback) else 2
        for attempt in range(max_attempts):
            try:
                resp = await client.post(
                    NVIDIA_BASE_URL, headers=headers, json=payload, timeout=req_timeout
                )
            except httpx.HTTPError as net_err:
                last_status, last_text = 503, str(net_err)
                _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + (240.0 if isinstance(net_err, httpx.TimeoutException) else 90.0)
                if has_fallback_left:
                    print(f"--> {stage_label} ({model_name}) network/timeout error ({req_timeout:.0f}s); failing over...")
                    break
                if isinstance(net_err, httpx.TimeoutException) or not allow_fallback:
                    print(f"--> {stage_label} ({model_name}) timed out after {req_timeout:.0f}s; aborting retry.")
                    break
                await asyncio.sleep(1.0)
                continue

            if resp.status_code == 200:
                data = resp.json()
                dt = time.monotonic() - t0
                usage = data.get("usage") or {}
                print(
                    f"--> {stage_label} ({model_name}) {dt:.2f}s | "
                    f"in={usage.get('prompt_tokens', 0)} "
                    f"out={usage.get('completion_tokens', 0)}"
                )
                choices = data.get("choices") or []
                if not choices:
                    return ""
                choice = choices[0]
                content = ((choice.get("message") or {}).get("content") or "").strip()
                if content:
                    return content
                last_status = 502
                last_text = f"Empty content (finish_reason={choice.get('finish_reason')})"
                if attempt == 0:
                    payload["max_tokens"] = max(4096, int(payload.get("max_tokens", 2048)))
                    payload.pop("reasoning_effort", None)
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                    continue
                break

            last_status, last_text = resp.status_code, resp.text[:400]

            if resp.status_code in (401, 403):
                raise HTTPException(
                    status_code=resp.status_code,
                    detail=(
                        f"NVIDIA NIM rejected NVIDIA_API_KEY (HTTP {resp.status_code}). "
                        "Confirm it is a build.nvidia.com nvapi- key and Public API Endpoints are enabled."
                    ),
                )

            if resp.status_code == 400 and (
                "reasoning_effort" in payload or "chat_template_kwargs" in payload
            ):
                payload.pop("reasoning_effort", None)
                payload.pop("chat_template_kwargs", None)
                continue

            if resp.status_code == 404:
                _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + 600.0
                print(f"--> {stage_label} ({model_name}) HTTP 404; cooling down 10m...")
                break

            if resp.status_code == 429:
                _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + 60.0
                if has_fallback_left:
                    print(f"--> {stage_label} ({model_name}) 429; instant failover...")
                    break
                wait_s = 2.0 * (attempt + 1)
                print(f"--> {stage_label} ({model_name}) 429; retrying in {wait_s:.0f}s...")
                await asyncio.sleep(wait_s)
                continue

            if resp.status_code in (502, 503, 504, 529):
                _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + 90.0
                if has_fallback_left:
                    print(f"--> {stage_label} ({model_name}) HTTP {resp.status_code}; cooling down 90s & failing over...")
                    break
                await asyncio.sleep(1.5 * (attempt + 1))
                continue

            print(f"--> {stage_label} ({model_name}) HTTP {resp.status_code}: {last_text}")
            break

    if raise_on_error:
        raise HTTPException(
            status_code=last_status,
            detail=f"{stage_label} ({last_status}): {last_text}",
        )
    return ""


# ---------------------------------------------------------------------------
# Precision Ruler-Grid Line Localization (eliminates VLM spatial drift forever)
# ---------------------------------------------------------------------------
def _enhance_handwriting_for_ai(img: Image.Image) -> Image.Image:
    """Pure-Pillow illumination flattening + reverse-page bleed-through suppression.
    Zero extra dependencies (no numpy/opencv), ~80-110ms, memory-safe for Render 512MB.
    - Flattens uneven phone lighting/shadows via wide downscaled background subtraction.
    - Suppresses faint reverse-page ghost ink & paper noise while keeping dark foreground
      ink, thin exponents, minus signs, decimal dots, and colored pen marks razor-sharp.
    """
    w, h = img.size
    small = img.resize((max(16, w // 4), max(16, h // 4)), Image.Resampling.BILINEAR)
    bg_small = small.filter(ImageFilter.GaussianBlur(radius=max(6, min(small.size) // 24)))
    bg = bg_small.resize((w, h), Image.Resampling.BILINEAR)
    small.close()
    bg_small.close()

    ink_darkness = ImageChops.subtract(bg, img)
    bg.close()
    flat = ImageOps.invert(ink_darkness)
    ink_darkness.close()

    lut = [
        0 if v <= 20 else (255 if v >= 230 else round((v - 20) * 255 / 210))
        for v in range(256)
    ] * 3
    cleaned = flat.point(lut)
    flat.close()

    orig_crisp = ImageOps.autocontrast(img, cutoff=1)
    blended = Image.blend(orig_crisp, cleaned, alpha=0.72)
    orig_crisp.close()
    cleaned.close()

    out = ImageEnhance.Sharpness(blended).enhance(1.35)
    blended.close()
    return out


def _find_whitespace_seam_y(gray_small: Image.Image, target_frac: float, window_frac: float = 0.05) -> float:
    """Scan grayscale row brightness in [target - window, target + window] and snap the crop
    boundary onto the brightest empty whitespace row between handwritten lines (~3ms)."""
    sw, sh = gray_small.size
    y_lo = max(1, round((target_frac - window_frac) * sh))
    y_hi = min(sh - 2, round((target_frac + window_frac) * sh))
    if y_hi <= y_lo:
        return target_frac
    px = gray_small.tobytes()
    best_y, best_score = round(target_frac * sh), -1.0
    # Ignore leftmost/rightmost 8% margins when measuring row ink density
    x_lo, x_hi = max(0, round(sw * 0.08)), min(sw, round(sw * 0.92))
    span = max(1, x_hi - x_lo)
    for y in range(y_lo, y_hi + 1):
        row = px[y * sw + x_lo : y * sw + x_hi]
        # Average brightness of row (255 = pure empty paper gap, lower = handwritten ink)
        score = sum(row) / span
        if score > best_score:
            best_score, best_y = score, y
    return best_y / sh


def _make_zoomed_page_strips(orig_img: Optional[Image.Image], max_strip_w: int = 800, max_strip_h: int = 900) -> List[str]:
    """Split a portrait/tall page into 2 overlapping high-resolution zoomed halves (~0-58% and
    ~42-100%), snapping each interior cut onto the brightest whitespace gap between handwritten
    lines so no ink strokes are ever sliced in half."""
    if orig_img is None:
        return []
    w, h = orig_img.size
    if (h / max(1, w)) < 0.85:
        return []
    gray_small = orig_img.convert("L").resize((min(160, w), min(240, h)), Image.Resampling.BILINEAR)
    top_end_frac = _find_whitespace_seam_y(gray_small, 0.58, window_frac=0.05)
    bot_start_frac = _find_whitespace_seam_y(gray_small, 0.42, window_frac=0.05)
    gray_small.close()
    if bot_start_frac >= top_end_frac - 0.06:
        bot_start_frac, top_end_frac = 0.42, 0.58
    strips: List[str] = []
    for y1_frac, y2_frac in ((0.0, top_end_frac), (bot_start_frac, 1.0)):
        crop = orig_img.crop((0, round(y1_frac * h), w, round(y2_frac * h)))
        if crop.width > max_strip_w or crop.height > max_strip_h:
            scale = min(max_strip_w / max(1, crop.width), max_strip_h / max(1, crop.height))
            crop = crop.resize(
                (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                _RESAMPLE_LANCZOS,
            )
        enh_crop = _enhance_handwriting_for_ai(crop); crop.close(); crop = enh_crop
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=78, optimize=True)
        strips.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
        crop.close()
    return strips


def _make_ruler_overlay_b64(orig_img: Image.Image) -> str:
    """Overlay crisp 0..1000 blue Y-ruler and orange X-ruler ticks directly on a copy
    of the image (1:1 coordinates, ~30 ms, ~120 KB JPEG) so the VLM reads exact
    [ymin, xmin, ymax, xmax] off the ruler instead of guessing.
    """
    base = orig_img.copy()
    if max(base.size) > MAX_AI_IMAGE_DIM:
        base.thumbnail((MAX_AI_IMAGE_DIM, MAX_AI_IMAGE_DIM), _RESAMPLE_LANCZOS)
    w, h = base.size
    rgba = base.convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.load_default(size=max(13, round(min(w, h) * 0.017)))
    except TypeError:
        font = ImageFont.load_default()

    for y_val in range(25, 1000, 25):
        py = round(y_val * h / 1000)
        if y_val % 50 != 0:
            draw.line([(0, py), (w, py)], fill=(0, 120, 255, 22), width=1)
            continue
        is_major = y_val % 100 == 0
        draw.line([(0, py), (w, py)], fill=(0, 120, 255, 80 if is_major else 48), width=1)
        lbl = str(y_val)
        tb = draw.textbbox((0, 0), lbl, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        draw.rectangle([2, max(0, py - th // 2 - 1), tw + 6, min(h, py + th // 2 + 2)], fill=(255, 255, 255, 215))
        draw.text((4, max(0, py - th // 2 - 1)), lbl, fill=(0, 80, 200, 255), font=font)
        if is_major:
            rx = w - tw - 6
            draw.rectangle([rx - 2, max(0, py - th // 2 - 1), w - 2, min(h, py + th // 2 + 2)], fill=(255, 255, 255, 215))
            draw.text((rx, max(0, py - th // 2 - 1)), lbl, fill=(0, 80, 200, 255), font=font)

    for x_val in range(100, 1000, 100):
        px = round(x_val * w / 1000)
        draw.line([(px, 0), (px, h)], fill=(220, 60, 0, 40), width=1)
        lbl = str(x_val)
        tb = draw.textbbox((0, 0), lbl, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        draw.rectangle([max(0, px - tw // 2 - 2), 2, min(w, px + tw // 2 + 2), th + 5], fill=(255, 255, 255, 215))
        draw.text((max(0, px - tw // 2), 2), lbl, fill=(190, 40, 0, 255), font=font)

    out = Image.alpha_composite(rgba, overlay).convert("RGB")
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    base.close()
    rgba.close()
    overlay.close()
    out.close()
    return b64


def _parse_located_bbox(raw_text: str) -> Optional[List[int]]:
    obj = _try_parse_json_with_key(raw_text, "ymin")
    if obj is None:
        return None
    try:
        vals = [float(obj[k]) for k in ("ymin", "xmin", "ymax", "xmax")]
    except (KeyError, TypeError, ValueError):
        return None
    scale = 1000.0 if max(vals) <= 1.5 else 1.0
    ymin, xmin, ymax, xmax = [max(0, min(1000, round(v * scale))) for v in vals]
    if ymax <= ymin or xmax <= xmin:
        return None
    if (ymax - ymin) < 10 or (ymax - ymin) > 320 or (xmax - xmin) < 25:
        return None
    return [
        max(0, ymin - 2),
        max(0, xmin - 4),
        min(1000, ymax + 2),
        min(1000, xmax + 4),
    ]


async def _locate_line_bbox(
    client: httpx.AsyncClient,
    ruler_b64: str,
    transcription: str,
    target_id: int,
    target_text_override: str = "",
) -> Optional[List[int]]:
    target_text = (target_text_override or _get_transcription_line(transcription, target_id)).strip()
    if not target_text or not ruler_b64:
        return None
    prev_text = _get_transcription_line(transcription, target_id - 1) if target_id > 1 else ""
    next_text = _get_transcription_line(transcription, target_id + 1)

    ctx_parts = []
    if prev_text:
        ctx_parts.append(f"Previous line: {prev_text}")
    ctx_parts.append(f"TARGET LINE TO LOCATE: {target_text}")
    if next_text:
        ctx_parts.append(f"Next line: {next_text}")

    raw = await _llm_chat(
        client,
        LOCATE_LINE_PROMPT,
        "\n".join(ctx_parts) + "\nRead the tight [ymin, xmin, ymax, xmax] directly off the blue Y ruler and orange X ruler. Output ONLY JSON.",
        images=[ruler_b64],
        max_tokens=256,
        json_mode=True,
        thinking_level="LOW",
        stage_label=f"NVIDIA NIM Locate [{target_id}]",
    )
    bbox = _parse_located_bbox(raw)
    print(f"--> Ruler-located Line [{target_id}]: {bbox}")
    return bbox


def _crop_bbox_images(orig_img: Image.Image, bbox: List[int]) -> List[str]:
    w, h = orig_img.size
    ymin, xmin, ymax, xmax = bbox
    y1, y2 = round(ymin * h / 1000), round(ymax * h / 1000)
    x1, x2 = round(xmin * w / 1000), round(xmax * w / 1000)

    pad_y = max(12, round((y2 - y1) * 0.22))
    pad_x = max(28, round(w * 0.04))
    crop = orig_img.crop((max(0, x1 - pad_x), max(0, y1 - pad_y), min(w, x2 + pad_x), min(h, y2 + pad_y)))
    enh_crop = _enhance_handwriting_for_ai(crop)
    crop.close()
    crop = enh_crop

    cw, ch = crop.size
    if ch < 150:
        scale = min(2.4, 155 / max(1, ch))
        crop = crop.resize((round(cw * scale), round(ch * scale)), _RESAMPLE_LANCZOS)
        cw, ch = crop.size

    if cw > ch * 6.5:
        mid, overlap = cw // 2, round(cw * 0.22)
        parts = [crop.crop((0, 0, min(cw, mid + overlap), ch)), crop.crop((max(0, mid - overlap), 0, cw, ch))]
    else:
        parts = [crop]

    out = []
    for part in parts:
        if part.width > MAX_ZOOM_CROP_WIDTH:
            part = part.resize(
                (MAX_ZOOM_CROP_WIDTH, max(1, round(part.height * (MAX_ZOOM_CROP_WIDTH / part.width)))),
                _RESAMPLE_LANCZOS,
            )
        buf = io.BytesIO()
        part.save(buf, format="JPEG", quality=86)
        out.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
        part.close()
    crop.close()
    return out


def _first_line_id(val) -> Optional[int]:
    """Coerce an LLM line ID field (int, list of ints like [12, 13, 14], or string like '[12]')
    into the first valid step line integer >= 2 so Recheck R2a/R2b findings are never dropped."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if val >= 2 else None
    items = val if isinstance(val, (list, tuple)) else [val]
    for item in items:
        if isinstance(item, int) and not isinstance(item, bool):
            if item >= 2:
                return item
        else:
            for m in re.findall(r"\d+", str(item)):
                n = int(m)
                if n >= 2:
                    return n
    return None


def _get_transcription_line(transcription: str, line_id: int) -> str:
    pat = re.compile(rf"^\s*\[?{line_id}\]\s*(.*)$")
    for ln in transcription.splitlines():
        m = pat.match(ln)
        if m:
            return m.group(1).strip()
    return ""


def _get_transcribed_line_ids(transcription: str) -> List[int]:
    ids = []
    for ln in transcription.splitlines():
        m = _RE_LINE_ID.match(ln)
        if m:
            k = int(m.group(1))
            if k not in ids:
                ids.append(k)
    return sorted(ids)


def _truncate_transcription_at(transcription: str, max_line_id: int) -> str:
    kept = []
    for ln in transcription.splitlines():
        m = _RE_LINE_ID.match(ln)
        if m:
            if int(m.group(1)) <= max_line_id:
                kept.append(ln)
        elif kept:
            kept.append(ln)
    return "\n".join(kept).strip() or transcription


def _estimate_complexity(transcription: str) -> str:
    line_ids = _get_transcribed_line_ids(transcription)
    line_count = len(line_ids) or len([ln for ln in transcription.splitlines() if ln.strip()])
    hard_ops = len(_RE_HARD_OPS.findall(transcription))
    if line_count <= 4 and hard_ops <= 2 and len(transcription) <= 200:
        return "simple"
    if line_count >= 7 or hard_ops >= 6 or len(transcription) >= 450:
        return "complex"
    return "medium"


def _needs_logic_recheck(transcription: str, verification_out: str) -> bool:
    if not _all_step_lines_matched(transcription, verification_out):
        return True
    return bool(_RE_LOGIC_RISK.search(transcription))


def _build_notation_context(transcription: str, bad_id: int) -> str:
    picked = []
    for ln in transcription.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        m = _RE_LINE_ID.match(ln)
        ln_id = int(m.group(1)) if m else None
        if ln_id == bad_id:
            continue
        if ln_id in (1, bad_id - 1) or _RE_DEF_WORD.search(ln):
            if ln not in picked:
                picked.append(ln)
        if len(picked) >= 4:
            break
    return " | ".join(picked)


def _line_is_match(verification_out: str, line_id: int) -> bool:
    return bool(re.search(rf"Line\s*\[?(?:line\s*)?{line_id}\]?\s*:\s*MATCH\b", verification_out, re.IGNORECASE))


def _find_matched_lines(verification_out: str) -> Set[int]:
    return {int(m.group(1)) for m in _RE_MATCH_LINE.finditer(verification_out)}


def _find_first_mismatch_line(verification_out: str) -> Optional[int]:
    statuses = [(int(m.group(1)), m.group(2).upper()) for m in _RE_STATUS_LINE.finditer(verification_out)]
    matched_ids = {k for k, st in statuses if st == "MATCH"}
    for k, st in statuses:
        if st == "MISMATCH" and k >= 2:
            if (k + 1) in matched_ids:
                continue
            return k
    return None


def _all_step_lines_matched(transcription: str, verification_out: str) -> bool:
    if not verification_out or _find_first_mismatch_line(verification_out) is not None or _RE_SKIP_LINE.search(verification_out):
        return False
    t_ids = _get_transcribed_line_ids(transcription)
    if len(t_ids) < 2:
        return False
    matched = _find_matched_lines(verification_out)
    return t_ids[-1] in matched and len(matched) >= max(1, len(t_ids) - 2)


def _missing_step_lines(transcription: str, verification_out: str) -> List[int]:
    t_ids = [k for k in _get_transcribed_line_ids(transcription) if k >= 2]
    matched = _find_matched_lines(verification_out)
    return [k for k in t_ids if k not in matched]


_RE_CONT_LINE = re.compile(r"^(?:[×*·+/\-\(]|\\(?:times|cdot|div|left)\b)")
_RE_NEW_EQ_LINE = re.compile(r"^(?:=|⇒|⟹|→|\\(?:Rightarrow|implies|rightarrow)\b)")


def _extract_single_logical_zoom_line(raw_zoom: str) -> str:
    """Keep the first transcribed equation line, merge any wrapped continuation lines
    (e.g. a trailing '× (...)' directly beneath), and STOP before the next separate
    equation line starting with '=' / '⇒' / '→'."""
    parts = []
    for raw_ln in raw_zoom.splitlines():
        ln = re.sub(r"^\s*\[?\d+\]?\s*", "", raw_ln.strip())
        ln = re.sub(r"\$\$+$", "$", ln).strip()
        if not ln:
            continue
        if not parts:
            parts.append(ln)
            continue
        if _RE_NEW_EQ_LINE.match(ln):
            break
        if _RE_CONT_LINE.match(ln):
            parts.append(ln)
        else:
            break
    return " ".join(parts).strip()


def _replace_transcription_line(transcription: str, line_id: int, new_text: str) -> str:
    stripped = new_text.strip()
    if not stripped:
        return transcription
    clean_new = _extract_single_logical_zoom_line(stripped)
    if not clean_new:
        return transcription
    out_lines, replaced = [], False
    pat = re.compile(rf"^\s*\[?{line_id}\]\s*.*$")
    for ln in transcription.splitlines():
        if not replaced and pat.match(ln):
            out_lines.append(f"[{line_id}] {clean_new}")
            replaced = True
        else:
            out_lines.append(ln)
    return "\n".join(out_lines)


def _normalize_math_diff(text: str) -> str:
    s = re.sub(r"[\s$]+", "", text.strip().rstrip(".,;"))
    return s.replace("\\left", "").replace("\\right", "").replace("\\,", "").replace("\\{", "(").replace("\\}", ")")


def _starts_with_connector(line_text: str) -> bool:
    return line_text.lstrip("$ ").lower().startswith(("=", "\\rightarrow", "\\Rightarrow".lower(), "\\implies", "=>", "\\therefore"))


def _repair_json_backslashes(text: str) -> str:
    return _RE_JSON_BAD_ESCAPE.sub(r"\\\\", _RE_JSON_LATEX_COLLISION.sub(r"\\\\\1", text))


def _try_parse_json_with_key(raw_text: str, required_key: str) -> Optional[dict]:
    if not raw_text or not raw_text.strip():
        return None
    cleaned = _RE_CHANNEL_TAG.sub("", _RE_THINK_TAG.sub("", raw_text)).strip()
    decoder = json.JSONDecoder()
    for candidate in (cleaned, _repair_json_backslashes(cleaned)):
        for i, ch in enumerate(candidate):
            if ch == "{":
                try:
                    obj, _ = decoder.raw_decode(candidate, i)
                    if isinstance(obj, dict) and required_key in obj:
                        return obj
                except json.JSONDecodeError:
                    continue
    return None


def _try_parse_llm_json(raw_text: str) -> Optional[dict]:
    return _try_parse_json_with_key(raw_text, "has_error")


def parse_llm_json(raw_text: str) -> dict:
    if not raw_text or not raw_text.strip():
        raise HTTPException(
            status_code=500,
            detail="NVIDIA NIM returned an empty reply. Check NVIDIA_API_KEY and model availability.",
        )
    parsed = _try_parse_llm_json(raw_text)
    if parsed is not None:
        return parsed
    print("--> RAW NVIDIA NIM REPLY (NOT JSON):\n", raw_text)
    raise HTTPException(status_code=500, detail=f"Model did not return valid JSON. Raw reply: {raw_text.strip()[:250]}")


def _parse_stage1_lines(raw_text: str) -> Tuple[str, list]:
    obj = _try_parse_json_with_key(raw_text, "lines")
    if obj is None and raw_text:
        for suffix in ("}", "]}", '"}]}'):
            obj = _try_parse_json_with_key(raw_text.rstrip() + suffix, "lines")
            if obj is not None:
                break
    if obj is None and raw_text:
        # Regex fallback if JSON has minor syntax corruption
        matches = re.findall(r'"id"\s*:\s*(\d+)\s*,\s*"text"\s*:\s*"((?:\\.|[^"\\])*)"', raw_text)
        if matches:
            obj = {"lines": [{"id": int(k), "text": v.replace('\\"', '"').replace("\\\\", "\\")} for k, v in matches]}
    if obj is None:
        return raw_text.strip(), []
    raw_lines = obj.get("lines")
    parsed_entries: List[dict] = []
    if isinstance(raw_lines, list):
        for idx, item in enumerate(raw_lines, 1):
            if isinstance(item, dict):
                ln_id = int(item.get("id") or idx)
                txt = str(item.get("text") or "").strip()
                if txt and "(header)" not in txt.lower():
                    parsed_entries.append({"id": ln_id, "text": txt})
            else:
                txt = re.sub(r"^\s*\[\d+\]\s*", "", str(item).strip())
                if txt and "(header)" not in txt.lower():
                    parsed_entries.append({"id": idx, "text": txt})
    elif isinstance(raw_lines, dict):
        for k, v in raw_lines.items():
            digits = "".join(ch for ch in str(k) if ch.isdigit())
            txt = str(v).strip()
            if digits and txt and "(header)" not in txt.lower():
                parsed_entries.append({"id": int(digits), "text": txt})

    parsed_entries.sort(key=lambda e: e["id"])
    for new_id, e in enumerate(parsed_entries, 1):
        e["id"] = new_id
    transcription = "\n".join(f"[{e['id']}] {e['text']}" for e in parsed_entries)
    return transcription, parsed_entries


_RE_CRIT_TOKENS = re.compile(
    r"(?:10\^\{?[+-]?\d+\}?|\^\s*\{?-1\}?|<=|>=|==|!=|[<>]|\[[0-9a-zA-Z_+\-]+\]|\d+(?:\.\d+)?|[{}])"
)


def _extract_handwriting_profile(raw_text: str) -> str:
    obj = _try_parse_json_with_key(raw_text, "handwriting_profile")
    if obj is None and raw_text:
        for suffix in ("}", "]}", '"}]}'):
            obj = _try_parse_json_with_key(raw_text.rstrip() + suffix, "handwriting_profile")
            if obj is not None:
                break
    return str((obj or {}).get("handwriting_profile") or "").strip()[:180]


def _critical_sig(text: str) -> List[str]:
    """Extract high-impact mathematical/code tokens (numbers, exponents, inverse ^-1,
    array brackets, comparison operators, braces) for Dual-VLM consensus diffing."""
    norm = (
        text.replace("−", "-")
        .replace("²", "^2")
        .replace("³", "^3")
        .replace("⁻¹", "^{-1}")
        .replace("×", "*")
    )
    return _RE_CRIT_TOKENS.findall(norm)


def _find_consensus_disagreements(lines_a: list, lines_b: list, max_lines: int = 2) -> List[int]:
    """Compare transcripts from two independent VLMs (Qwen4-35B vs Nemotron-120B) and return
    up to `max_lines` line IDs (from `lines_a`) where they disagree on critical tokens
    (numbers, exponents, array sizes, comparison operators, or closing braces).
    Prioritizes Line [1] and early declaration/setup lines [2..5] because silent misreads
    there cascade through the entire solution."""
    if not lines_a or not lines_b:
        return []
    b_texts = [str(e.get("text") or "") for e in lines_b]
    b_norms = [_normalize_math_diff(t) for t in b_texts]
    scored: List[Tuple[int, int]] = []

    for idx_a, entry_a in enumerate(lines_a):
        ln_id = int(entry_a["id"])
        txt_a = str(entry_a.get("text") or "")
        lo = max(0, idx_a - 2)
        hi = min(len(b_texts), idx_a + 3)
        norm_a = _normalize_math_diff(txt_a)
        best_j, best_ratio = None, -1.0
        for j in range(lo, hi):
            r = difflib.SequenceMatcher(None, norm_a, b_norms[j]).ratio()
            if r > best_ratio:
                best_ratio, best_j = r, j
        if best_j is None or best_ratio < 0.45:
            continue
        sig_a = _critical_sig(txt_a)
        sig_b = _critical_sig(b_texts[best_j])
        if not sig_a and not sig_b:
            continue
        if sig_a != sig_b:
            prio = 0 if ln_id == 1 else (1 if ln_id <= 5 else 2)
            scored.append((prio, ln_id))

    scored.sort(key=lambda pair: (pair[0], pair[1]))
    out: List[int] = []
    for _, ln_id in scored:
        if ln_id not in out:
            out.append(ln_id)
        if len(out) >= max_lines:
            break
    return out


async def _run_stage15(
    client: httpx.AsyncClient,
    transcription: str,
    extra_instruction: str = "",
) -> str:
    """Run SymPy verifier with 1 automatic self-healing retry if the Python snippet errors."""
    note = f"\n\n{extra_instruction}" if extra_instruction else ""
    s15_raw = await _llm_chat(
        client,
        VERIFY_PROMPT,
        f"Verify every computational/mathematical step line of this student's work:{note}\n\n{transcription}",
        max_tokens=2048,
        thinking_level="LOW",
        stage_label="NVIDIA NIM Stage 1.5",
    )
    if not s15_raw:
        return ""
    out, err = await asyncio.to_thread(run_safe_python_verifier, s15_raw)
    if (out and not err) or (not err):
        return out

    repair_raw = await _llm_chat(
        client,
        VERIFY_PROMPT,
        f"Your previous verification script failed with `{err}`.\nFix it (executable code only, NO comments, exact [k] keys, use verify_values with pure numbers for numeric Physics/Chemistry, and derive dependent parameters if using verify_equations):\n\n{transcription}",
        max_tokens=2048,
        thinking_level="LOW",
        stage_label="NVIDIA NIM Stage 1.5 repair",
    )
    if not repair_raw:
        return ""
    out2, _ = await asyncio.to_thread(run_safe_python_verifier, repair_raw)
    return out2


async def _zoom_verify_single_line(
    client: httpx.AsyncClient,
    orig_img: Optional[Image.Image],
    bbox: Optional[List[int]],
    transcription: str,
    target_id: int,
    handwriting_profile: str = "",
) -> Tuple[str, bool]:
    if orig_img is None or not bbox:
        return transcription, False
    old_line = _get_transcription_line(transcription, target_id)
    crop_b64_list = await asyncio.to_thread(_crop_bbox_images, orig_img, bbox)
    if not crop_b64_list:
        return transcription, False

    print(f"--> Zoom-verifying Line [{target_id}] ({len(crop_b64_list)} crop(s))...")
    split_note = (
        "Image 1 is the LEFT half and Image 2 is the RIGHT half of the same line (with slight overlap). "
        if len(crop_b64_list) == 2
        else ""
    )
    hw_note = f"Writer's handwriting quirks: {handwriting_profile}\n" if handwriting_profile else ""
    zoom_user_msg = (
        f"{split_note}{hw_note}Surrounding sheet context (for variable/symbol names only): "
        f"{_build_notation_context(transcription, target_id)}\n"
        "Transcribe ONLY the single line shown in the zoomed image(s) verbatim from the actual ink strokes. "
        "Inspect handwritten digits, powers of 10, exponents, signs, fractions, inverses ^{-1}, braces, and units closely. "
        "Output ONLY the single line."
    )
    zoomed_line = await _llm_chat(
        client,
        ZOOM_LINE_PROMPT,
        zoom_user_msg,
        images=crop_b64_list,
        max_tokens=1024,
        thinking_level="LOW",
        stage_label="NVIDIA NIM Zoom (Cross-Model)",
        prefer_strong_vl=True,
    )
    if not zoomed_line:
        return transcription, False
    print(f"--> Zoomed Line [{target_id}]: {zoomed_line!r}")
    updated = _replace_transcription_line(transcription, target_id, zoomed_line)
    new_line = _get_transcription_line(updated, target_id)
    if _normalize_math_diff(new_line) == _normalize_math_diff(old_line):
        return transcription, False
    if (_starts_with_connector(old_line) and not _starts_with_connector(new_line)) or (
        bool(old_line) and len(new_line) < len(old_line) * 0.55
    ):
        return transcription, False
    return updated, True


async def _run_visual_recheck(
    client: httpx.AsyncClient,
    b64_image: str,
    transcription: str,
    verification_out: str,
) -> Optional[dict]:
    ver_note = f"\n\nSymPy verification log:\n{verification_out}" if verification_out else ""
    raw = await _llm_chat(
        client,
        VISUAL_RECHECK_PROMPT,
        f"First pass found NO errors. Audit image vs transcription:\n\n{transcription}{ver_note}\n\nOutput ONLY JSON.",
        images=[b64_image],
        max_tokens=1024,
        json_mode=True,
        thinking_level="LOW",
        stage_label="NVIDIA NIM Recheck R2a",
    )
    parsed = _try_parse_json_with_key(raw, "confirmed_clean")
    print("--> Recheck R2a result:", parsed)
    return parsed


async def _run_logic_recheck(
    client: httpx.AsyncClient,
    transcription: str,
    verification_out: str,
) -> Optional[dict]:
    ver_note = f"\n\nSymPy verification log:\n{verification_out}" if verification_out else ""
    raw = await _llm_chat(
        client,
        LOGIC_RECHECK_PROMPT,
        f"First pass found NO errors. Check every step for domain, root, sign, unit, or logic flaws:\n\n{transcription}{ver_note}\n\nOutput ONLY JSON.",
        max_tokens=2048,
        json_mode=True,
        thinking_level="LOW",
        stage_label="NVIDIA NIM Recheck R2b",
    )
    parsed = _try_parse_json_with_key(raw, "confirmed_clean")
    print("--> Recheck R2b result:", parsed)
    return parsed


def _crop_context_band(orig_img: Image.Image, bbox: List[int]) -> Optional[str]:
    """Crop a wide high-res band covering the flagged line PLUS ~1.5 lines above and below
    so Claim Audit can inspect stylized braces, semicolons, and adjacent lines clearly."""
    w, h = orig_img.size
    ymin, xmin, ymax, xmax = bbox
    line_h = max(25, ymax - ymin)
    y1 = max(0, round((ymin - int(line_h * 1.6)) * h / 1000))
    y2 = min(h, round((ymax + int(line_h * 1.2)) * h / 1000))
    x1 = max(0, round(max(0, xmin - 120) * w / 1000))
    x2 = min(w, round(min(1000, xmax + 260) * w / 1000))
    if y2 <= y1 or x2 <= x1:
        return None
    crop = orig_img.crop((x1, y1, x2, y2))
    enh_crop = _enhance_handwriting_for_ai(crop); crop.close(); crop = enh_crop
    if crop.width > MAX_ZOOM_CROP_WIDTH:
        crop = crop.resize(
            (MAX_ZOOM_CROP_WIDTH, max(1, round(crop.height * (MAX_ZOOM_CROP_WIDTH / crop.width)))),
            _RESAMPLE_LANCZOS,
        )
    buf = io.BytesIO()
    crop.save(buf, format="JPEG", quality=88)
    crop.close()
    return base64.b64encode(buf.getvalue()).decode("utf-8")


async def _verify_claimed_error_visually(
    client: httpx.AsyncClient,
    b64_image: str,
    transcription: str,
    target_id: int,
    explanation: str,
    orig_img: Optional[Image.Image] = None,
    target_bbox: Optional[List[int]] = None,
    handwriting_profile: str = "",
) -> Optional[dict]:
    """Visual guardrail for non-SymPy errors (CS code, Biology, Chemistry, conceptual sheets):
    verifies against both the full page and a high-res zoomed band around target_id that
    Stage 2's claimed error is NOT caused by an OCR misread (e.g. new int[6] vs [5], or inline '}')."""
    audit_images = [b64_image]
    if orig_img is not None and target_bbox:
        band_b64 = await asyncio.to_thread(_crop_context_band, orig_img, target_bbox)
        if band_b64:
            audit_images.append(band_b64)
    hw_note = f"Writer's handwriting quirks: {handwriting_profile}\n\n" if handwriting_profile else ""
    raw = await _llm_chat(
        client,
        CLAIM_AUDIT_PROMPT,
        (
            f"{hw_note}Current transcription:\n\n{transcription}\n\n"
            f"Claimed error on Line [{target_id}]: {explanation}\n\n"
            f"Inspect the actual ink in the zoomed crop and full page for Line [{target_id}], its preceding line, and all earlier declaration/given lines it depends on. Output ONLY JSON."
        ),
        images=audit_images,
        max_tokens=1024,
        json_mode=True,
        thinking_level="LOW",
        stage_label=f"NVIDIA NIM Claim Audit [{target_id}]",
        prefer_strong_vl=True,
    )
    parsed = _try_parse_json_with_key(raw, "error_confirmed")
    print("--> Visual Claim Audit result:", parsed)
    return parsed


def _apply_ocr_corrections(transcription: str, corrections: list) -> Tuple[str, bool]:
    updated, any_changed = transcription, False
    if not isinstance(corrections, list):
        return transcription, False
    for item in corrections:
        if not isinstance(item, dict):
            continue
        try:
            ln_id = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        new_txt = str(item.get("text") or "").strip()
        if ln_id < 1 or not new_txt:
            continue
        old_txt = _get_transcription_line(updated, ln_id)
        if _normalize_math_diff(new_txt) != _normalize_math_diff(old_txt):
            updated = _replace_transcription_line(updated, ln_id, new_txt)
            any_changed = True
    return updated, any_changed


def _filter_verification_for_error(verification_out: str, confirmed_error_id: int) -> str:
    if not verification_out:
        return ""
    out, keep_detail = [], False
    for raw in verification_out.splitlines():
        m = _RE_STATUS_LINE.match(raw.strip())
        if m:
            k, st = int(m.group(1)), m.group(2).upper()
            if k < confirmed_error_id:
                if st == "MATCH":
                    out.append(raw)
                keep_detail = False
            elif k == confirmed_error_id:
                out.append(raw)
                keep_detail = True
            else:
                keep_detail = False
        elif raw.lstrip().startswith("->"):
            if keep_detail:
                out.append(raw)
        elif not _RE_SKIP_LINE.match(raw.strip()):
            out.append(raw)
    return "\n".join(out).strip()


def _merge_verification_after_edit(prev_ver: str, new_ver: str, edited_id: int) -> str:
    """Keep already-verified results for lines < edited_id (which were NOT modified),
    and take fresh verification lines >= edited_id from new_ver so a Stage 1.5 re-run
    can NEVER regress an earlier valid line and jump backwards."""
    if not prev_ver:
        return new_ver
    if not new_ver:
        return prev_ver

    def _split_blocks(log: str):
        blocks, cur_id, cur_lines = [], None, []
        for raw in log.splitlines():
            m = _RE_STATUS_LINE.match(raw.strip())
            if m:
                if cur_id is not None:
                    blocks.append((cur_id, cur_lines))
                cur_id, cur_lines = int(m.group(1)), [raw]
            elif cur_id is not None and raw.lstrip().startswith("->"):
                cur_lines.append(raw)
        if cur_id is not None:
            blocks.append((cur_id, cur_lines))
        return blocks

    kept = [ln for k, lns in _split_blocks(prev_ver) if k < edited_id for ln in lns]
    fresh = [ln for k, lns in _split_blocks(new_ver) if k >= edited_id for ln in lns]
    return "\n".join(kept + fresh).strip() or new_ver


def _enforce_confirmed_error(content: str, confirmed_error_id: int, transcription: str) -> str:
    parsed = _try_parse_llm_json(content)
    if parsed is None:
        return content
    changed = False
    if not parsed.get("has_error"):
        parsed["has_error"] = True
        changed = True
    raw_ids = parsed.get("error_line_ids") or []
    id_list = raw_ids if isinstance(raw_ids, list) else [raw_ids]
    int_ids = [int(n) for item in id_list for n in re.findall(r"\d+", str(item))]
    if confirmed_error_id not in int_ids:
        parsed["error_line_ids"] = [confirmed_error_id]
        parsed["error_line_transcription"] = _get_transcription_line(transcription, confirmed_error_id)
        changed = True
    elif not parsed.get("error_line_transcription"):
        parsed["error_line_transcription"] = _get_transcription_line(transcription, confirmed_error_id)
        changed = True
    return json.dumps(parsed) if changed else content


_RE_TRIVIAL_SURFACE_NITPICK = re.compile(
    r"\b(?:spelling|misspell\w*|typo|grammat\w*|grammar|missing\s+(?:a\s+)?closing\s+brace\s+before\s+else|"
    r"missing_closing_brace_before_else|missing_semicolon|missing\s+semicolon|missing\s+dot\s+in\s+import|"
    r"import\s+syntax|punctuation\s+error)\b",
    re.IGNORECASE,
)


def _is_trivial_surface_nitpick(parsed: Optional[dict]) -> bool:
    """Detect surface-level spelling/grammar/isolated-punctuation nitpicks on non-SymPy sheets
    (keeps real unbraced multi-statement else/if execution bugs, theory errors, and missing concepts)."""
    if not parsed or not parsed.get("has_error"):
        return False
    blob = " ".join(
        str(parsed.get(k) or "")
        for k in ("error_tag", "error_display_name", "hidden_explanation")
    )
    # Never treat unbraced multi-statement control-flow bugs (e.g. pt-- executing on underflow) as a nitpick
    if re.search(r"\b(?:unconditionally|multi[- ]?statement|underflow|overflow|still\s+executes|outside\s+the\s+else)\b", blob, re.IGNORECASE):
        return False
    return bool(_RE_TRIVIAL_SURFACE_NITPICK.search(blob))


def _is_solvable_problem(p: dict) -> bool:
    if not isinstance(p, dict):
        return False
    q = str(p.get("question") or "").strip()
    ans = str(p.get("expected_answer") or "").strip()
    if not q or not ans:
        return False
    if _RE_UNSOLVABLE_DRILL.search(q) or _RE_NON_ANSWER.match(ans) or "∫" in ans or "\\int" in ans:
        return False
    return True


def _has_valid_practice_pair(parsed: Optional[dict]) -> bool:
    if not parsed:
        return False
    probs = parsed.get("practice_problems")
    if not isinstance(probs, list) or len(probs) < 2:
        return False
    return all(_is_solvable_problem(p) for p in probs[:2])


def _validate_drills_with_sympy(parsed: Optional[dict]) -> bool:
    """Fast local SymPy sanity-check on generated math/numeric practice drills (~30-50ms):
    - Ensures every numeric/algebraic expected_answer parses cleanly in SymPy (so students
      can never get locked out by a malformed answer key).
    - Prunes any hallucinated inconsistent accepted_answers that don't match expected_answer.
    - Leaves pure alphabetic theory/concept answers and code boolean expressions untouched."""
    if not parsed or not parsed.get("has_error"):
        return True
    probs = parsed.get("practice_problems")
    if not isinstance(probs, list) or len(probs) < 2:
        return False
    for p in probs[:2]:
        if not _is_solvable_problem(p):
            return False
        exp_ans = str(p.get("expected_answer") or "").strip()
        if not re.search(r"[0-9]", exp_ans) and not re.search(r"[+\-*/^]", exp_ans):
            continue
        if any(op in exp_ans for op in ("==", "!=", "<=", ">=", "<", ">", "&&", "||")):
            continue
        self_ok = _sympy_worker.grade_equiv(exp_ans, exp_ans)
        if self_ok is False:
            return False
        raw_acc = p.get("accepted_answers") or []
        if isinstance(raw_acc, list) and raw_acc and self_ok is True:
            clean_acc = []
            for a in raw_acc:
                a_str = str(a).strip()
                if not a_str:
                    continue
                if normalize_text(a_str) == normalize_text(exp_ans):
                    clean_acc.append(a_str)
                    continue
                eq = _sympy_worker.grade_equiv(a_str, exp_ans)
                if eq is not False:
                    clean_acc.append(a_str)
            p["accepted_answers"] = clean_acc
    return True


async def _run_stage2(
    client: httpx.AsyncClient,
    transcription: str,
    verification_out: str,
    confirmed_error_id: Optional[int] = None,
    recheck_reason: str = "",
    language: str = "en-GB",
    page_image_b64: Optional[str] = None,
) -> str:
    work_text = _truncate_transcription_at(transcription, confirmed_error_id) if confirmed_error_id is not None else transcription
    effective_ver = _filter_verification_for_error(verification_out, confirmed_error_id) if confirmed_error_id is not None else verification_out
    verify_block = (
        f"\n\nAutomated Python/SymPy verification output (AUTHORITATIVE GROUND TRUTH — do NOT override):\n{effective_ver}"
        if effective_ver
        else ""
    )
    lang_note = f"\nLanguage: {_lang_directive(language)}"

    if confirmed_error_id is not None:
        reason_note = f"\nConfirmed finding: {recheck_reason}" if recheck_reason else ""
        grade_msg = (
            f"Student's work up to the FIRST CONFIRMED erroneous line:\n\n{work_text}{verify_block}{reason_note}{lang_note}\n\n"
            f"The first error is ALREADY CONFIRMED on Line [{confirmed_error_id}]. "
            f"Set has_error=true and error_line_ids=[{confirmed_error_id}]. "
            "Write a crisp 1-2 sentence hidden_explanation comparing that line to the previous valid line, "
            "then design 2 short, ATOMIC micro-drills isolating ONLY the exact broken micro-operation between the previous valid line and that erroneous line "
            "(NEVER clone the full main problem from Line [1], NEVER 'prove'/'show that', keep expected_answer short and typeable). "
            "Verify both answers in 'practice_scratchpad' and output ONLY valid JSON."
        )
        think_lvl = "LOW"
    else:
        reason_note = f"\nVisual audit note: {recheck_reason}" if recheck_reason else ""
        grade_msg = (
            f"Literal line-by-line transcription of the student's work:\n\n{work_text}{verify_block}{reason_note}{lang_note}\n\n"
            "Identify the FIRST line with a genuine mathematical, scientific, or code error "
            "(NEVER pick the given problem statement [1], and NEVER flag standard textbook approximations like pi=3.14 or g=9.8/10). "
            "If an error exists, generate 2 short ATOMIC micro-drills isolating ONLY the exact broken micro-step (NEVER clone the full main question from Line [1], NEVER 'prove'/'show that'). Output ONLY the final JSON."
        )
        think_lvl = "LOW"

    s2_images = [page_image_b64] if (page_image_b64 and not verification_out) else None
    content = await _llm_chat(
        client,
        SYSTEM_PROMPT,
        grade_msg,
        images=s2_images,
        max_tokens=3072,
        json_mode=True,
        thinking_level=think_lvl,
        stage_label="NVIDIA NIM Stage 2",
        raise_on_error=True,
        prefer_strong_vl=bool(s2_images),
    )
    parsed = _try_parse_llm_json(content)
    drills_ok = _has_valid_practice_pair(parsed)
    if drills_ok and parsed and (confirmed_error_id is not None or bool(parsed.get("has_error"))):
        drills_ok = await asyncio.to_thread(_validate_drills_with_sympy, parsed)
        if drills_ok:
            content = json.dumps(parsed)
    needs_retry = parsed is None or (
        (confirmed_error_id is not None or bool(parsed.get("has_error"))) and not drills_ok
    )
    if needs_retry:
        print("--> Stage 2 JSON incomplete or unsolvable drill; retrying once...")
        content = await _llm_chat(
            client,
            SYSTEM_PROMPT,
            grade_msg
            + "\nCRITICAL RETRY: Ensure strictly valid JSON with 2 short, COMPUTABLE practice_problems (NO 'prove', 'show that', or trivia/phrase prompts) and concrete non-empty plain-ASCII expected_answer.",
            images=s2_images,
            max_tokens=3072,
            json_mode=True,
            thinking_level="MEDIUM",
            stage_label="NVIDIA NIM Stage 2 retry",
            raise_on_error=True,
            prefer_strong_vl=bool(s2_images),
        )

    if confirmed_error_id is not None:
        content = _enforce_confirmed_error(content, confirmed_error_id, transcription)
    print("--> NVIDIA NIM Stage 2 JSON:\n", content)
    return content


def _make_clean_json(subject: str = "General", topic: str = "General") -> str:
    return json.dumps({
        "has_error": False,
        "error_line_transcription": None,
        "error_line_ids": [],
        "subject": subject or "General",
        "topic": topic or "General",
        "error_tag": None,
        "error_display_name": None,
        "hidden_explanation": None,
        "practice_problems": [],
    })


async def call_cloud_llm(
    raw_b64_image: str,
    orig_img: Optional[Image.Image] = None,
    language: str = "en-GB",
) -> Tuple[str, str, Optional[List[int]]]:
    client = _get_http_client()
    ruler_b64_cache: Dict[str, str] = {}
    located_boxes: Dict[int, Optional[List[int]]] = {}

    async def _get_ruler_b64() -> str:
        if orig_img is None:
            return ""
        if "b64" not in ruler_b64_cache:
            ruler_b64_cache["b64"] = await asyncio.to_thread(_make_ruler_overlay_b64, orig_img)
        return ruler_b64_cache["b64"]

    async def _locate_cached(line_id: int, text_override: str = "") -> Optional[List[int]]:
        if line_id in located_boxes and not text_override:
            return located_boxes[line_id]
        rb64 = await _get_ruler_b64()
        if not rb64:
            return None
        bbox = await _locate_line_bbox(client, rb64, transcription, line_id, text_override)
        located_boxes[line_id] = bbox
        return bbox

    deadline = time.monotonic() + 72.0
    def _has_budget(need_sec: float = 18.0) -> bool:
        return (deadline - time.monotonic()) >= need_sec

    # STAGE 1: Fast Dual-VLM Consensus on 2 overlapping high-res zoomed halves (Top + Bottom)
    # Using ONLY 2 zoomed halves (instead of overview + 3 strips = 4 images) cuts vision tokens ~50%
    # while keeping every single line at ~2x zoom; running both models at LOW thinking finishes in ~6-10s!
    zoom_strips = await asyncio.to_thread(_make_zoomed_page_strips, orig_img)
    s1_images = zoom_strips if zoom_strips else [raw_b64_image]
    s1_prompt_msg = (
        "Image 1 is the HIGH-RES ZOOMED TOP HALF and Image 2 is the HIGH-RES ZOOMED BOTTOM HALF (with slight middle overlap) of the same page. "
        "Read EVERY single line carefully from these zoomed halves (deduplicating overlap) so exponents, array sizes, braces, units, and handwritten theory sentences are 100% accurate. "
        "Transcribe the complete question/heading as id=1 and every distinct step, statement, or code line top-to-bottom verbatim."
        if zoom_strips
        else "Transcribe the complete problem statement as id=1 and every distinct mathematical, scientific, or code step top-to-bottom verbatim."
    )
    print(f"--> Stage 1 Dual-VLM Consensus: {len(s1_images)} flattened {'zoomed half' if zoom_strips else 'full'}(s)...")
    v_primary = NVIDIA_VISION_CASCADE[0]
    v_secondary = NVIDIA_VISION_CASCADE[1] if len(NVIDIA_VISION_CASCADE) > 1 else None

    if v_secondary:
        # Stage 1A (primary, Nemotron-120B) reads the 2 zoomed halves; Stage 1B (secondary peer,
        # Qwen4-35B) reads the single compact flattened overview in parallel so they don't compete
        # for upload bandwidth or double-stall on NIM. Neither duplicates the other's model, and
        # once Stage 1A finishes we wait at most +2.5s for Stage 1B before moving on immediately.
        task_a = asyncio.create_task(
            _llm_chat(
                client,
                STAGE1_TRANSCRIBE_PROMPT,
                s1_prompt_msg,
                images=s1_images,
                max_tokens=3072,
                json_mode=True,
                thinking_level="LOW",
                stage_label="NVIDIA NIM Stage 1A",
                raise_on_error=False,
                preferred_model=v_primary,
                allow_fallback=False,
                timeout_override=26.0,
            )
        )
        task_b = asyncio.create_task(
            _llm_chat(
                client,
                STAGE1_TRANSCRIBE_PROMPT,
                "Transcribe the complete problem statement as id=1 and every distinct mathematical, scientific, or code step top-to-bottom verbatim.",
                images=[raw_b64_image],
                max_tokens=3072,
                json_mode=True,
                thinking_level="LOW",
                stage_label="NVIDIA NIM Stage 1B",
                raise_on_error=False,
                preferred_model=v_secondary,
                allow_fallback=False,
                timeout_override=14.0,
            )
        )
        raw_s1_a = await task_a
        if raw_s1_a:
            try:
                raw_s1_b = await asyncio.wait_for(task_b, timeout=2.5)
            except asyncio.TimeoutError:
                task_b.cancel()
                _MODEL_COOLDOWN_UNTIL[v_secondary] = time.monotonic() + 240.0
                print(f"--> Stage 1B ({v_secondary}) trailed Stage 1A by >2.5s; skipping peer & cooling down 4m.")
                raw_s1_b = ""
        else:
            raw_s1_b = await task_b
        if not raw_s1_a and not raw_s1_b:
            raw_s1_a = await _llm_chat(
                client,
                STAGE1_TRANSCRIBE_PROMPT,
                "Transcribe the complete problem statement as id=1 and every distinct mathematical, scientific, or code step top-to-bottom verbatim.",
                images=[raw_b64_image],
                max_tokens=3072,
                json_mode=True,
                thinking_level="LOW",
                stage_label="NVIDIA NIM Stage 1 fallback",
                raise_on_error=True,
                timeout_override=28.0,
            )
        t_a, lines_a = _parse_stage1_lines(raw_s1_a)
        t_b, lines_b = _parse_stage1_lines(raw_s1_b)
        if lines_a:
            transcription, lines = t_a, lines_a
            hw_profile = _extract_handwriting_profile(raw_s1_a) or _extract_handwriting_profile(raw_s1_b)
        else:
            transcription, lines = t_b, lines_b
            hw_profile = _extract_handwriting_profile(raw_s1_b)
            lines_a, lines_b = lines_b, []
    else:
        raw_s1_a = await _llm_chat(
            client,
            STAGE1_TRANSCRIBE_PROMPT,
            s1_prompt_msg,
            images=s1_images,
            max_tokens=3072,
            json_mode=True,
            thinking_level="LOW",
            stage_label="NVIDIA NIM Stage 1",
            raise_on_error=True,
            timeout_override=26.0,
        )
        transcription, lines = _parse_stage1_lines(raw_s1_a)
        hw_profile = _extract_handwriting_profile(raw_s1_a)
        lines_a, lines_b = lines, []

    complexity = _estimate_complexity(transcription)
    if hw_profile:
        print(f"--> Handwriting profile: {hw_profile}")
    print(f"--> Stage 1 detected {len(lines)} logical lines (complexity={complexity}):\n", transcription)

    # Dual-VLM Disagreement Tie-Breaker (capped at top 1 highest-priority disputed line,
    # e.g. Line [1] or early declaration [2..5], guarded by wall-clock budget)
    disputed_ids = _find_consensus_disagreements(lines_a, lines_b, max_lines=1)
    if disputed_ids and orig_img is not None and _has_budget(30.0):
        print(f"--> Dual-VLM Consensus disagreed on priority line {disputed_ids}; running zoomed tie-breaker...")
        for disp_id in disputed_ids:
            disp_bbox = await _locate_cached(disp_id)
            upd_t, chg = await _zoom_verify_single_line(
                client, orig_img, disp_bbox, transcription, disp_id, handwriting_profile=hw_profile
            )
            if chg:
                transcription = upd_t
                print(f"--> Consensus tie-breaker refined Line [{disp_id}]: {_get_transcription_line(transcription, disp_id)}")

    # STAGE 1.5: Dedicated SymPy verification on the finalized [1]..[N] transcription
    verification_out = await _run_stage15(client, transcription)
    if verification_out:
        print("--> Stage 1.5 Python verification:\n", verification_out)
    else:
        print("--> Stage 1.5: Skipped (conceptual or non-executable)")

    # STAGE 1.75: Ruler-locate + blind Zoom-Verify on the FIRST SymPy MISMATCH
    checked_zoom: Set[int] = set()
    checked_line1_zoom = False
    confirmed_bad_id: Optional[int] = None
    while orig_img is not None and lines and verification_out and len(checked_zoom) < 2 and _has_budget(22.0):
        bad_id = _find_first_mismatch_line(verification_out)
        if bad_id is None or bad_id in checked_zoom:
            break
        checked_zoom.add(bad_id)

        bad_bbox = await _locate_cached(bad_id)
        updated, changed = await _zoom_verify_single_line(client, orig_img, bad_bbox, transcription, bad_id, handwriting_profile=hw_profile)
        if not changed:
            if bad_id == 2 and not checked_line1_zoom:
                checked_line1_zoom = True
                bbox1 = await _locate_cached(1)
                upd1, chg1 = await _zoom_verify_single_line(client, orig_img, bbox1, transcription, 1, handwriting_profile=hw_profile)
                if chg1:
                    ver1 = await _run_stage15(client, upd1)
                    if ver1:
                        transcription, verification_out = upd1, ver1
                        print("--> Zoom fixed Line [1]; re-verified:\n", verification_out)
                        checked_zoom.discard(bad_id)
                        continue
            print(f"--> Zoom confirmed Line [{bad_id}] error; early-exiting.")
            confirmed_bad_id = bad_id
            break

        new_ver = await _run_stage15(client, updated)
        if new_ver and _line_is_match(new_ver, bad_id):
            transcription = updated
            verification_out = _merge_verification_after_edit(verification_out, new_ver, bad_id)
            print(f"--> Zoom fixed misread on Line [{bad_id}] -> MATCH!")
        else:
            # Line bad_id STILL fails after Zoom-Verify -> confirmed error on bad_id!
            # NEVER overwrite earlier MATCH lines (< bad_id) or jump backwards.
            if new_ver and (_find_first_mismatch_line(new_ver) or bad_id) >= bad_id:
                transcription = updated
                verification_out = _merge_verification_after_edit(verification_out, new_ver, bad_id)
            confirmed_bad_id = bad_id
            print(f"--> Confirmed error on Line [{confirmed_bad_id}]; early-exiting.")
            break

    if confirmed_bad_id is None:
        remaining_bad = _find_first_mismatch_line(verification_out)
        if remaining_bad is not None and (remaining_bad in checked_zoom or orig_img is None or not lines):
            confirmed_bad_id = remaining_bad

    async def _finish_confirmed_error(err_id: int, reason: str = "") -> Tuple[str, str, Optional[List[int]]]:
        if err_id in located_boxes and located_boxes[err_id] is not None:
            content = await _run_stage2(
                client, transcription, verification_out, confirmed_error_id=err_id, recheck_reason=reason, language=language
            )
            final_bbox = located_boxes[err_id]
        else:
            content, final_bbox = await asyncio.gather(
                _run_stage2(
                    client, transcription, verification_out, confirmed_error_id=err_id, recheck_reason=reason, language=language
                ),
                _locate_cached(err_id),
            )
        return content, (_filter_verification_for_error(verification_out, err_id) or verification_out), final_bbox

    # EARLY EXIT: Error proven by SymPy + ruler-guided blind Zoom-Verify
    if confirmed_bad_id is not None:
        return await _finish_confirmed_error(confirmed_bad_id)

    # RECHECK R1: Cover any missing/skipped step lines before declaring clean
    if verification_out and not _all_step_lines_matched(transcription, verification_out):
        missing_ids = _missing_step_lines(transcription, verification_out)
        if missing_ids:
            r1_ver = await _run_stage15(
                client,
                transcription,
                extra_instruction=f"Cover ALL computational step lines including {missing_ids} and the final answer.",
            )
            if r1_ver:
                verification_out = r1_ver
                r1_bad = _find_first_mismatch_line(verification_out)
                if r1_bad is not None:
                    r1_bbox = await _locate_cached(r1_bad)
                    updated, changed = await _zoom_verify_single_line(client, orig_img, r1_bbox, transcription, r1_bad, handwriting_profile=hw_profile)
                    if changed:
                        r1_re = await _run_stage15(client, updated)
                        if r1_re:
                            transcription, verification_out = updated, r1_re
                    final_bad = _find_first_mismatch_line(verification_out)
                    if final_bad is not None:
                        return await _finish_confirmed_error(final_bad)

    # PARALLEL ZERO-ERROR RECHECK (R2a Visual + R2b Adversarial Logic concurrently)
    async def _confirm_zero_error(default_subject: str = "General", default_topic: str = "General") -> Tuple[str, str, Optional[List[int]]]:
        nonlocal transcription, verification_out
        if not _has_budget(14.0):
            return _make_clean_json(default_subject, default_topic), (verification_out or "Verified clean"), None
        run_r2b = _needs_logic_recheck(transcription, verification_out) and _has_budget(22.0)
        if run_r2b:
            r2a, r2b = await asyncio.gather(
                _run_visual_recheck(client, raw_b64_image, transcription, verification_out),
                _run_logic_recheck(client, transcription, verification_out),
            )
        else:
            r2a = await _run_visual_recheck(client, raw_b64_image, transcription, verification_out)
            r2b = None

        subj = (r2a or {}).get("subject") or (r2b or {}).get("subject") or default_subject
        top = (r2a or {}).get("topic") or (r2b or {}).get("topic") or default_topic

        if r2a and not r2a.get("confirmed_clean", True):
            ocr_id = _first_line_id(r2a.get("ocr_autocorrected_line_id"))
            logic_id = _first_line_id(r2a.get("logical_error_line_id"))
            reason = str(r2a.get("reason") or "")
            if ocr_id is not None:
                ocr_bbox = await _locate_cached(ocr_id)
                updated, changed = await _zoom_verify_single_line(client, orig_img, ocr_bbox, transcription, ocr_id, handwriting_profile=hw_profile)
                if changed:
                    transcription = updated
                    new_ver = await _run_stage15(client, transcription)
                    if new_ver:
                        verification_out = new_ver
                        new_bad = _find_first_mismatch_line(verification_out)
                        if new_bad is not None:
                            return await _finish_confirmed_error(new_bad, reason=reason)
            if logic_id is not None:
                return await _finish_confirmed_error(logic_id, reason=reason)

        if r2b and not r2b.get("confirmed_clean", True):
            err_id = _first_line_id(r2b.get("error_line_id"))
            reason = str(r2b.get("reason") or "")
            if err_id is not None:
                return await _finish_confirmed_error(err_id, reason=reason)

        audit_tag = (
            "Recheck Audit: CONFIRMED CLEAN (visual + symbolic + logical audit passed)"
            if run_r2b
            else "Recheck Audit: CONFIRMED CLEAN (visual + full symbolic verification passed)"
        )
        return _make_clean_json(subj, top), (f"{verification_out}\n{audit_tag}".strip() if verification_out else audit_tag), None

    if _all_step_lines_matched(transcription, verification_out):
        return await _confirm_zero_error()

    s2_img = None  # Keep Stage 2 fast (~4-6s); Claim Audit visually verifies against zoomed ink crop
    content = await _run_stage2(
        client, transcription, verification_out, language=language, page_image_b64=s2_img
    )
    parsed = _try_parse_llm_json(content)

    # Hard Guardrail 1: Reject pure spelling/grammar/isolated-punctuation nitpicks on non-SymPy sheets
    # and force Stage 2 to inspect the FULL sheet for genuine theory/missing-point or code logic bugs!
    if parsed and parsed.get("has_error") and not _find_first_mismatch_line(verification_out) and _is_trivial_surface_nitpick(parsed) and _has_budget(18.0):
        nitpick_ids = [int(n) for item in (parsed.get("error_line_ids") or []) for n in re.findall(r"\d+", str(item)) if int(n) >= 2]
        nit_id = nitpick_ids[0] if nitpick_ids else 2
        print(f"--> Rejected trivial surface/punctuation/spelling nitpick on Line [{nit_id}] ({parsed.get('error_tag')}); re-grading for real theory/logic bugs...")
        content = await _run_stage2(
            client,
            transcription,
            verification_out,
            recheck_reason=(
                f"REJECTED SURFACE NITPICK on Line [{nit_id}] ({parsed.get('error_display_name')}): "
                "Do NOT flag spelling errors, grammar typos, or isolated missing single-character braces/semicolons/dots. "
                "Re-examine ALL remaining lines for a GENUINE scientific theory error, missing mandatory conceptual point, "
                "or real code logic/control-flow/runtime bug (such as an unbraced multi-statement else/if block where later statements "
                "execute unconditionally, wrong array/overflow bounds, or off-by-one loop bounds like `<` vs `<=`). "
                "If none exists, return has_error=false."
            ),
            language=language,
            page_image_b64=s2_img,
        )
        parsed = _try_parse_llm_json(content)

    # Hard Guardrail 2: Visual Claim Audit on non-SymPy errors (checks zoomed context crop against ink)
    if parsed and parsed.get("has_error") and not _find_first_mismatch_line(verification_out) and _has_budget(18.0):
        raw_ids = parsed.get("error_line_ids") or []
        id_list = raw_ids if isinstance(raw_ids, list) else [raw_ids]
        int_ids = [int(n) for item in id_list for n in re.findall(r"\d+", str(item)) if int(n) >= 2]
        claimed_id = int_ids[0] if int_ids else (lines[-1]["id"] if lines else 2)
        claimed_expl = str(parsed.get("hidden_explanation") or parsed.get("error_display_name") or "")
        claimed_txt = str(parsed.get("error_line_transcription") or "")
        claimed_bbox = await _locate_cached(claimed_id, text_override=claimed_txt)
        audit = await _verify_claimed_error_visually(
            client, raw_b64_image, transcription, claimed_id, claimed_expl,
            orig_img=orig_img, target_bbox=claimed_bbox, handwriting_profile=hw_profile,
        )
        if audit and not audit.get("error_confirmed", True):
            corrected_t, changed = _apply_ocr_corrections(transcription, audit.get("ocr_corrections") or [])
            refute_reason = str(audit.get("reason") or f"Visual audit confirmed Line [{claimed_id}] has no substantive error.")
            if changed:
                transcription = corrected_t
                print("--> Claim Audit fixed OCR misread; re-grading corrected transcript:\n", transcription)
            content = await _run_stage2(
                client,
                transcription,
                verification_out,
                recheck_reason=f"Visual audit CONFIRMED Line [{claimed_id}] is NOT a valid error ({refute_reason}). Check remaining lines for genuine conceptual/theory/missing-point or code logic bugs, or return has_error=false.",
                language=language,
                page_image_b64=s2_img,
            )
            parsed = _try_parse_llm_json(content)

    if parsed and parsed.get("has_error"):
        raw_ids = parsed.get("error_line_ids") or []
        id_list = raw_ids if isinstance(raw_ids, list) else [raw_ids]
        int_ids = [int(n) for item in id_list for n in re.findall(r"\d+", str(item)) if int(n) >= 2]
        target_id = int_ids[0] if int_ids else (lines[-1]["id"] if lines else 2)
        target_txt = str(parsed.get("error_line_transcription") or "")
        final_bbox = await _locate_cached(target_id, text_override=target_txt)
        return content, verification_out, final_bbox

    return await _confirm_zero_error(
        default_subject=(parsed or {}).get("subject") or "General",
        default_topic=(parsed or {}).get("topic") or "General",
    )


def normalize_text(val: str) -> str:
    return _RE_WS.sub("", val.strip().lower())


def try_sympy_check(user_ans: str, expected_ans: str) -> Optional[bool]:
    return _sympy_worker.grade_equiv(user_ans, expected_ans)


def _clean_prose_answer(val: str) -> str:
    s = re.sub(r"[^a-z\s]", " ", val.strip().lower())
    words = [w for w in s.split() if w not in {"a", "an", "the", "of", "to", "in", "at", "is", "are"}]
    return " ".join(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w for w in words)


def _fuzzy_theory_match(user_ans: str, expected_ans: str) -> bool:
    """Spelling-tolerant grader strictly for pure alphabetic theory/concept answers (length >= 5,
    no digits or math/code operators), so minor student typos never fail a concept drill."""
    if re.search(r"[0-9=<>+*/^|()\[\]{}]", user_ans) or re.search(r"[0-9=<>+*/^|()\[\]{}]", expected_ans):
        return False
    u_clean, e_clean = _clean_prose_answer(user_ans), _clean_prose_answer(expected_ans)
    if not u_clean or not e_clean:
        return False
    if u_clean == e_clean:
        return True
    if len(e_clean) >= 5 and len(u_clean) >= 4:
        return difflib.SequenceMatcher(None, u_clean, e_clean).ratio() >= 0.82
    return False


def grade_single_answer(problem: dict, user_ans: str) -> Tuple[bool, str]:
    if not user_ans.strip():
        return False, "Enter an answer before checking."
    norm_user = normalize_text(user_ans)
    for expected in [problem["expected_answer"]] + problem.get("accepted_answers", []):
        if expected and (
            norm_user == normalize_text(expected)
            or _fuzzy_theory_match(user_ans, expected)
            or try_sympy_check(user_ans, expected) is True
        ):
            return True, ""
    return False, problem.get("hint", "Check your calculation and try again.")


def _grade_pair(row_dict: dict, problems: list, answer_1: str, answer_2: str):
    q1_ok, q1_hint = grade_single_answer(problems[0], answer_1)
    q2_ok, q2_hint = grade_single_answer(problems[1], answer_2)
    q1_attempts = row_dict.get("q1_attempts", 0) + (0 if row_dict.get("q1_solved") else 1)
    q2_attempts = row_dict.get("q2_attempts", 0) + (0 if row_dict.get("q2_solved") else 1)
    return q1_ok, q1_hint, q2_ok, q2_hint, q1_attempts, q2_attempts


def _replace_call(text: str, func_name: str, fmt) -> str:
    pattern = re.compile(rf"\b{func_name}\s*\(")
    while True:
        m = pattern.search(text)
        if not m:
            break
        start, i, depth = m.start(), m.end(), 1
        while i < len(text) and depth > 0:
            depth += 1 if text[i] == "(" else (-1 if text[i] == ")" else 0)
            i += 1
        if depth != 0:
            break
        text = text[:start] + fmt(text[m.end():i - 1]) + text[i:]
    return text


_UNICODE_TO_LATEX = {
    "θ": r"\theta ", "φ": r"\phi ", "ϕ": r"\varphi ", "α": r"\alpha ", "β": r"\beta ",
    "γ": r"\gamma ", "δ": r"\delta ", "ε": r"\epsilon ", "λ": r"\lambda ", "μ": r"\mu ",
    "π": r"\pi ", "ρ": r"\rho ", "σ": r"\sigma ", "τ": r"\tau ", "ω": r"\omega ",
    "Δ": r"\Delta ", "Θ": r"\Theta ", "Λ": r"\Lambda ", "Π": r"\Pi ", "Σ": r"\Sigma ",
    "Φ": r"\Phi ", "Ψ": r"\Psi ", "Ω": r"\Omega ", "∞": r"\infty ", "±": r"\pm ",
    "≤": r"\le ", "≥": r"\ge ", "≠": r"\neq ", "≈": r"\approx ", "×": r"\times ",
    "÷": r"\div ", "·": r"\cdot ", "°": r"^{\circ}", "²": "^2", "³": "^3", "−": "-",
}
_RE_LATEX_GREEK_WORDS = re.compile(
    r"(?<!\\)\b(alpha|beta|gamma|delta|epsilon|varepsilon|zeta|theta|vartheta|kappa|lambda|mu|pi|rho|sigma|tau|phi|varphi|psi|omega|Gamma|Delta|Theta|Lambda|Pi|Sigma|Phi|Psi|Omega)\b"
)
_RE_LATEX_STD_FUNCS = re.compile(
    r"(?<!\\)\b(sin|cos|tan|cot|sec|csc|sinh|cosh|tanh|ln|log|lim|exp)\b"
)
_RE_PROSE_GREEK_EXPR = re.compile(
    r"\b(sin|cos|tan|cot|sec|csc|ln|log)\s*\(\s*([^()]{1,24})\s*\)|"
    r"\b(alpha|beta|gamma|delta|epsilon|theta|lambda|omega|sigma|tau|rho|phi|psi|Delta|Theta|Lambda|Sigma|Phi|Omega)\b"
)
_RE_PROSE_BARE_LATEX_CMD = re.compile(
    r"(\\(?:alpha|beta|gamma|delta|epsilon|theta|lambda|mu|pi|rho|sigma|tau|phi|psi|omega|Delta|Theta|Lambda|Pi|Sigma|Phi|Psi|Omega|infty|pm|le|ge|neq|approx|times|cdot)\b)"
)
_RE_LATEX_TEXT_SPLIT = re.compile(r"(\\text\{[^{}]*\})")


def _normalize_latex_segment(expr: str) -> str:
    s = _RE_WS.sub(" ", expr.replace("\\\\", "\\")).strip()
    for ch, rep in _UNICODE_TO_LATEX.items():
        if ch in s:
            s = s.replace(ch, rep)
    s = s.replace("**", "^").replace("<=", r" \le ").replace(">=", r" \ge ").replace("!=", r" \neq ").replace("+/-", r" \pm ").replace("+-", r" \pm ")
    s = _replace_call(_replace_call(s, "sqrt", lambda inner: f"\\sqrt{{{inner}}}"), "Abs", lambda inner: f"\\left|{inner}\\right|")
    chunks = _RE_LATEX_TEXT_SPLIT.split(s)
    for ci, ch_txt in enumerate(chunks):
        if ch_txt.startswith("\\text{"):
            continue
        c = ch_txt
        for pat, rep in (
            (r"\b(?:asin|arcsin)\b", r"\\sin^{-1}"), (r"\b(?:acos|arccos)\b", r"\\cos^{-1}"),
            (r"\b(?:atan|arctan)\b", r"\\tan^{-1}"), (r"\b(?:acot|arccot)\b", r"\\cot^{-1}"),
            (r"\b(?:asec|arcsec)\b", r"\\sec^{-1}"), (r"\b(?:acsc|arccsc)\b", r"\\csc^{-1}"),
        ):
            c = re.sub(pat, rep, c)
        c = _RE_LATEX_GREEK_WORDS.sub(r"\\\1", c)
        c = _RE_LATEX_STD_FUNCS.sub(r"\\\1", c)
        c = re.sub(r"(?<=\d)\s*\*\s*(?=\d)", r" \\times ", c)
        c = re.sub(r"(?<=\d)\s*\*\s*(?=[a-zA-Z\\(])", "", c)
        c = re.sub(r"(?<=[a-zA-Z\)])\s*\*\s*(?=[a-zA-Z\\(])", r" \\cdot ", c)
        chunks[ci] = c
    s = "".join(chunks)
    return _RE_WS.sub(" ", re.sub(r"-\s*-\s*", "+ ", re.sub(r"\+\s*-\s*", "- ", s))).strip()


def _polish_prose_math_terms(segment: str) -> str:
    parts = re.split(r"(\$[^$]+?\$)", segment)
    for idx, p in enumerate(parts):
        if p.startswith("$") and p.endswith("$"):
            continue
        p = _RE_PROSE_ARC_FUNC.sub(lambda m: f"$\\{m.group(1).lower()}^{{-1}}$", p)
        p = _RE_PROSE_BARE_LATEX_CMD.sub(r"$\1$", p)

        def _repl_prose_math(m: re.Match) -> str:
            if m.group(1):
                fn = m.group(1)
                arg = _normalize_latex_segment(m.group(2))
                return f"$\\{fn}({arg})$"
            g = m.group(3)
            start, end = m.span()
            if (start > 0 and p[start - 1] == "-") or (end < len(p) and p[end] == "-"):
                return g
            return f"$\\{g}$"

        sub_parts = re.split(r"(\$[^$]+?\$)", p)
        for si, sp_txt in enumerate(sub_parts):
            if not (sp_txt.startswith("$") and sp_txt.endswith("$")):
                sub_parts[si] = _RE_PROSE_GREEK_EXPR.sub(_repl_prose_math, sp_txt)
        parts[idx] = "".join(sub_parts)
    return "".join(parts)


_MATH_IDENT_WORDS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan", "acot", "asec", "acsc",
    "arcsin", "arccos", "arctan", "arccot", "arcsec", "arccsc", "sinh", "cosh", "tanh",
    "ln", "log", "exp", "lim", "sqrt", "abs", "pi", "inf", "infty", "mod", "max", "min",
    "dx", "dy", "dz", "dt", "du", "dv", "dr", "ds", "dtheta", "dphi",
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta",
    "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "rho", "sigma", "tau",
    "phi", "varphi", "chi", "psi", "omega",
    "wb", "hz", "pa", "mol", "kg", "km", "cm", "mm", "ms", "kj", "ml",
}
_RE_LATEX_CMD = re.compile(r"\\[a-zA-Z]+")
_RE_PROSE_WORD_2PLUS = re.compile(r"\b[a-zA-Z]{2,}\b")

# Matches standalone inline math formulas inside English prose (including implicit multiplication
# like `24x(3x^2 + 1)^3` or `4(3x^2 + 1)^3 * 3x`) without ever swallowing English words.
_MATH_CMD = r"\\(?!times\b|cdot\b)[a-zA-Z]+(?:\{[^{}]*\})*"
_MATH_POW = r"(?:\s*(?:\^|\*\*)\s*(?:\{[^{}]+\}|\([^()]+\)|[+-]?\d+|[a-zA-Z]))*"
_MATH_FACTOR = rf"(?:(?:\d+(?:\.\d+)?\s*)?(?:[a-zA-Z]\b|\([^()]+\)|{_MATH_CMD})|\d+(?:\.\d+)?){_MATH_POW}"
_MATH_TERM = rf"(?:{_MATH_FACTOR})(?:\s*(?:\([^()]+\){_MATH_POW}|{_MATH_CMD}{_MATH_POW}))*"
_RE_INLINE_MATH_CHUNK = re.compile(
    rf"(?<![a-zA-Z])"
    rf"(?:[+-]\s*)?"
    rf"{_MATH_TERM}"
    rf"(?:\s*(?:[+\-*/×·=]|\\times|\\cdot)\s*{_MATH_TERM})*"
)


def _is_pure_math_expr(text: str) -> bool:
    """Return True ONLY if `text` is a standalone math expression with NO English prose words."""
    stripped = _RE_LATEX_TEXT_SPLIT.sub("", text)
    stripped = _RE_LATEX_CMD.sub("", stripped)
    for w in _RE_PROSE_WORD_2PLUS.findall(stripped):
        if w.lower() not in _MATH_IDENT_WORDS:
            return False
    return bool(stripped.strip())


def _contains_prose_inside_math(expr: str) -> bool:
    """Detect when a model accidentally wrapped an English prose sentence inside `$...$`."""
    stripped = _RE_LATEX_TEXT_SPLIT.sub("", expr)
    stripped = _RE_LATEX_CMD.sub(" ", stripped)
    prose_words = [w for w in _RE_PROSE_WORD_2PLUS.findall(stripped) if w.lower() not in _MATH_IDENT_WORDS]
    return len(prose_words) >= 2


def _wrap_inline_math_in_prose(text: str) -> str:
    """Surgically wrap unwrapped math formulas (e.g. `4(3x^2 + 1)^3 * 3x`, `3x^2 + 1`, `24x(3x^2 + 1)^3`)
    inside English prose in `$...$` while preserving every English word and space."""
    parts = re.split(r"(\$[^$]+?\$)", text)
    for idx, p in enumerate(parts):
        if p.startswith("$") and p.endswith("$"):
            continue

        def _repl_chunk(m: re.Match) -> str:
            raw = m.group(0)
            lead_ws = raw[: len(raw) - len(raw.lstrip())]
            trail_ws = raw[len(raw.rstrip()) :]
            core = raw.strip()
            if not re.search(r"[\^*×·\\]|\d+[a-zA-Z]|\([^()]*[\^+\-*/][^()]*\)", core):
                return raw
            if not _is_pure_math_expr(core):
                return raw
            return f"{lead_ws}${_normalize_latex_segment(core)}${trail_ws}"

        parts[idx] = _RE_INLINE_MATH_CHUNK.sub(_repl_chunk, p)
    return "".join(parts)


def format_readable_math(text: str) -> str:
    if not text:
        return ""
    cleaned = _RE_LEADING_DELIM.sub(r"\1 ", _RE_WS.sub(" ", text).strip())
    out = []
    for part in _RE_CODE_SPLIT.split(cleaned):
        if part.startswith("`"):
            out.append(part)
            continue
        seg = _RE_DOUBLE_DOLLAR.sub(
            r"$\1$",
            _RE_BLOCK_BRACKET_TEX.sub(
                r"$\1$",
                _RE_INLINE_PAREN_TEX.sub(r"$\1$", part),
            ),
        )
        # Unwrap any `$...$` span where the LLM mistakenly put English prose inside math mode
        if "$" in seg:
            seg = _RE_SINGLE_DOLLAR.sub(
                lambda m: m.group(1) if _contains_prose_inside_math(m.group(1)) else m.group(0),
                seg,
            )
        if "$" not in seg:
            prefix_m = _RE_PROMPT_PREFIX.match(seg)
            if (
                prefix_m
                and _is_pure_math_expr(prefix_m.group(2).rstrip("."))
                and (_RE_MATH_SIGNAL.search(prefix_m.group(2)) or "/" in prefix_m.group(2))
            ):
                trail = "." if seg.endswith(".") else ""
                out.append(f"{prefix_m.group(1)} ${_normalize_latex_segment(prefix_m.group(2).rstrip('.'))}${trail}")
                continue
            if _is_pure_math_expr(seg) and _RE_MATH_SIGNAL.search(seg):
                out.append(f"${_normalize_latex_segment(seg)}$")
                continue
        seg = _wrap_inline_math_in_prose(seg)
        seg = _polish_prose_math_terms(seg)
        if "$" in seg:
            out.append(_RE_SINGLE_DOLLAR.sub(lambda m: f"${_normalize_latex_segment(m.group(1))}$", seg))
        else:
            out.append(seg)
    return "".join(out)


def _fallback_solvable_drill(subject: str, idx: int) -> dict:
    subj = (subject or "Mathematics").lower()
    if "physics" in subj:
        return (
            {
                "id": 1,
                "question": "A particle has velocity $v = 3t^2$ m/s. Find acceleration at $t = 2$ s.",
                "answer_format_hint": "number",
                "hint": "Differentiate $v(t)$ with respect to $t$, then substitute $t = 2$.",
                "expected_answer": "12",
                "accepted_answers": ["12 m/s^2", "12m/s^2"],
            }
            if idx == 0
            else {
                "id": 2,
                "question": "Find kinetic energy of a $4$ kg body moving at $3$ m/s.",
                "answer_format_hint": "number",
                "hint": "Use $K = \\frac{1}{2}mv^2$.",
                "expected_answer": "18",
                "accepted_answers": ["18 J", "18J"],
            }
        )
    if "chemistry" in subj:
        return (
            {
                "id": 1,
                "question": "Find the molar mass of $\\text{H}_2\\text{O}$ in g/mol.",
                "answer_format_hint": "number",
                "hint": "Add $2 \\times 1$ for hydrogen and $16$ for oxygen.",
                "expected_answer": "18",
                "accepted_answers": ["18 g/mol", "18.015"],
            }
            if idx == 0
            else {
                "id": 2,
                "question": "How many moles are in $44$ g of $\\text{CO}_2$ (molar mass $44$ g/mol)?",
                "answer_format_hint": "number",
                "hint": "Divide mass by molar mass.",
                "expected_answer": "1",
                "accepted_answers": ["1 mol"],
            }
        )
    if "computer" in subj:
        return (
            {
                "id": 1,
                "question": "What is the output of `x = 3; x += 4 * 2; print(x)`?",
                "answer_format_hint": "integer",
                "hint": "Multiply $4 \\times 2$ first, then add $3$.",
                "expected_answer": "11",
                "accepted_answers": [],
            }
            if idx == 0
            else {
                "id": 2,
                "question": "How many iterations does `for i in range(2, 6):` run?",
                "answer_format_hint": "integer",
                "hint": "Count integers from $2$ up to $5$ inclusive.",
                "expected_answer": "4",
                "accepted_answers": [],
            }
        )
    return (
        {
            "id": 1,
            "question": "Differentiate $y = (x^2 + 3)^4$ with respect to $x$.",
            "answer_format_hint": "simplified expression",
            "hint": "Apply the power rule first, then multiply by the derivative of $x^2 + 3$.",
            "expected_answer": "8*x*(x^2 + 3)^3",
            "accepted_answers": ["8x(x^2+3)^3", "8x(x^2 + 3)^3"],
        }
        if idx == 0
        else {
            "id": 2,
            "question": "Differentiate $y = (2x - 1)^5$ with respect to $x$.",
            "answer_format_hint": "simplified expression",
            "hint": "Bring down $5$, lower the exponent to $4$, and multiply by $2$.",
            "expected_answer": "10*(2x - 1)^4",
            "accepted_answers": ["10(2x-1)^4", "10(2x - 1)^4"],
        }
    )


def _sanitize_practice_problems(raw_problems, subject: str = "Mathematics") -> list:
    if not isinstance(raw_problems, list):
        return [_fallback_solvable_drill(subject, 0), _fallback_solvable_drill(subject, 1)]
    out = []
    for i, p in enumerate(raw_problems[:2]):
        if not _is_solvable_problem(p):
            out.append(_fallback_solvable_drill(subject, i))
            continue
        out.append({
            "id": p.get("id", i + 1),
            "question": format_readable_math(str(p.get("question") or "").strip()),
            "answer_format_hint": format_readable_math(str(p.get("answer_format_hint") or "expression").strip()),
            "hint": format_readable_math(str(p.get("hint") or "Double-check your steps and try again.").strip()),
            "expected_answer": str(p.get("expected_answer") or "").strip(),
            "accepted_answers": [str(a).strip() for a in (p.get("accepted_answers") or []) if str(a).strip()],
        })
    while len(out) < 2:
        out.append(_fallback_solvable_drill(subject, len(out)))
    return out


def _token_similarity(a: str, b: str) -> float:
    ta = {tok for tok in _RE_NON_ALNUM.sub(" ", _RE_MISTAKE_NOISE.sub(" ", str(a or "").lower())).split() if tok}
    tb = {tok for tok in _RE_NON_ALNUM.sub(" ", _RE_MISTAKE_NOISE.sub(" ", str(b or "").lower())).split() if tok}
    return (len(ta & tb) / len(ta | tb)) if (ta and tb) else 0.0


def _is_duplicate_mistake(conn, error_tag: str, error_line: str, explanation: str, exclude_id: Optional[str] = None, only_unlocked: bool = False) -> bool:
    if not error_tag:
        return False
    cols = _TABLE_COLS.get("check_sessions", set())
    line_col = "error_line_transcription" if "error_line_transcription" in cols else "''"
    sql = f"SELECT id, {line_col} AS error_line_transcription, hidden_explanation FROM check_sessions WHERE has_error = 1 AND error_tag = ?"
    params = [error_tag]
    if only_unlocked:
        sql += " AND unlocked = 1"
    if exclude_id:
        sql += " AND id != ?"
        params.append(exclude_id)
    for row in conn.execute(sql, tuple(params)).fetchall():
        if (error_line and row["error_line_transcription"] and _token_similarity(error_line, row["error_line_transcription"]) >= 0.65) or (
            explanation and row["hidden_explanation"] and _token_similarity(explanation, row["hidden_explanation"]) >= 0.65
        ):
            return True
    return False


def _decode_image_bytes(raw_bytes: bytes, orig_filename: str = "") -> Image.Image:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Invalid image upload: file is empty (0 bytes).")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB).")
    if raw_bytes.lstrip()[:20].lower().startswith((b"<!doctype", b"<html", b"{")):
        raise HTTPException(status_code=400, detail="Invalid image upload: received HTML/JSON instead of an image file.")
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        try:
            img.draft("RGB", (MAX_FULL_IMAGE_DIM, MAX_FULL_IMAGE_DIM))
        except Exception:
            pass
        img.load()
        try:
            img = ImageOps.exif_transpose(img)
        except Exception:
            pass
        rgb = img.convert("RGB")
        if rgb is not img:
            img.close()
        if max(rgb.size) > MAX_FULL_IMAGE_DIM:
            rgb.thumbnail((MAX_FULL_IMAGE_DIM, MAX_FULL_IMAGE_DIM), _RESAMPLE_LANCZOS)
        return rgb
    except HTTPException:
        raise
    except Exception as pil_err:
        raise HTTPException(status_code=400, detail=f"Invalid image upload: {pil_err} (name={orig_filename!r})")


def _prepare_upload(raw_bytes: bytes, session_id: str, orig_filename: str = "", encode_ai: bool = True):
    img = _decode_image_bytes(raw_bytes, orig_filename)
    filename = f"{session_id}.jpg"
    img_path = UPLOAD_DIR / filename
    img.save(img_path, format="JPEG", quality=85, optimize=True)
    _prune_old_uploads()
    if not encode_ai:
        img.close()
        return None, filename, ""

    # Compact 1024px AI image cuts vision prefill time ~27% while keeping full-res img for Zoom-Verify crops
    ai_img = img.copy()
    if max(ai_img.size) > MAX_AI_IMAGE_DIM:
        ai_img.thumbnail((MAX_AI_IMAGE_DIM, MAX_AI_IMAGE_DIM), _RESAMPLE_LANCZOS)
    enh_ai = _enhance_handwriting_for_ai(ai_img); ai_img.close(); ai_img = enh_ai
    try:
        ai_buf = io.BytesIO()
        ai_img.save(ai_buf, format="JPEG", quality=82)
        b64 = base64.b64encode(ai_buf.getvalue()).decode("utf-8")
    finally:
        ai_img.close()
    return img, filename, b64


@lru_cache(maxsize=1)
def _generate_fallback_sample_jpeg() -> bytes:
    w, h = 1120, 740
    img = Image.new("RGB", (w, h), (250, 249, 245))
    draw = ImageDraw.Draw(img)
    for y in range(70, h, 56):
        draw.line([(0, y), (w, y)], fill=(224, 232, 244), width=2)
    draw.line([(96, 0), (96, h)], fill=(242, 198, 204), width=2)
    try:
        font = ImageFont.load_default(size=42)
    except TypeError:
        font = ImageFont.load_default()
    y_pos = 125
    for line in (
        "y = (3x^2 + 1)^4",
        "dy/dx = 4(3x^2 + 1)^3 * d/dx(3x^2 + 1)",
        "dy/dx = 4(3x^2 + 1)^3 * (3x)",
        "dy/dx = 12x(3x^2 + 1)^3",
    ):
        draw.text((130, y_pos), line, fill=(28, 36, 56), font=font)
        y_pos += 135
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    img.close()
    return buf.getvalue()


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "provider": "nvidia-nim",
        "vision_cascade": NVIDIA_VISION_CASCADE,
        "text_cascade": NVIDIA_TEXT_CASCADE,
        "api_key_configured": bool(NVIDIA_API_KEY or os.getenv("NVIDIA_API_KEY", "").strip()),
        "sympy_warm": _sympy_worker.is_warm(),
        "ram_mode": "render-512mb-ruler-vision",
    }


@app.get("/api/sample")
def get_sample_sheet():
    for candidate in ("sample.jpeg", "sample.jpg", "sample.png", "test2.jpeg"):
        p = BASE_DIR / candidate
        if p.exists():
            return Response(content=p.read_bytes(), media_type="image/png" if p.suffix == ".png" else "image/jpeg")
    return Response(content=_generate_fallback_sample_jpeg(), media_type="image/jpeg")


@app.post("/api/check")
async def check_work(file: UploadFile = File(...), language: str = Form("en-GB"), force: bool = Form(False)):
    try:
        await asyncio.wait_for(_CHECK_LOCK.acquire(), timeout=20.0)
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=503,
            detail="Another sheet is currently being checked. Please try again in a few seconds.",
        )

    session_id = str(uuid.uuid4())
    img: Optional[Image.Image] = None
    t_req = time.monotonic()
    try:
        raw_bytes = await file.read()
        cache_key = (PIPELINE_VERSION, hashlib.sha256(raw_bytes).hexdigest(), language)
        cached = None if force else _cache_get(cache_key)

        if cached is not None:
            _, filename, _ = await asyncio.to_thread(_prepare_upload, raw_bytes, session_id, file.filename or "", False)
            del raw_bytes
            error_bbox, raw_text, verification_out = cached
            print("--> Cache HIT! Returned instant verified result.")
        else:
            img, filename, b64 = await asyncio.to_thread(_prepare_upload, raw_bytes, session_id, file.filename or "", True)
            del raw_bytes
            raw_text, verification_out, error_bbox = await asyncio.wait_for(
                call_cloud_llm(b64, orig_img=img, language=language),
                timeout=120.0,
            )
            if _try_parse_llm_json(raw_text) is not None:
                _cache_put(cache_key, (error_bbox, raw_text, verification_out))
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="Verification timed out. Please retry with a clearer or smaller photo.",
        )
    finally:
        if img is not None:
            img.close()
        gc.collect()
        _CHECK_LOCK.release()

    result = parse_llm_json(raw_text)
    has_error = bool(result.get("has_error", False))
    final_bbox = error_bbox if has_error else None
    print(
        f"--> DONE in {time.monotonic() - t_req:.2f}s | has_error={has_error} "
        f"| error_line_ids={result.get('error_line_ids')} | bbox={final_bbox}"
    )
    practice_problems = (
        _sanitize_practice_problems(result.get("practice_problems"), result.get("subject") or "Mathematics")
        if has_error
        else []
    )
    explanation = result.get("hidden_explanation") or result.get("mistake_explanation") or ""
    error_tag = result.get("error_tag") or ""
    error_line = result.get("error_line_transcription") or ""

    now = _utc_now_iso()
    cols, m_cols = _TABLE_COLS.get("check_sessions", set()), _TABLE_COLS.get("skill_mastery", set())
    with get_conn() as conn:
        is_dup_seen = has_error and _is_duplicate_mistake(conn, error_tag, error_line, explanation, only_unlocked=False)
        is_dup_solved = has_error and _is_duplicate_mistake(conn, error_tag, error_line, explanation, only_unlocked=True)
        row_data = {
            "id": session_id, "image_filename": filename, "image_path": filename,
            "subject": result.get("subject") or "General", "topic": result.get("topic") or "General",
            "has_error": int(has_error), "error_tag": error_tag,
            "error_display_name": result.get("error_display_name") or "",
            "error_line_transcription": error_line,
            "error_bbox_json": json.dumps(final_bbox) if final_bbox else None,
            "error_bbox": json.dumps(final_bbox) if final_bbox else None,
            "hidden_explanation": explanation, "verification_log": verification_out or "",
            "practice_json": json.dumps(practice_problems), "practice_problems": json.dumps(practice_problems),
            "counts_for_mastery": 0 if is_dup_solved else 1,
            "status": "pending" if has_error else "no_error", "unlocked": 0 if has_error else 1, "created_at": now,
        }
        filtered = {k: v for k, v in row_data.items() if k in cols}
        conn.execute(f"INSERT INTO check_sessions ({', '.join(filtered)}) VALUES ({', '.join('?' for _ in filtered)})", tuple(filtered.values()))

        if has_error and error_tag and not is_dup_seen:
            existing = conn.execute("SELECT times_encountered FROM skill_mastery WHERE error_tag = ?", (error_tag,)).fetchone()
            if existing:
                updates = ["times_encountered = times_encountered + 1", "mastery_score = MAX(0.0, mastery_score - 10.0)"]
                params = []
                if "last_seen_at" in m_cols:
                    updates.append("last_seen_at = ?")
                    params.append(now)
                params.append(error_tag)
                conn.execute(f"UPDATE skill_mastery SET {', '.join(updates)} WHERE error_tag = ?", tuple(params))
            else:
                m_data = {
                    "error_tag": error_tag, "display_name": result.get("error_display_name") or error_tag,
                    "subject": result.get("subject") or "General", "topic": result.get("topic") or "General",
                    "times_encountered": 1, "times_resolved": 0, "first_try_fixes": 0,
                    "mastery_score": 20.0, "last_seen_at": now,
                }
                m_filtered = {k: v for k, v in m_data.items() if k in m_cols}
                conn.execute(f"INSERT INTO skill_mastery ({', '.join(m_filtered)}) VALUES ({', '.join('?' for _ in m_filtered)})", tuple(m_filtered.values()))
        conn.commit()

    return {
        "session_id": session_id,
        "has_error": has_error,
        "rechecked": not has_error,
        "error_bbox": final_bbox,
        "error_line_ids": result.get("error_line_ids") or [],
        "verification_log": "" if has_error else (verification_out or ""),
        "practice_problems": [
            {"id": p.get("id", str(i + 1)), "question": p.get("question", ""), "answer_format_hint": p.get("answer_format_hint", "")}
            for i, p in enumerate(practice_problems)
        ],
    }


@app.post("/api/submit")
async def submit_answers(req: SubmitRequest):
    now = _utc_now_iso()
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM check_sessions WHERE id = ?", (req.session_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Session not found.")
        row_dict = dict(row)
        problems = json.loads(row_dict.get("practice_json") or row_dict.get("practice_problems") or "[]")
        if len(problems) < 2:
            raise HTTPException(status_code=400, detail="This session has no practice problems.")

    try:
        q1_ok, q1_hint, q2_ok, q2_hint, q1_attempts, q2_attempts = await asyncio.to_thread(
            _grade_pair, row_dict, problems, req.answer_1, req.answer_2
        )
    finally:
        gc.collect()

    both_correct = q1_ok and q2_ok
    mastery_updated, already_unlocked = False, bool(row_dict.get("unlocked"))

    with get_conn() as conn:
        if both_correct and not already_unlocked and row_dict.get("error_tag"):
            already_corrected = _is_duplicate_mistake(
                conn, row_dict["error_tag"], row_dict.get("error_line_transcription") or "",
                row_dict.get("hidden_explanation") or "", exclude_id=req.session_id, only_unlocked=True,
            )
            if row_dict.get("counts_for_mastery", 1) == 1 and not already_corrected:
                first_try = q1_attempts == 1 and q2_attempts == 1
                conn.execute(
                    """UPDATE skill_mastery
                       SET times_resolved = times_resolved + 1, first_try_fixes = first_try_fixes + ?,
                           mastery_score = MIN(100.0, mastery_score + ?), last_resolved_at = ?
                       WHERE error_tag = ?""",
                    (int(first_try), 25.0 if first_try else 12.0, now, row_dict["error_tag"]),
                )
                mastery_updated = True

        conn.execute(
            """UPDATE check_sessions
               SET q1_attempts = ?, q2_attempts = ?, q1_solved = ?, q2_solved = ?,
                   unlocked = CASE WHEN ? THEN 1 ELSE unlocked END,
                   resolved_at = CASE WHEN ? AND resolved_at IS NULL THEN ? ELSE resolved_at END
               WHERE id = ?""",
            (q1_attempts, q2_attempts, int(q1_ok), int(q2_ok), int(both_correct), int(both_correct), now, req.session_id),
        )
        conn.commit()

    if both_correct:
        return {
            "unlocked": True, "q1_correct": True, "q2_correct": True,
            "mastery_updated": True if already_unlocked else mastery_updated,
            "error_display_name": row_dict.get("error_display_name", ""),
            "mistake_explanation": format_readable_math(row_dict.get("hidden_explanation", "")),
            "verification_log": row_dict.get("verification_log") or "",
        }
    return {
        "unlocked": False, "q1_correct": q1_ok, "q2_correct": q2_ok,
        "q1_hint": "" if q1_ok else format_readable_math(q1_hint),
        "q2_hint": "" if q2_ok else format_readable_math(q2_hint),
    }


@app.post("/api/practice-skill")
async def practice_skill(req: PracticeSkillRequest):
    with get_conn() as conn:
        skill_row = (
            conn.execute("SELECT * FROM skill_mastery WHERE error_tag = ?", (req.error_tag,)).fetchone()
            if req.error_tag
            else conn.execute("SELECT * FROM skill_mastery ORDER BY mastery_score ASC, last_seen_at DESC LIMIT 1").fetchone()
        )
    if not skill_row:
        raise HTTPException(status_code=404, detail="No tracked skills yet. Check a solution sheet first.")

    skill = dict(skill_row)
    user_prompt = (
        f"Subject: {skill.get('subject') or 'Mathematics'}\nTopic: {skill.get('topic') or 'General'}\n"
        f"Error pattern to train: {skill['display_name']} (tag: {skill['error_tag']})\n"
        f"Language: {_lang_directive(req.language)}\nGenerate 2 fresh, short, single-line COMPUTABLE practice problems and output ONLY valid JSON."
    )
    raw_content = await _llm_chat(
        _get_http_client(), DRILL_PROMPT, user_prompt,
        max_tokens=2048, json_mode=True, thinking_level="LOW",
        stage_label="NVIDIA NIM drill generation", raise_on_error=True,
    )
    parsed = _try_parse_json_with_key(raw_content, "practice_problems")
    problems = _sanitize_practice_problems(
        parsed.get("practice_problems") if parsed else [],
        skill.get("subject") or "Mathematics",
    )
    if len(problems) < 2:
        raise HTTPException(status_code=500, detail="Could not generate 2 valid drill problems. Please try again.")

    drill_id, now = str(uuid.uuid4()), _utc_now_iso()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO drill_sessions (id, error_tag, display_name, subject, topic, practice_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (drill_id, skill["error_tag"], skill["display_name"], skill.get("subject") or "General", skill.get("topic") or "General", json.dumps(problems[:2]), now),
        )
        conn.commit()

    return {
        "drill_id": drill_id, "error_tag": skill["error_tag"], "display_name": skill["display_name"],
        "subject": skill.get("subject") or "General", "topic": skill.get("topic") or "General",
        "mastery_score": round(float(skill.get("mastery_score") or 0.0)),
        "practice_problems": [
            {"id": p.get("id", i + 1), "question": p.get("question", ""), "answer_format_hint": p.get("answer_format_hint", "")}
            for i, p in enumerate(problems[:2])
        ],
    }


@app.post("/api/submit-drill")
async def submit_drill(req: SubmitDrillRequest):
    now = _utc_now_iso()
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM drill_sessions WHERE id = ?", (req.drill_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Drill session not found.")
        drill = dict(row)
        problems = json.loads(drill.get("practice_json") or "[]")
        if len(problems) < 2:
            raise HTTPException(status_code=400, detail="Drill session has no problems.")

    try:
        q1_ok, q1_hint, q2_ok, q2_hint, q1_attempts, q2_attempts = await asyncio.to_thread(
            _grade_pair, drill, problems, req.answer_1, req.answer_2
        )
    finally:
        gc.collect()

    both_correct, gain = q1_ok and q2_ok, 0.0

    with get_conn() as conn:
        if both_correct and not drill.get("completed"):
            gain = 15.0 if (q1_attempts == 1 and q2_attempts == 1) else 8.0
            conn.execute(
                "UPDATE skill_mastery SET mastery_score = MIN(100.0, mastery_score + ?), last_resolved_at = ? WHERE error_tag = ?",
                (gain, now, drill["error_tag"]),
            )
        conn.execute(
            "UPDATE drill_sessions SET q1_attempts = ?, q2_attempts = ?, q1_solved = ?, q2_solved = ?, completed = CASE WHEN ? THEN 1 ELSE completed END WHERE id = ?",
            (q1_attempts, q2_attempts, int(q1_ok), int(q2_ok), int(both_correct), req.drill_id),
        )
        updated_skill = conn.execute("SELECT mastery_score FROM skill_mastery WHERE error_tag = ?", (drill["error_tag"],)).fetchone()
        conn.commit()

    if both_correct:
        return {
            "completed": True, "q1_correct": True, "q2_correct": True,
            "gain": round(gain), "new_mastery_score": round(float(updated_skill["mastery_score"])) if updated_skill else 0,
        }
    return {
        "completed": False, "q1_correct": q1_ok, "q2_correct": q2_ok,
        "q1_hint": "" if q1_ok else format_readable_math(q1_hint),
        "q2_hint": "" if q2_ok else format_readable_math(q2_hint),
    }


@app.get("/api/progress")
def get_progress():
    cols = _TABLE_COLS.get("check_sessions", set())
    img_col = "image_filename" if "image_filename" in cols else "image_path"
    bbox_col = "error_bbox" if "error_bbox" in cols else ("error_bbox_json" if "error_bbox_json" in cols else "NULL")
    ver_col = "verification_log" if "verification_log" in cols else "''"

    with get_conn() as conn:
        skills = [dict(r) for r in conn.execute("SELECT * FROM skill_mastery ORDER BY mastery_score ASC, last_seen_at DESC").fetchall()]
        raw_history = conn.execute(
            f"""SELECT id, {img_col} AS image_filename, {bbox_col} AS error_bbox,
                       {ver_col} AS verification_log, subject, topic,
                       error_display_name, hidden_explanation, resolved_at
                FROM check_sessions
                WHERE unlocked = 1 AND has_error = 1
                ORDER BY resolved_at DESC
                LIMIT 30"""
        ).fetchall()

    history = []
    for r in raw_history:
        item = dict(r)
        if isinstance(item.get("error_bbox"), str):
            try:
                item["error_bbox"] = json.loads(item["error_bbox"])
            except Exception:
                item["error_bbox"] = None
        item["hidden_explanation"] = format_readable_math(item.get("hidden_explanation") or "")
        history.append(item)

    return {"skills": skills, "history": history}


# Serve built React frontend at root (MUST remain after all /api routes)
STATIC_DIR = BASE_DIR / "static"
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="frontend")
