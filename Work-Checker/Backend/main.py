import ast
import asyncio
import base64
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
import sympy as sp
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageEnhance, ImageFile, ImageFont, ImageOps
from pydantic import BaseModel
from rapidocr import RapidOCR
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from db import get_conn, init_db

ImageFile.LOAD_TRUNCATED_IMAGES = True

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
_raw_base = os.getenv(
    "GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta/models"
).strip().rstrip("/")
GEMINI_API_BASE = (
    _raw_base
    if _raw_base.startswith(("http://", "https://"))
    else "https://generativelanguage.googleapis.com/v1beta/models"
)

# Free-tier priority cascade: highest accuracy first, instant failover on 429/404
GEMINI_MODEL_PRIMARY = os.getenv("GEMINI_MODEL_PRIMARY", "gemini-4-hydrogen").strip()
GEMINI_MODEL_CASCADE = [
    m
    for m in (
        GEMINI_MODEL_PRIMARY,
        os.getenv("GEMINI_MODEL_SMART", "gemini-3.8-flash").strip(),
        "gemini-3.6-flash",
        os.getenv("GEMINI_MODEL_FAST", "gemini-3.5-flash-lite").strip(),
        "gemini-3.1-flash-lite",
    )
    if m
]
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
]

# Higher resolution for maximum handwriting/superscript accuracy
MAX_FULL_IMAGE_DIM = 1440
MAX_ZOOM_CROP_WIDTH = 1200
MAX_CACHE_ENTRIES = 64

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
CALC_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)

SYMPY_LOCALS = {
    "ln": sp.log, "log": sp.log, "sqrt": sp.sqrt, "Abs": sp.Abs, "abs": sp.Abs,
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "cot": sp.cot, "sec": sp.sec, "csc": sp.csc,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "acot": sp.acot, "asec": sp.asec, "acsc": sp.acsc,
    "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan, "arccot": sp.acot, "arcsec": sp.asec, "arccsc": sp.acsc,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "exp": sp.exp, "pi": sp.pi, "e": sp.E, "E": sp.E,
}

_RE_FENCED_PY = re.compile(r"\x60{3}(?:python)?\s*\n(.*?)\x60{3}", re.DOTALL | re.IGNORECASE)
_RE_OPEN_PY = re.compile(r"\x60{3}(?:python)?\s*\n(.*)", re.DOTALL | re.IGNORECASE)
_RE_PY_START = re.compile(r"^\s*(?:import |from |def |verify_|[a-zA-Z_]\w*\s*=)")
_RE_LINE_ID = re.compile(r"^\s*\[(\d+)\]")
_RE_LINE_BADGE = re.compile(r"\[(\d+)\]")
_RE_DEF_WORD = re.compile(r"\b(?:let|given|where|suppose|put|substitute|define|def|if|prove|find|solve)\b", re.IGNORECASE)
_RE_HARD_OPS = re.compile(
    r"\\(?:int|iint|sum|prod|lim|frac|dfrac|sqrt|sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan|log|ln|partial|nabla|matrix)\b"
    r"|d/d[a-z]|\b(?:def|for|while|class|return)\b",
    re.IGNORECASE,
)
_RE_RISKY_OCR_SYNTAX = re.compile(r"\\frac|\^|_|\\sqrt|\\int|\\sum|\\lim|^{-1}|'")
_RE_LOGIC_RISK = re.compile(
    r"(?:<=|>=|<|>|\\le\b|\\ge\b|\\neq\b|\\pm\b|±|\\sqrt\b|\\int_|\\lim\b|\\sum_|=\s*0\b|\b0\s*=|"
    r"\b(?:solve|roots?|domain|range|inequality|prove|show\s+that|def|for|while|if|elif|else|return|class|true|false|and|or|not|xor)\b|"
    r"\b\d+(?:\.\d+)?\s*(?:m/s|km/h|m/s\^2|kg|mol|kJ|Pa|Hz|ohm|°C|ms|cm|mm|km|mL|g|L|J|W|N|V|A|K|s)\b)",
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
_RE_TRAILING_C = re.compile(r"\+\s*c\s*$", re.IGNORECASE)
_RE_LATEX_FRAC = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_RE_LATEX_FUNC = re.compile(r"\\(ln|log|sqrt|sin|cos|tan|cot|sec|csc|exp|arcsin|arccos|arctan|arccot)")
_RE_INV_TRIG_PAREN = re.compile(r"\b(sin|cos|tan|cot|sec|csc)\s*\^\s*\(?-1\)?\s*\(", re.IGNORECASE)
_RE_INV_TRIG_ARG = re.compile(r"\b(sin|cos|tan|cot|sec|csc)\s*\^\s*\(?-1\)?\s+([a-zA-Z0-9_.]+)", re.IGNORECASE)
_RE_ABS_BARS = re.compile(r"\|([^|]+)\|")
_RE_NUM_UNIT = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)\s*([a-zA-Z°/%^0-9·\-\s]*)\s*$")
_RE_LINE_START = re.compile(r"^\s*(?:=|=>|→|\\Rightarrow|\\rightarrow|\[\d+\])")
_RE_LEAD_EQ = re.compile(r"^\s*(?:=|=>|→|\\Rightarrow|\\rightarrow)\s*")
_RE_ALNUM = re.compile(r"[a-zA-Z0-9]")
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
_RE_MATH_SIGNAL = re.compile(
    r"\\(?:frac|dfrac|tfrac|sqrt|int|iint|iiint|oint|sum|prod|lim|sin|cos|tan|cot|sec|csc|"
    r"arcsin|arccos|arctan|ln|log|exp|pm|mp|times|div|cdot|leq|le|geq|ge|neq|ne|approx|"
    r"infty|pi|theta|alpha|beta|gamma|delta|lambda|mu|sigma|omega|Delta|rightarrow|Rightarrow|left|right)\b"
    r"|\^|\*\*|\bsqrt\s*\(|\bAbs\s*\(|<=|>=|!=|\+-|\+/-"
)
_RE_PROSE_ARC_FUNC = re.compile(r"\b(?:arc|a)(sin|cos|tan|cot|sec|csc)\b", re.IGNORECASE)
_MATH_CHAR_MAP = str.maketrans({"π": "pi", "√": "sqrt", "×": "*", "÷": "/", "−": "-", "²": "^2", "³": "^3"})

STAGE1_COMBINED_PROMPT = """You are reading a student's handwritten STEM/CS work where each horizontal band is labeled [1], [2], [3], ... in the left margin.
Perform BOTH tasks in ONE JSON response:
1. "lines": Transcribe EVERY [N] band verbatim in exact order as plain text/LaTeX (or exact code). If a badge is a header/date/smudge, output "(header)"—never skip or renumber badges. Inspect fractions, exponents (including powers on fractions like (\\frac{1}{3})^2), inverses ^{-1}, primes, subscripts, radicals, signs, and units closely. Use notation established in [1] to disambiguate similar handwritten glyphs. NEVER silently fix student mistakes.
2. "verify_code": Write ONE compact Python 3 SymPy verification snippet covering EVERY step line [2]..[N] (skip headers, problem statement, prose-only lines).
Already pre-imported (do NOT redefine): sp, math, single-letter Latin/Greek symbols (alpha, beta, gamma, delta, theta, phi, psi, omega, lam, mu, rho, sigma), trig/inverse-trig/hyperbolic/log/sqrt/exp/Rational/Abs/diff/integrate/limit/oo/factorial/binomial, and 5 helpers:
- Indefinite integral (NEVER integrate yourself): verify_integral(integrand, {2: ('integral', e2), 3: ('result', e3), ...}, var=x)
- Derivative (skip y=... restatements): verify_derivative(original_expr, {3: e3, ...}, var=x)
- Simplification / identity / symbolic physics: verify_equiv(target_expr, {2: e2, ...})
- Equation chain / solving / proof (LHS = RHS): verify_equations(subs_dict, {2: (lhs2, rhs2), ...})
- Numeric Physics/Chemistry, definite integrals/limits, combinatorics, CS traces: verify_values({2: (student_val, true_val), ...})
- Purely conceptual text with nothing to compute: set "verify_code" to "SKIP".
STRICT CODE RULES: plain integer dict keys (2, 3, ...), literal student expressions (never fix mistakes), Rational(p, q) for fractions, ** for powers, zero comments.

Output ONLY valid JSON:
{"lines":[{"id":1,"text":"..."}],"verify_code":"..."}"""

VERIFY_PROMPT = (
    "Write ONE compact Python 3 verification snippet covering EVERY step line [2]..[N] "
    "(plain integer keys, literal student expressions—NEVER fix student errors, Rational(p, q) for fractions, ** for powers, zero comments).\n"
    "Pre-imported: sp, math, Latin/Greek symbols, trig/log/sqrt/exp/Rational/Abs/diff/integrate/limit/oo/factorial/binomial, and 5 helpers:\n"
    "1. Indefinite integral: verify_integral(integrand, {2: ('integral'|'result', expr), ...}, var=x)\n"
    "2. Derivative: verify_derivative(original_expr, {k: expr, ...}, var=x)\n"
    "3. Simplification/identity: verify_equiv(target_expr, {k: expr, ...})\n"
    "4. Equation chain (LHS=RHS): verify_equations(subs_dict, {k: (lhs, rhs), ...})\n"
    "5. Numeric/definite/CS traces: verify_values({k: (student_val, true_val), ...})\n"
    "6. Purely conceptual: output ONLY SKIP.\n"
    "Output ONLY one fenced Python code block (or SKIP)."
)

ZOOM_LINE_PROMPT = (
    "You are verifying ONE zoomed-in line from a student's handwritten work against a rough full-page read.\n"
    "If two images are provided, Image 1 is the LEFT half and Image 2 is the RIGHT half with overlap (do not duplicate overlapped symbols).\n"
    "Use the notation context to disambiguate lookalike glyphs, keep intact symbols, and fix ONLY misread digits, fractions, exponents, inverses ^{-1}, subscripts, radicals, units, or signs.\n"
    "NEVER drop the start/end of the line and NEVER fix the student's actual mistakes.\n"
    "Output ONLY the single verified line (no line number, no explanation, no $$ wrapper)."
)

SYSTEM_PROMPT = """You are a strict, precise STEM and Computer Science grader. Output ONLY valid JSON.

RULES:
1. AUTHORITATIVE SYMPY VERIFIER: Treat MATCH and MISMATCH results in the SymPy log as 100% mathematically authoritative ground truth. NEVER dispute or override a MISMATCH. Identify the FIRST erroneous step line (never headers or original given statement [1]).
2. OCR LOOKALIKE GUARDRAIL: Never flag an isolated visually ambiguous glyph swap as a student mistake if surrounding lines use the original symbol consistently.
3. NO-ERROR CASE: Only set has_error=false if EVERY step line up to the final line is valid. If false, set error fields to null, error_line_ids=[], practice_scratchpad="", practice_problems=[].
4. ERROR CASE:
   - Put plain integer line number(s) of the FIRST erroneous line in error_line_ids and copy that line into error_line_transcription.
   - subject must be one of: "Mathematics", "Physics", "Chemistry", "Biology", "Computer Science"; topic = specific subtopic; error_tag = reusable snake_case tag.
   - hidden_explanation: crisp 1-2 sentences comparing the erroneous line directly against the previous valid line.
   - Generate EXACTLY TWO short, single-line practice problems (under 12 words each, NO newlines) testing the exact same rule with DIFFERENT numbers/expressions. Solve both carefully from scratch in practice_scratchpad first so expected_answer and hint are 100% accurate.
   - NO-SPOILER RULE: Questions and hints must NOT reveal the mistake from the uploaded sheet. Keep each hint under 18 words, nudging only the next step for THAT practice problem.
   - CLEAN ANSWERS & LATEX: Wrap math in single $...$ (NEVER $$...$$). Escape backslashes in JSON. Pick clean exact answers (integers, simplified fractions, decimals, simple algebra, or standard unit-circle angles—NEVER awkward unevaluated inverse functions like arccot(3)). Never write computer names like arccot/arcsin in prose—use $\\cot^{-1}$, $\\sin^{-1}$. Use PLAIN ASCII ONLY in expected_answer and accepted_answers. Generic format description only in answer_format_hint.

JSON SCHEMA:
{"has_error":bool,"error_line_transcription":str|null,"error_line_ids":[int],"subject":str,"topic":str,"error_tag":str|null,"error_display_name":str|null,"hidden_explanation":str|null,"practice_scratchpad":str,"practice_problems":[{"id":1,"question":str,"answer_format_hint":str,"hint":str,"expected_answer":str,"accepted_answers":[str]},{"id":2,"question":str,"answer_format_hint":str,"hint":str,"expected_answer":str,"accepted_answers":[str]}]}"""

DRILL_PROMPT = """You are a precise STEM/CS tutor. Generate EXACTLY TWO fresh, concise, single-line practice problems (under 12 words each, NO newlines; hint under 18 words) specifically training the given weak skill.
Verify both answers carefully in practice_scratchpad first. Wrap math in single $...$ (NEVER $$...$$) with proper LaTeX ($\\sin^{-1}$, $\\cot^{-1}$, never raw arcsin/arccot). Design problems with clean numeric, simplified fraction, algebraic, or standard exact answers. Plain ASCII ONLY in expected_answer and accepted_answers. Generic answer_format_hint only.
Output ONLY valid JSON:
{"practice_scratchpad":str,"practice_problems":[{"id":1,"question":str,"answer_format_hint":str,"hint":str,"expected_answer":str,"accepted_answers":[str]},{"id":2,"question":str,"answer_format_hint":str,"hint":str,"expected_answer":str,"accepted_answers":[str]}]}"""

VISUAL_RECHECK_PROMPT = """Second-pass visual & logical audit (first pass found NO errors). Compare the tagged image directly against transcription [1]..[N].
Check: (1) Did transcription silently auto-correct a student's actual mistake (wrong sign, coefficient, missing exponent/inverse ^{-1}, denominator, or final answer)? (2) Any non-symbolic flaw (lost roots, division by zero, wrong units/limits, code bug)?
Ignore harmless handwriting ambiguity or equivalent notation. Never flag headers or given line [1].
Output ONLY valid JSON:
{"confirmed_clean":bool,"subject":"Mathematics"|"Physics"|"Chemistry"|"Biology"|"Computer Science","topic":str,"ocr_autocorrected_line_id":int|null,"logical_error_line_id":int|null,"reason":str|null}"""

LOGIC_RECHECK_PROMPT = """Adversarial logical audit (first pass found NO errors). Check steps [2]..[N] for subtle flaws numeric sampling can miss: lost/extraneous roots (missing ±, dividing by a variable that could be 0), inequality sign flips, unit/dimensional/bound errors, or CS edge-case bugs.
Do NOT dispute SymPy MATCH lines unless there is a concrete domain/root/unit/condition flaw. Never flag line [1].
Output ONLY valid JSON:
{"confirmed_clean":bool,"subject":"Mathematics"|"Physics"|"Chemistry"|"Biology"|"Computer Science","topic":str,"error_line_id":int|null,"reason":str|null}"""

VERIFY_HARNESS = '''
import math
import sympy as sp

a, b, c, d, f, g, h, k, m, n, p, q, r, s, t, u, v, w, x, y, z = sp.symbols(
    "a b c d f g h k m n p q r s t u v w x y z", real=True
)
A, B, C, D, F, G, H, K, L, M, P, Q, R, T, U, V, W = sp.symbols(
    "A B C D F G H K L M P Q R T U V W", real=True
)
alpha, beta, gamma, delta, theta, phi, psi, omega, lam, mu, rho, sigma = sp.symbols(
    "alpha beta gamma delta theta phi psi omega lam mu rho sigma", real=True
)
sqrt, log, ln = sp.sqrt, sp.log, sp.log
sin, cos, tan, cot, sec, csc = sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc
asin, acos, atan, acot, asec, acsc = sp.asin, sp.acos, sp.atan, sp.acot, sp.asec, sp.acsc
arcsin, arccos, arctan, arccot = sp.asin, sp.acos, sp.atan, sp.acot
sinh, cosh, tanh = sp.sinh, sp.cosh, sp.tanh
exp, pi, E, Abs, Rational = sp.exp, sp.pi, sp.E, sp.Abs, sp.Rational
diff, integrate, limit, oo, factorial, binomial = (
    sp.diff, sp.integrate, sp.limit, sp.oo, sp.factorial, sp.binomial
)

_CONST_NAMES = {"C", "C1", "C2", "C_1", "C_2", "c", "c1", "c_1", "k", "K"}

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
        return str(sp.expand_mul(sp.nsimplify(_strip_abs(expr), rational=True)))
    except Exception:
        return str(expr)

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
    target_sym = next((s for s in expr.free_symbols if s.name == var_name), sp.Symbol(var_name, real=True))
    return sp.diff(expr, target_sym)

def _same_expr(e1, e2):
    try:
        pts = _pick_point_dicts([e1, e2])
        if not pts:
            return False
        for pt in pts:
            v1, v2 = _eval_real(e1, pt), _eval_real(e2, pt)
            if abs(v1 - v2) > max(1e-3, 1e-3 * abs(v2)):
                return False
        return True
    except Exception:
        return False

def verify_integral(integrand, steps, var=x):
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
            check_expr = _diff_by_name(_strip_abs(expr), var) if kind == "result" else expr
            step_pts = _pick_point_dicts([target, check_expr]) or pts
            if not step_pts:
                raise ValueError("no valid real test point")
            ok, last_got, last_exp, last_pt = True, 0.0, 0.0, step_pts[0]
            for pt in step_pts:
                last_pt = pt
                last_exp = _eval_real(target, pt)
                last_got = _eval_real(check_expr, pt)
                if abs(last_got - last_exp) > max(1e-3, 1e-3 * abs(last_exp)):
                    ok = False
                    break
            if ok:
                print(f"Line [{k_id}]: MATCH (got={last_got:.4f}, expected={last_exp:.4f})")
                prev_k, prev_expr = k_id, expr
            else:
                ratio = f", ratio={last_got / last_exp:.4f}x" if abs(last_exp) > 1e-6 else ""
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
    for k_id in sorted(steps, key=_line_num):
        raw_expr = steps[k_id][1] if (isinstance(steps[k_id], tuple) and len(steps[k_id]) == 2) else steps[k_id]
        try:
            expr = sp.sympify(raw_expr)
            step_pts = _pick_point_dicts([target, expr])
            if not step_pts:
                raise ValueError("no valid real test point")
            ok, last_got, last_exp, last_pt = True, 0.0, 0.0, step_pts[0]
            for pt in step_pts:
                last_pt = pt
                last_exp = _eval_real(target, pt)
                last_got = _eval_real(expr, pt)
                if abs(last_got - last_exp) > max(1e-3, 1e-3 * abs(last_exp)):
                    ok = False
                    break
            if ok:
                print(f"Line [{k_id}]: MATCH (got={last_got:.4f}, expected={last_exp:.4f})")
                prev_k, prev_expr = k_id, expr
            else:
                ratio = f", ratio={last_got / last_exp:.4f}x" if abs(last_exp) > 1e-6 else ""
                print(f"Line [{k_id}]: MISMATCH (at {_fmt_pts(last_pt)}: got={last_got:.4f}, expected={last_exp:.4f}{ratio})")
                print(f"  -> Previous valid Line [{prev_k}] simplified: {_pretty_expr(prev_expr)}")
                print(f"  -> Erroneous Line [{k_id}] simplified: {_pretty_expr(expr)}")
        except Exception as e:
            print(f"Line [{k_id}]: SKIP ({e})")

def verify_equations(subs_dict, steps):
    for k_id in sorted(steps, key=_line_num):
        item = steps[k_id]
        pairs = item if isinstance(item, list) else [item]
        try:
            ok, bad_pair, last_l, last_r = True, None, 0.0, 0.0
            for lhs, rhs in pairs:
                last_l = _eval_real(sp.sympify(lhs), subs_dict)
                last_r = _eval_real(sp.sympify(rhs), subs_dict)
                if abs(last_l - last_r) > max(1e-3, 1e-3 * max(abs(last_l), abs(last_r))):
                    ok, bad_pair = False, (lhs, rhs)
                    break
            if ok:
                print(f"Line [{k_id}]: MATCH (lhs={last_l:.4f}, rhs={last_r:.4f})")
            else:
                print(f"Line [{k_id}]: MISMATCH (lhs={last_l:.4f}, rhs={last_r:.4f})")
                if bad_pair is not None:
                    print(f"  -> Failed equation on Line [{k_id}]: {bad_pair[0]} != {bad_pair[1]}")
        except Exception as e:
            print(f"Line [{k_id}]: SKIP ({e})")

def verify_values(steps):
    for k_id in sorted(steps, key=_line_num):
        got, exp_val = steps[k_id]
        try:
            if isinstance(got, (int, float)) and isinstance(exp_val, (int, float)) and not isinstance(got, bool):
                ok = abs(float(got) - float(exp_val)) <= max(1e-3, 1e-3 * abs(exp_val))
            else:
                ok = got == exp_val
            print(f"Line [{k_id}]: {'MATCH' if ok else 'MISMATCH'} (got={got}, expected={exp_val})")
        except Exception as e:
            print(f"Line [{k_id}]: SKIP ({e})")
'''

_SYMPY_WORKER_LOOP = r'''
import io, json, signal, sys

_REAL_OUT, _REAL_ERR = sys.stdout, sys.stderr
_BASE_NS = dict(globals())

def _on_alarm(signum, frame):
    raise TimeoutError("verification timed out")

signal.signal(signal.SIGALRM, _on_alarm)

for _raw in sys.stdin:
    _raw = _raw.strip()
    if not _raw:
        continue
    _buf_out, _buf_err, _ok = io.StringIO(), io.StringIO(), False
    try:
        _code = json.loads(_raw)["code"]
        _ns = dict(_BASE_NS)
        sys.stdout, sys.stderr = _buf_out, _buf_err
        signal.alarm(5)
        exec(_code, _ns, _ns)
        _ok = True
    except Exception as _e:
        _buf_err.write(f"{type(_e).__name__}: {_e}\n")
    finally:
        signal.alarm(0)
        sys.stdout, sys.stderr = _REAL_OUT, _REAL_ERR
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
    """Warm, sandboxed SymPy subprocess that returns (stdout, stderr) for self-healing retries."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._script = VERIFY_HARNESS + "\n" + _SYMPY_WORKER_LOOP

    def _spawn(self) -> subprocess.Popen:
        return subprocess.Popen(
            [sys.executable, "-u", "-c", self._script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            cwd="/tmp",
        )

    def warm_up(self) -> None:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = self._spawn()

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=2)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None

    def run(self, code: str, timeout: float = 8.0) -> Tuple[str, str]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._proc = self._spawn()
            proc = self._proc
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps({"code": code}) + "\n")
                proc.stdin.flush()
                ready, _, _ = select.select([proc.stdout], [], [], timeout)
                if not ready:
                    print("--> SymPy timed out; recycling worker.")
                    proc.kill()
                    self._proc = None
                    return "", "TimeoutError: verification timed out"
                line = proc.stdout.readline()
                if not line:
                    self._proc = None
                    return "", "Worker closed unexpectedly"
                resp = json.loads(line)
                out = resp.get("stdout", "").strip()[:1500]
                err = resp.get("stderr", "").strip()[:400]
                if resp.get("ok") and out:
                    return out, ""
                if err:
                    print("--> SymPy runtime note:", err.splitlines()[-1])
                return out, err
            except Exception as e:
                print("--> SymPy worker reset:", e)
                try:
                    proc.kill()
                except Exception:
                    pass
                self._proc = None
                return "", str(e)


_sympy_worker = _SympyWorker()
_http_client: Optional[httpx.AsyncClient] = None
_ocr_engine: Optional[RapidOCR] = None
_ocr_lock = threading.Lock()
_TABLE_COLS: Dict[str, Set[str]] = {}
_MODEL_COOLDOWN_UNTIL: Dict[str, float] = {}
_ANALYSIS_CACHE: "OrderedDict[Tuple[str, str], Tuple[list, str, str]]" = OrderedDict()


def _get_ocr_engine() -> RapidOCR:
    global _ocr_engine
    if _ocr_engine is None:
        with _ocr_lock:
            if _ocr_engine is None:
                _ocr_engine = RapidOCR()
    return _ocr_engine


def _cache_get(key: Tuple[str, str]):
    val = _ANALYSIS_CACHE.get(key)
    if val is not None:
        _ANALYSIS_CACHE.move_to_end(key)
    return val


def _cache_put(key: Tuple[str, str], val: Tuple[list, str, str]) -> None:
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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _http_client
    init_db()
    _refresh_table_cols()
    timeout = httpx.Timeout(connect=10.0, read=90.0, write=30.0, pool=10.0)
    limits = httpx.Limits(max_keepalive_connections=12, max_connections=24)
    _http_client = httpx.AsyncClient(timeout=timeout, limits=limits)
    asyncio.create_task(asyncio.to_thread(_sympy_worker.warm_up))
    asyncio.create_task(asyncio.to_thread(_get_ocr_engine))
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

    try:
        tree = ast.parse(code)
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
    except SyntaxError as e:
        print("--> Stage 1.5 syntax error:", e)
        return "", f"SyntaxError: {e}"

    print("--> Stage 1.5 script:\n", code)
    return _sympy_worker.run(code)


def _safe_thinking_level(model_name: str, level: str) -> str:
    lvl = (level or "LOW").upper()
    # Gemini 4 models only accept LOW, MEDIUM, HIGH, XHIGH (MINIMAL returns HTTP 400)
    if "gemini-4" in model_name and lvl == "MINIMAL":
        return "LOW"
    return lvl


async def _llm_chat(
    client: httpx.AsyncClient,
    system_prompt: str,
    user_content: str,
    *,
    images: Optional[List[str]] = None,
    max_tokens: int = 4096,
    json_mode: bool = False,
    thinking_level: str = "LOW",
    stage_label: str = "Gemini",
    raise_on_error: bool = False,
) -> str:
    api_key = GEMINI_API_KEY or os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured on the server.")

    parts: List[dict] = []
    for b64_img in (images or []):
        parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64_img}})
    parts.append({"text": user_content})

    # Deduplicate cascade while keeping order, putting non-cooling models first
    ordered: List[str] = []
    for m in GEMINI_MODEL_CASCADE:
        if m not in ordered:
            ordered.append(m)
    now = time.monotonic()
    models_to_try = [m for m in ordered if _MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now] + [
        m for m in ordered if _MODEL_COOLDOWN_UNTIL.get(m, 0.0) > now
    ]

    last_status, last_text = 500, ""
    t0 = time.monotonic()

    for m_idx, model_name in enumerate(models_to_try):
        url = f"{GEMINI_API_BASE}/{model_name}:generateContent"
        gen_cfg: dict = {
            "maxOutputTokens": max_tokens,
            "thinkingConfig": {"thinkingLevel": _safe_thinking_level(model_name, thinking_level)},
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        has_fallback_left = m_idx < len(models_to_try) - 1

        for attempt in range(2):
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": gen_cfg,
            }
            try:
                resp = await client.post(
                    url,
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json=payload,
                )
            except httpx.HTTPError as net_err:
                last_status, last_text = 503, str(net_err)
                await asyncio.sleep(1.2)
                continue

            if resp.status_code == 200:
                data = resp.json()
                dt = time.monotonic() - t0
                usage = data.get("usageMetadata") or {}
                print(
                    f"--> {stage_label} ({model_name}) {dt:.2f}s | "
                    f"in={usage.get('promptTokenCount', 0)} "
                    f"out={usage.get('candidatesTokenCount', 0)} "
                    f"think={usage.get('thoughtsTokenCount', 0)}"
                )
                candidates = data.get("candidates") or []
                if not candidates:
                    return ""
                out_parts = candidates[0].get("content", {}).get("parts") or []
                visible = [p.get("text", "") for p in out_parts if not p.get("thought")]
                return ("".join(visible) or "".join(p.get("text", "") for p in out_parts)).strip()

            last_status, last_text = resp.status_code, resp.text[:400]

            if resp.status_code == 400 and "thinkingConfig" in gen_cfg:
                gen_cfg.pop("thinkingConfig", None)
                continue

            if resp.status_code == 429:
                _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + 60.0
                if has_fallback_left:
                    print(f"--> {stage_label} ({model_name}) 429; instant failover...")
                    break
                wait_s = 2.0 * (attempt + 1)
                print(f"--> {stage_label} ({model_name}) 429; retrying in {wait_s:.0f}s...")
                await asyncio.sleep(wait_s)
                continue

            if resp.status_code == 503:
                await asyncio.sleep(1.2 * (attempt + 1))
                continue

            # 404 or other model-specific error -> move immediately to next model in cascade
            print(f"--> {stage_label} ({model_name}) HTTP {resp.status_code}; trying next model...")
            break

    if raise_on_error:
        raise HTTPException(status_code=last_status, detail=f"{stage_label} ({last_status}): {last_text}")
    return ""


def _crop_single_line_images(orig_img: Image.Image, lines: list, line_id: int) -> List[str]:
    idx = next((i for i, ln in enumerate(lines) if ln["id"] == line_id), None)
    if idx is None:
        return []
    target = lines[idx]
    w, h = orig_img.size
    y1, y2 = round(target["ymin"] * h / 1000), round(target["ymax"] * h / 1000)
    x1, x2 = round(target["xmin"] * w / 1000), round(target["xmax"] * w / 1000)

    pad_y = max(14, round((y2 - y1) * 0.28))
    top_limit = 0
    if idx > 0:
        prev_y2 = round(lines[idx - 1]["ymax"] * h / 1000)
        top_limit = (prev_y2 + y1) // 2 if prev_y2 < y1 else max(0, y1 - 4)
    bot_limit = h
    if idx + 1 < len(lines):
        next_y1 = round(lines[idx + 1]["ymin"] * h / 1000)
        bot_limit = (y2 + next_y1) // 2 if next_y1 > y2 else min(h, y2 + 4)

    pad_x = max(28, round(w * 0.035))
    crop = orig_img.crop((max(0, x1 - pad_x), max(top_limit, y1 - pad_y), min(w, x2 + pad_x), min(bot_limit, y2 + pad_y)))
    crop = ImageOps.autocontrast(crop, cutoff=1)
    crop = ImageEnhance.Sharpness(crop).enhance(1.4)

    cw, ch = crop.size
    if ch < 160:
        scale = min(2.5, 165 / max(1, ch))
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
            part = part.resize((MAX_ZOOM_CROP_WIDTH, max(1, round(part.height * (MAX_ZOOM_CROP_WIDTH / part.width)))), _RESAMPLE_LANCZOS)
        buf = io.BytesIO()
        part.save(buf, format="JPEG", quality=90)
        out.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
    return out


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


def _can_skip_zoom(lines: Optional[list], transcription: str, bad_id: int) -> bool:
    if not lines:
        return False
    ln = next((item for item in lines if item["id"] == bad_id), None)
    if not ln:
        return False
    v_text = str(ln.get("text") or "").strip()
    s1_text = _get_transcription_line(transcription, bad_id)
    if not v_text or not s1_text or _RE_RISKY_OCR_SYNTAX.search(s1_text) or _RE_RISKY_OCR_SYNTAX.search(v_text):
        return False
    norm_v = _normalize_math_diff(v_text.replace("×", "*").replace("−", "-"))
    norm_s1 = _normalize_math_diff(s1_text.replace("\\times", "*").replace("\\cdot", "*"))
    return bool(norm_v) and norm_v == norm_s1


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


def _replace_transcription_line(transcription: str, line_id: int, new_text: str) -> str:
    stripped = new_text.strip()
    if not stripped:
        return transcription
    clean_new = re.sub(r"\$\$+$", "$", re.sub(r"^\s*\[?\d+\]?\s*", "", stripped.splitlines()[0]).strip())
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
        raise HTTPException(status_code=500, detail="Gemini returned an empty reply. Check GEMINI_API_KEY and quota.")
    parsed = _try_parse_llm_json(raw_text)
    if parsed is not None:
        return parsed
    print("--> RAW GEMINI REPLY (NOT JSON):\n", raw_text)
    raise HTTPException(status_code=500, detail=f"Model did not return valid JSON. Raw reply: {raw_text.strip()[:250]}")


def _parse_stage1_combined(raw_text: str) -> Tuple[str, str]:
    obj = _try_parse_json_with_key(raw_text, "lines")
    if obj is None:
        return raw_text.strip(), ""
    raw_lines = obj.get("lines")
    numbered: List[Tuple[int, str]] = []
    if isinstance(raw_lines, list):
        for idx, item in enumerate(raw_lines, 1):
            if isinstance(item, dict):
                numbered.append((int(item.get("id") or idx), str(item.get("text") or "").strip()))
            else:
                numbered.append((idx, re.sub(r"^\s*\[\d+\]\s*", "", str(item).strip())))
    elif isinstance(raw_lines, dict):
        for k, v in raw_lines.items():
            digits = "".join(ch for ch in str(k) if ch.isdigit())
            if digits:
                numbered.append((int(digits), str(v).strip()))
    numbered.sort(key=lambda pair: pair[0])
    transcription = "\n".join(f"[{ln_id}] {txt}" for ln_id, txt in numbered)
    return transcription, str(obj.get("verify_code") or "").strip()


async def _run_stage15(
    client: httpx.AsyncClient,
    transcription: str,
    extra_instruction: str = "",
    initial_code: str = "",
) -> str:
    """Run SymPy verifier with 1 automatic self-healing retry if the Python snippet errors."""
    if initial_code:
        out, err = await asyncio.to_thread(run_safe_python_verifier, initial_code)
        if out or not err:
            return out
        extra_instruction = (
            f"Your previous Python snippet failed with `{err}`. "
            f"Fix the syntax/variable bug and verify all step lines cleanly.{(' ' + extra_instruction) if extra_instruction else ''}"
        )

    note = f"\n\n{extra_instruction}" if extra_instruction else ""
    s15_raw = await _llm_chat(
        client,
        VERIFY_PROMPT,
        f"Verify every computational/mathematical line of this student's work:{note}\n\n{transcription}",
        max_tokens=4096,
        thinking_level="LOW",
        stage_label="Gemini Stage 1.5",
    )
    if not s15_raw:
        return ""
    out, err = await asyncio.to_thread(run_safe_python_verifier, s15_raw)
    if out or not err or initial_code:
        return out

    # One self-healing retry on syntax/runtime error
    repair_raw = await _llm_chat(
        client,
        VERIFY_PROMPT,
        f"Your verification script failed with `{err}`.\nFix it and cover every step line:\n\n{transcription}",
        max_tokens=4096,
        thinking_level="LOW",
        stage_label="Gemini Stage 1.5 repair",
    )
    if not repair_raw:
        return ""
    out2, _ = await asyncio.to_thread(run_safe_python_verifier, repair_raw)
    return out2


async def _zoom_verify_single_line(
    client: httpx.AsyncClient,
    orig_img: Optional[Image.Image],
    lines: Optional[list],
    transcription: str,
    target_id: int,
) -> Tuple[str, bool]:
    if orig_img is None or not lines:
        return transcription, False
    old_line = _get_transcription_line(transcription, target_id)
    crop_b64_list = await asyncio.to_thread(_crop_single_line_images, orig_img, lines, target_id)
    if not crop_b64_list:
        return transcription, False

    print(f"--> Zoom-verifying Line [{target_id}] ({len(crop_b64_list)} crop(s))...")
    split_note = (
        "Image 1 is the LEFT half and Image 2 is the RIGHT half of the same line (with slight overlap). "
        if len(crop_b64_list) == 2
        else ""
    )
    zoom_user_msg = (
        f"{split_note}Problem notation context: {_build_notation_context(transcription, target_id)}\n"
        f"Rough full-page read of Line [{target_id}]: {old_line}\n"
        "Verify every symbol, fraction, exponent, inverse/prime notation, radical, unit, and sign against the zoomed image(s). "
        "Keep intact parts and fix ONLY misread symbols. Output ONLY the single verified line."
    )
    zoomed_line = await _llm_chat(
        client,
        ZOOM_LINE_PROMPT,
        zoom_user_msg,
        images=crop_b64_list,
        max_tokens=2048,
        thinking_level="LOW",
        stage_label="Gemini Zoom",
    )
    if not zoomed_line:
        return transcription, False
    print(f"--> Zoomed Line [{target_id}]: {zoomed_line}")
    updated = _replace_transcription_line(transcription, target_id, zoomed_line)
    new_line = _get_transcription_line(updated, target_id)
    if _normalize_math_diff(new_line) == _normalize_math_diff(old_line):
        return transcription, False
    if (_starts_with_connector(old_line) and not _starts_with_connector(new_line)) or (
        bool(old_line) and len(new_line) < len(old_line) * 0.65
    ):
        return transcription, False
    return updated, True


async def _run_visual_recheck(
    client: httpx.AsyncClient,
    raw_b64_image: str,
    transcription: str,
    verification_out: str,
) -> Optional[dict]:
    ver_note = f"\n\nSymPy verification log:\n{verification_out}" if verification_out else ""
    raw = await _llm_chat(
        client,
        VISUAL_RECHECK_PROMPT,
        f"First pass found NO errors. Audit image vs transcription:\n\n{transcription}{ver_note}\n\nOutput ONLY JSON.",
        images=[raw_b64_image],
        max_tokens=2048,
        json_mode=True,
        thinking_level="LOW",
        stage_label="Gemini Recheck R2a",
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
        max_tokens=4096,
        json_mode=True,
        thinking_level="MEDIUM",
        stage_label="Gemini Recheck R2b",
    )
    parsed = _try_parse_json_with_key(raw, "confirmed_clean")
    print("--> Recheck R2b result:", parsed)
    return parsed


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


def _has_valid_practice_pair(parsed: Optional[dict]) -> bool:
    if not parsed:
        return False
    probs = parsed.get("practice_problems")
    if not isinstance(probs, list) or len(probs) < 2:
        return False
    for p in probs[:2]:
        if not isinstance(p, dict):
            return False
        if not str(p.get("question") or "").strip() or not str(p.get("expected_answer") or "").strip():
            return False
    return True


async def _run_stage2(
    client: httpx.AsyncClient,
    transcription: str,
    verification_out: str,
    confirmed_error_id: Optional[int] = None,
    recheck_reason: str = "",
    language: str = "en-GB",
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
            "verify your 2 practice problem answers in 'practice_scratchpad', and output ONLY valid JSON."
        )
        think_lvl = "LOW"
    else:
        grade_msg = (
            f"Literal line-by-line transcription of the student's work:\n\n{work_text}{verify_block}{lang_note}\n\n"
            "Identify the FIRST line with a mathematical, scientific, or code error "
            "(never pick a page header or the original given problem statement). Output ONLY the final JSON."
        )
        think_lvl = "MEDIUM"

    content = await _llm_chat(
        client,
        SYSTEM_PROMPT,
        grade_msg,
        max_tokens=6144,
        json_mode=True,
        thinking_level=think_lvl,
        stage_label="Gemini Stage 2",
        raise_on_error=True,
    )
    parsed = _try_parse_llm_json(content)
    needs_retry = parsed is None or (
        (confirmed_error_id is not None or bool(parsed.get("has_error"))) and not _has_valid_practice_pair(parsed)
    )
    if needs_retry:
        print("--> Stage 2 JSON incomplete; retrying once...")
        content = await _llm_chat(
            client,
            SYSTEM_PROMPT,
            grade_msg + "\nEnsure strictly valid JSON with 2 complete practice_problems and non-empty expected_answer.",
            max_tokens=6144,
            json_mode=True,
            thinking_level="MEDIUM",
            stage_label="Gemini Stage 2 retry",
            raise_on_error=True,
        )

    if confirmed_error_id is not None:
        content = _enforce_confirmed_error(content, confirmed_error_id, transcription)
    print("--> Gemini Stage 2 JSON:\n", content)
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
    message: str,
    raw_b64_image: str,
    orig_img: Optional[Image.Image] = None,
    lines: Optional[list] = None,
    language: str = "en-GB",
) -> Tuple[str, str]:
    client = _get_http_client()

    # STAGE 1 + 1.5 COMBINED: Single vision call produces verbatim transcription + SymPy script
    nums = [int(n) for n in _RE_LINE_BADGE.findall(message)]
    expected_lines = max(nums) if nums else 0
    s1_user_msg = (
        f"Transcribe ALL {expected_lines} labeled rows [1] through [{expected_lines}] verbatim and write the SymPy verify_code."
        if expected_lines
        else "Transcribe every labeled row [1], [2], ... in the left margin verbatim and write the SymPy verify_code."
    )
    raw_s1 = await _llm_chat(
        client,
        STAGE1_COMBINED_PROMPT,
        s1_user_msg,
        images=[raw_b64_image],
        max_tokens=4096,
        json_mode=True,
        thinking_level="LOW",
        stage_label="Gemini Stage 1+1.5",
        raise_on_error=True,
    )
    transcription, initial_verify_code = _parse_stage1_combined(raw_s1)
    complexity = _estimate_complexity(transcription)
    print(f"--> Stage 1 transcription (complexity={complexity}):\n", transcription)

    # Execute SymPy verification immediately (with 1 self-healing retry if script errors)
    verification_out = await _run_stage15(client, transcription, initial_code=initial_verify_code)
    if verification_out:
        print("--> Stage 1.5 Python verification:\n", verification_out)
    else:
        print("--> Stage 1.5: Skipped (conceptual or non-executable)")

    # STAGE 1.75: Zoom-Verify on the FIRST MISMATCH to eliminate OCR false alarms
    checked_zoom: Set[int] = set()
    confirmed_bad_id: Optional[int] = None
    while orig_img is not None and lines and verification_out and len(checked_zoom) < 2:
        bad_id = _find_first_mismatch_line(verification_out)
        if bad_id is None or bad_id in checked_zoom:
            break
        checked_zoom.add(bad_id)

        if _can_skip_zoom(lines, transcription, bad_id):
            print(f"--> Dual-OCR exact agreement on Line [{bad_id}]; early-exiting.")
            confirmed_bad_id = bad_id
            break

        updated, changed = await _zoom_verify_single_line(client, orig_img, lines, transcription, bad_id)
        if not changed:
            print(f"--> Zoom confirmed Line [{bad_id}] error; early-exiting.")
            confirmed_bad_id = bad_id
            break

        new_ver = await _run_stage15(client, updated)
        if new_ver and _line_is_match(new_ver, bad_id):
            transcription, verification_out = updated, new_ver
            print(f"--> Zoom fixed OCR on Line [{bad_id}] -> MATCH!")
        else:
            if new_ver:
                transcription, verification_out = updated, new_ver
            confirmed_bad_id = _find_first_mismatch_line(verification_out) or bad_id
            print(f"--> Confirmed error on Line [{confirmed_bad_id}]; early-exiting.")
            break

    if confirmed_bad_id is None:
        remaining_bad = _find_first_mismatch_line(verification_out)
        if remaining_bad is not None and (remaining_bad in checked_zoom or orig_img is None or not lines):
            confirmed_bad_id = remaining_bad

    # EARLY EXIT: Error proven by SymPy + Zoom-Verify -> fast Stage 2 JSON
    if confirmed_bad_id is not None:
        content = await _run_stage2(
            client, transcription, verification_out, confirmed_error_id=confirmed_bad_id, language=language
        )
        return content, (_filter_verification_for_error(verification_out, confirmed_bad_id) or verification_out)

    # RECHECK R1: Cover any missing/skipped step lines before declaring clean
    if verification_out and not _all_step_lines_matched(transcription, verification_out):
        missing_ids = _missing_step_lines(transcription, verification_out)
        if missing_ids:
            r1_ver = await _run_stage15(
                client,
                transcription,
                extra_instruction=f"Cover ALL step lines including {missing_ids} and the final answer.",
            )
            if r1_ver:
                verification_out = r1_ver
                r1_bad = _find_first_mismatch_line(verification_out)
                if r1_bad is not None:
                    if not _can_skip_zoom(lines, transcription, r1_bad):
                        updated, changed = await _zoom_verify_single_line(client, orig_img, lines, transcription, r1_bad)
                        if changed:
                            r1_re = await _run_stage15(client, updated)
                            if r1_re:
                                transcription, verification_out = updated, r1_re
                    final_bad = _find_first_mismatch_line(verification_out)
                    if final_bad is not None:
                        content = await _run_stage2(
                            client, transcription, verification_out, confirmed_error_id=final_bad, language=language
                        )
                        return content, (_filter_verification_for_error(verification_out, final_bad) or verification_out)

    # PARALLEL ZERO-ERROR RECHECK (R2a Visual + R2b Adversarial Logic concurrently)
    async def _confirm_zero_error(default_subject: str = "General", default_topic: str = "General") -> Tuple[str, str]:
        nonlocal transcription, verification_out
        run_r2b = _needs_logic_recheck(transcription, verification_out)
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
            ocr_id = r2a.get("ocr_autocorrected_line_id")
            logic_id = r2a.get("logical_error_line_id")
            reason = str(r2a.get("reason") or "")
            if isinstance(ocr_id, int) and ocr_id >= 2:
                updated, changed = await _zoom_verify_single_line(client, orig_img, lines, transcription, ocr_id)
                if changed:
                    transcription = updated
                    new_ver = await _run_stage15(client, transcription)
                    if new_ver:
                        verification_out = new_ver
                        new_bad = _find_first_mismatch_line(verification_out)
                        if new_bad is not None:
                            content = await _run_stage2(
                                client, transcription, verification_out, confirmed_error_id=new_bad, recheck_reason=reason, language=language
                            )
                            return content, (_filter_verification_for_error(verification_out, new_bad) or verification_out)
            if isinstance(logic_id, int) and logic_id >= 2:
                content = await _run_stage2(
                    client, transcription, verification_out, confirmed_error_id=logic_id, recheck_reason=reason, language=language
                )
                return content, (_filter_verification_for_error(verification_out, logic_id) or verification_out)

        if r2b and not r2b.get("confirmed_clean", True):
            err_id = r2b.get("error_line_id")
            reason = str(r2b.get("reason") or "")
            if isinstance(err_id, int) and err_id >= 2:
                content = await _run_stage2(
                    client, transcription, verification_out, confirmed_error_id=err_id, recheck_reason=reason, language=language
                )
                return content, (_filter_verification_for_error(verification_out, err_id) or verification_out)

        audit_tag = (
            "Recheck Audit: CONFIRMED CLEAN (visual + symbolic + logical audit passed)"
            if run_r2b
            else "Recheck Audit: CONFIRMED CLEAN (visual + full symbolic verification passed)"
        )
        return _make_clean_json(subj, top), (f"{verification_out}\n{audit_tag}".strip() if verification_out else audit_tag)

    if _all_step_lines_matched(transcription, verification_out):
        return await _confirm_zero_error()

    content = await _run_stage2(client, transcription, verification_out, language=language)
    parsed = _try_parse_llm_json(content)
    if parsed and parsed.get("has_error"):
        return content, verification_out

    return await _confirm_zero_error(
        default_subject=(parsed or {}).get("subject") or "General",
        default_topic=(parsed or {}).get("topic") or "General",
    )


def normalize_text(val: str) -> str:
    return _RE_WS.sub("", val.strip().lower())


def _clean_math_input(expr_str: str) -> str:
    s = _RE_TRAILING_C.sub("", expr_str.strip()).translate(_MATH_CHAR_MAP)
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "").replace("\\cdot", "*")
    s = _RE_LATEX_FRAC.sub(r"((\1)/(\2))", s)
    s = _RE_LATEX_FUNC.sub(r"\1", s)
    s = _RE_INV_TRIG_PAREN.sub(lambda m: f"a{m.group(1)}(", s)
    s = _RE_INV_TRIG_ARG.sub(lambda m: f"a{m.group(1)}({m.group(2)})", s)
    return _RE_ABS_BARS.sub(r"Abs(\1)", s).strip()


def _try_numeric_unit_match(user_ans: str, expected_ans: str) -> bool:
    mu, me = _RE_NUM_UNIT.match(user_ans), _RE_NUM_UNIT.match(expected_ans)
    if not (mu and me) or _RE_WS.sub("", mu.group(2).lower()) != _RE_WS.sub("", me.group(2).lower()):
        return False
    try:
        u_val, e_val = float(sp.sympify(mu.group(1)).evalf()), float(sp.sympify(me.group(1)).evalf())
        return abs(u_val - e_val) <= max(1e-3, 1e-3 * abs(e_val))
    except Exception:
        return False


def try_sympy_check(user_ans: str, expected_ans: str) -> Optional[bool]:
    if _try_numeric_unit_match(user_ans, expected_ans):
        return True
    try:
        u, e = _clean_math_input(user_ans), _clean_math_input(expected_ans)
        if not u or not e:
            return False
        u_expr = parse_expr(u, local_dict=SYMPY_LOCALS, transformations=CALC_TRANSFORMS)
        e_expr = parse_expr(e, local_dict=SYMPY_LOCALS, transformations=CALC_TRANSFORMS)
        if sp.simplify(u_expr - e_expr) == 0:
            return True
        if u_expr.is_number and e_expr.is_number:
            u_num, e_num = complex(u_expr.evalf()), complex(e_expr.evalf())
            if abs(u_num.imag) < 1e-4 and abs(e_num.imag) < 1e-4:
                return abs(u_num.real - e_num.real) <= max(0.015, 0.015 * abs(e_num.real))
        syms = sorted(u_expr.free_symbols | e_expr.free_symbols, key=lambda s: s.name)
        if 1 <= len(syms) <= 4:
            checked = 0
            for pool in ((0.37, 0.61, 0.79, 0.23), (2.41, 3.19, 4.07, 5.23), (1.73, 2.89, 3.71, 4.63), (-0.41, 0.59, -0.73, 0.29)):
                subs_map = {sym: pool[i] for i, sym in enumerate(syms)}
                try:
                    uv, ev = complex(u_expr.subs(subs_map).evalf()), complex(e_expr.subs(subs_map).evalf())
                    if abs(uv.imag) > 1e-4 or abs(ev.imag) > 1e-4:
                        continue
                    if abs(uv.real - ev.real) > max(1e-3, 1e-3 * abs(ev.real)):
                        return False
                    checked += 1
                    if checked == 2:
                        return True
                except Exception:
                    continue
        return False
    except Exception:
        return None


def grade_single_answer(problem: dict, user_ans: str) -> Tuple[bool, str]:
    if not user_ans.strip():
        return False, "Enter an answer before checking."
    norm_user = normalize_text(user_ans)
    for expected in [problem["expected_answer"]] + problem.get("accepted_answers", []):
        if expected and (norm_user == normalize_text(expected) or try_sympy_check(user_ans, expected) is True):
            return True, ""
    return False, problem.get("hint", "Check your calculation and try again.")


def _grade_pair(row_dict: dict, problems: list, answer_1: str, answer_2: str):
    q1_ok, q1_hint = grade_single_answer(problems[0], answer_1)
    q2_ok, q2_hint = grade_single_answer(problems[1], answer_2)
    q1_attempts = row_dict.get("q1_attempts", 0) + (0 if row_dict.get("q1_solved") else 1)
    q2_attempts = row_dict.get("q2_attempts", 0) + (0 if row_dict.get("q2_solved") else 1)
    return q1_ok, q1_hint, q2_ok, q2_hint, q1_attempts, q2_attempts


def _merge_stacked_fractions(boxes: list) -> list:
    if len(boxes) < 2:
        return [{"ymin": b["ymin"], "xmin": b["xmin"], "ymax": b["ymax"], "xmax": b["xmax"], "parts": [b], "stacked": False} for b in boxes]
    heights = sorted(max(1, b["ymax"] - b["ymin"]) for b in boxes)
    med_h = float(heights[len(heights) // 2])
    max_gap, max_stack_h = max(10, round(med_h * 0.85)), max(45, round(med_h * 2.6))
    items = [
        {"ymin": b["ymin"], "xmin": b["xmin"], "ymax": b["ymax"], "xmax": b["xmax"], "parts": [b], "stacked": False}
        for b in sorted(boxes, key=lambda x: (x["ymin"], x["xmin"]))
    ]
    changed = True
    while changed:
        changed, best_pair, best_score = False, None, None
        for i, top in enumerate(items):
            top_w = max(1, top["xmax"] - top["xmin"])
            if top_w > 450 or "=" in _RE_LEAD_EQ.sub("", " ".join(p["text"] for p in sorted(top["parts"], key=lambda p: p["xmin"]))):
                continue
            for j in range(i + 1, len(items)):
                bot = items[j]
                gap = bot["ymin"] - top["ymax"]
                if gap > max_gap:
                    break
                if gap < -4 or (top["stacked"] and bot["stacked"]):
                    continue
                bot_w = max(1, bot["xmax"] - bot["xmin"])
                if bot_w > 450:
                    continue
                bot_text = " ".join(p["text"] for p in sorted(bot["parts"], key=lambda p: p["xmin"]))
                if _RE_LINE_START.match(bot_text) or "=" in bot_text:
                    continue
                x_ratio = (min(top["xmax"], bot["xmax"]) - max(top["xmin"], bot["xmin"])) / min(top_w, bot_w)
                centered = abs(((top["xmin"] + top["xmax"]) - (bot["xmin"] + bot["xmax"])) / 2) <= max(top_w, bot_w) * 0.35
                combined_h = max(top["ymax"], bot["ymax"]) - min(top["ymin"], bot["ymin"])
                if x_ratio >= 0.50 and centered and combined_h <= max_stack_h:
                    score = (gap, -x_ratio)
                    if best_score is None or score < best_score:
                        best_score, best_pair = score, (i, j)
        if best_pair is not None:
            i, j = best_pair
            a, b = items[i], items[j]
            items[i] = {
                "ymin": min(a["ymin"], b["ymin"]), "xmin": min(a["xmin"], b["xmin"]),
                "ymax": max(a["ymax"], b["ymax"]), "xmax": max(a["xmax"], b["xmax"]),
                "parts": a["parts"] + b["parts"], "stacked": True,
            }
            items.pop(j)
            changed = True
    return items


def detect_lines_ocr(image_path: Path):
    engine = _get_ocr_engine()
    with Image.open(image_path) as im:
        w, h = im.size
    try:
        res = engine(str(image_path))
    except Exception as err:
        print("--> RapidOCR warning:", err)
        return []

    raw_items = []
    if res is not None:
        if hasattr(res, "boxes") and hasattr(res, "txts") and res.boxes is not None and res.txts:
            raw_items = list(zip(res.boxes, res.txts))
        elif isinstance(res, tuple) and res and res[0]:
            raw_items = [(item[0], item[1]) for item in res[0] if len(item) >= 2]

    raw_boxes = []
    for poly, text in raw_items:
        xs, ys = [float(pt[0]) for pt in poly], [float(pt[1]) for pt in poly]
        xmin, xmax = max(0, min(1000, round(min(xs) / max(1, w) * 1000))), max(0, min(1000, round(max(xs) / max(1, w) * 1000)))
        ymin, ymax = max(0, min(1000, round(min(ys) / max(1, h) * 1000))), max(0, min(1000, round(max(ys) / max(1, h) * 1000)))
        clean_text = str(text).strip()
        if xmax > xmin and ymax > ymin and clean_text:
            raw_boxes.append({"ymin": ymin, "xmin": xmin, "ymax": ymax, "xmax": xmax, "text": clean_text})

    grouped_boxes = _merge_stacked_fractions(raw_boxes)
    grouped_boxes.sort(key=lambda b: (b["ymax"] - b["ymin"]), reverse=True)

    rows = []
    for b in grouped_boxes:
        b_h, b_mid = max(1, b["ymax"] - b["ymin"]), (b["ymin"] + b["ymax"]) / 2
        best_row, best_overlap = None, 0.0
        for r in rows:
            overlap = min(r["ymax"], b["ymax"]) - max(r["ymin"], b["ymin"])
            ratio = overlap / min(b_h, max(1, r["ymax"] - r["ymin"]))
            if (ratio >= 0.35 or (r["ymin"] <= b_mid <= r["ymax"] and overlap > 0)) and ratio > best_overlap:
                best_overlap, best_row = ratio, r
        if best_row is not None:
            best_row["parts"].extend(b["parts"])
            best_row["ymin"], best_row["xmin"] = min(best_row["ymin"], b["ymin"]), min(best_row["xmin"], b["xmin"])
            best_row["ymax"], best_row["xmax"] = max(best_row["ymax"], b["ymax"]), max(best_row["xmax"], b["xmax"])
        else:
            rows.append({"ymin": b["ymin"], "xmin": b["xmin"], "ymax": b["ymax"], "xmax": b["xmax"], "parts": list(b["parts"])})

    rows.sort(key=lambda r: r["ymin"])
    merged = []
    for r in rows:
        if merged:
            prev = merged[-1]
            overlap = min(prev["ymax"], r["ymax"]) - max(prev["ymin"], r["ymin"])
            if overlap / max(1, min(prev["ymax"] - prev["ymin"], r["ymax"] - r["ymin"])) >= 0.40:
                prev["parts"].extend(r["parts"])
                prev["ymin"], prev["xmin"] = min(prev["ymin"], r["ymin"]), min(prev["xmin"], r["xmin"])
                prev["ymax"], prev["xmax"] = max(prev["ymax"], r["ymax"]), max(prev["xmax"], r["xmax"])
                continue
        merged.append(r)

    result, next_id = [], 1
    for r in merged:
        row_text = " ".join(p["text"] for p in sorted(r["parts"], key=lambda p: p["xmin"])).strip()
        if not row_text or ((r["xmax"] - r["xmin"]) < 30 and (r["ymax"] - r["ymin"]) < 22 and not _RE_ALNUM.search(row_text)):
            continue
        result.append({"id": next_id, "ymin": r["ymin"], "xmin": r["xmin"], "ymax": r["ymax"], "xmax": r["xmax"], "text": row_text})
        next_id += 1
    return result


def draw_numbered_boxes(img: Image.Image, lines: list) -> Image.Image:
    w, h = img.size
    if lines:
        pad_x, pad_y = round(w * 0.02), round(h * 0.02)
        cx1 = max(0, min(round(ln["xmin"] * w / 1000) for ln in lines) - pad_x)
        cy1 = max(0, min(round(ln["ymin"] * h / 1000) for ln in lines) - pad_y)
        cx2 = min(w, max(round(ln["xmax"] * w / 1000) for ln in lines) + pad_x)
        cy2 = min(h, max(round(ln["ymax"] * h / 1000) for ln in lines) + pad_y)
        cropped = img.crop((cx1, cy1, cx2, cy2))
    else:
        cx1, cy1, cropped = 0, 0, img.copy()

    cropped = ImageEnhance.Sharpness(ImageOps.autocontrast(cropped, cutoff=1)).enhance(1.4)
    cw, ch = cropped.size
    margin, font_size = max(72, round(cw * 0.07)), max(22, round(ch * 0.026))
    border_w, line_w, pad = max(4, round(cw * 0.004)), max(1, round(ch * 0.0015)), max(3, round(font_size * 0.18))

    base = Image.new("RGBA", (cw + margin, ch), (255, 255, 255, 255))
    base.paste(cropped.convert("RGBA"), (margin, 0))
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()

    for line in lines:
        y1, y2 = max(0, round(line["ymin"] * h / 1000) - cy1 - 2), min(ch, round(line["ymax"] * h / 1000) - cy1 + 2)
        if line["id"] % 2 == 1:
            draw.rectangle([margin, y1, cw + margin, y2], fill=(0, 175, 255, 22))
        draw.line([(margin, y2), (cw + margin, y2)], fill=(0, 150, 220, 70), width=line_w)
        draw.rectangle([margin - border_w - 4, y1, margin - 3, y2], fill=(0, 150, 220, 255))
        tag = f"[{line['id']}]"
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx, ty = max(4, (margin - border_w - 8 - tw) // 2), max(2, min(ch - th - 4, (y1 + y2) // 2 - th // 2))
        bx1, by1, bx2, by2 = draw.textbbox((tx, ty), tag, font=font)
        draw.rectangle([bx1 - pad, by1 - pad, bx2 + pad, by2 + pad], fill=(0, 190, 245, 255))
        draw.text((tx, ty), tag, fill=(0, 0, 0, 255), font=font)

    return Image.alpha_composite(base, overlay).convert("RGB")


def resolve_error_bbox(result: dict, lines: list):
    if not lines:
        return None
    by_id = {ln["id"]: ln for ln in lines}
    raw_ids = result.get("error_line_ids")
    if raw_ids is None and result.get("error_line_id") is not None:
        raw_ids = [result["error_line_id"]]
    if isinstance(raw_ids, (int, str)):
        raw_ids = [raw_ids]

    picked = []
    if isinstance(raw_ids, list):
        for item in raw_ids:
            for num in re.findall(r"\d+", str(item)):
                idx = int(num)
                if idx in by_id and by_id[idx] not in picked:
                    picked.append(by_id[idx])

    if not picked and result.get("error_line_transcription"):
        raw_target = str(result["error_line_transcription"])
        target = normalize_text(raw_target)
        if target:
            picked = [ln for ln in lines if normalize_text(ln["text"]) == target or (len(target) >= 4 and target in normalize_text(ln["text"]))]
        if not picked:
            t_tokens = set(_RE_ALNUM_TOKENS.findall(raw_target.lower()))
            best_ln, best_score = None, 0.0
            for ln in lines:
                l_tokens = set(_RE_ALNUM_TOKENS.findall(ln["text"].lower()))
                if l_tokens and t_tokens:
                    score = len(t_tokens & l_tokens) / max(len(t_tokens), len(l_tokens))
                    if score > best_score:
                        best_score, best_ln = score, ln
            if best_ln and best_score >= 0.35:
                picked = [best_ln]

    if not picked:
        return None
    return [
        max(0, min(p["ymin"] for p in picked) - 4),
        max(0, min(p["xmin"] for p in picked) - 4),
        min(1000, max(p["ymax"] for p in picked) + 4),
        min(1000, max(p["xmax"] for p in picked) + 4),
    ]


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


def _normalize_latex_segment(expr: str) -> str:
    s = _RE_WS.sub(" ", expr.replace("\\\\", "\\")).strip()
    s = s.replace("**", "^").replace("<=", r" \le ").replace(">=", r" \ge ").replace("!=", r" \neq ").replace("+/-", r" \pm ").replace("+-", r" \pm ")
    s = _replace_call(_replace_call(s, "sqrt", lambda inner: f"\\sqrt{{{inner}}}"), "Abs", lambda inner: f"\\left|{inner}\\right|")
    for pat, rep in (
        (r"\b(?:asin|arcsin)\b", r"\\sin^{-1}"), (r"\b(?:acos|arccos)\b", r"\\cos^{-1}"),
        (r"\b(?:atan|arctan)\b", r"\\tan^{-1}"), (r"\b(?:acot|arccot)\b", r"\\cot^{-1}"),
        (r"\b(?:asec|arcsec)\b", r"\\sec^{-1}"), (r"\b(?:acsc|arccsc)\b", r"\\csc^{-1}"),
    ):
        s = re.sub(pat, rep, s)
    s = re.sub(r"(?<=\d)\s*\*\s*(?=\d)", r" \\times ", s)
    s = re.sub(r"(?<=\d)\s*\*\s*(?=[a-zA-Z\\(])", "", s)
    s = re.sub(r"(?<=[a-zA-Z\)])\s*\*\s*(?=[a-zA-Z\\(])", r" \\cdot ", s)
    return _RE_WS.sub(" ", re.sub(r"-\s*-\s*", "+ ", re.sub(r"\+\s*-\s*", "- ", s))).strip()


def _polish_prose_math_terms(segment: str) -> str:
    parts = re.split(r"(\$[^$]+?\$)", segment)
    for idx, p in enumerate(parts):
        if not (p.startswith("$") and p.endswith("$")):
            parts[idx] = _RE_PROSE_ARC_FUNC.sub(lambda m: f"$\\{m.group(1).lower()}^{{-1}}$", p)
    return "".join(parts)


def format_readable_math(text: str) -> str:
    if not text:
        return ""
    out = []
    for part in _RE_CODE_SPLIT.split(_RE_WS.sub(" ", text).strip()):
        if part.startswith("`"):
            out.append(part)
            continue
        seg = _polish_prose_math_terms(_RE_DOUBLE_DOLLAR.sub(r"$\1$", _RE_BLOCK_BRACKET_TEX.sub(r"$\1$", _RE_INLINE_PAREN_TEX.sub(r"$\1$", part))))
        if "$" in seg:
            out.append(_RE_SINGLE_DOLLAR.sub(lambda m: f"${_normalize_latex_segment(m.group(1))}$", seg))
            continue
        prefix_m = _RE_PROMPT_PREFIX.match(seg)
        if prefix_m and (_RE_MATH_SIGNAL.search(prefix_m.group(2)) or "/" in prefix_m.group(2)):
            trail = "." if seg.endswith(".") else ""
            out.append(f"{prefix_m.group(1)} ${_normalize_latex_segment(prefix_m.group(2).rstrip('.'))}${trail}")
            continue
        out.append(f"${_normalize_latex_segment(seg)}$" if _RE_MATH_SIGNAL.search(seg) else seg)
    return "".join(out)


def _sanitize_practice_problems(raw_problems) -> list:
    if not isinstance(raw_problems, list):
        return []
    return [
        {
            "id": p.get("id", i + 1),
            "question": format_readable_math(str(p.get("question") or "").strip()),
            "answer_format_hint": format_readable_math(str(p.get("answer_format_hint") or "").strip()),
            "hint": format_readable_math(str(p.get("hint") or "Double-check your steps and try again.").strip()),
            "expected_answer": str(p.get("expected_answer") or "").strip(),
            "accepted_answers": [str(a).strip() for a in (p.get("accepted_answers") or []) if str(a).strip()],
        }
        for i, p in enumerate(raw_problems)
        if isinstance(p, dict)
    ]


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
    if raw_bytes.lstrip()[:20].lower().startswith((b"<!doctype", b"<html", b"{")):
        raise HTTPException(status_code=400, detail="Invalid image upload: received HTML/JSON instead of an image file.")
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.load()
        try:
            img = ImageOps.exif_transpose(img)
        except Exception:
            pass
        return img.convert("RGB")
    except Exception as pil_err:
        raise HTTPException(status_code=400, detail=f"Invalid image upload: {pil_err} (name={orig_filename!r})")


def _prepare_upload_and_ocr(raw_bytes: bytes, session_id: str, orig_filename: str = "", run_ocr: bool = True):
    img = _decode_image_bytes(raw_bytes, orig_filename)
    filename = f"{session_id}.jpg"
    img_path = UPLOAD_DIR / filename
    img.save(img_path, format="JPEG", quality=88)
    if not run_ocr:
        return img, filename, [], ""
    lines = detect_lines_ocr(img_path)
    ai_img = draw_numbered_boxes(img, lines) if lines else img.copy()
    if max(ai_img.size) > MAX_FULL_IMAGE_DIM:
        ai_img.thumbnail((MAX_FULL_IMAGE_DIM, MAX_FULL_IMAGE_DIM), _RESAMPLE_LANCZOS)
    ai_buf = io.BytesIO()
    ai_img.save(ai_buf, format="JPEG", quality=88)
    return img, filename, lines, base64.b64encode(ai_buf.getvalue()).decode("utf-8")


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
    for line in ("y = (3x^2 + 1)^4", "dy/dx = 4(3x^2 + 1)^3 * d/dx(3x^2 + 1)", "dy/dx = 4(3x^2 + 1)^3 * (3x)", "dy/dx = 12x(3x^2 + 1)^3"):
        draw.text((130, y_pos), line, fill=(28, 36, 56), font=font)
        y_pos += 135
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "primary_model": GEMINI_MODEL_PRIMARY,
        "cascade": GEMINI_MODEL_CASCADE,
        "api_key_configured": bool(GEMINI_API_KEY or os.getenv("GEMINI_API_KEY", "").strip()),
    }


@app.get("/api/sample")
def get_sample_sheet():
    for candidate in ("sample.jpeg", "sample.jpg", "sample.png", "test2.jpeg"):
        p = BASE_DIR / candidate
        if p.exists():
            return Response(content=p.read_bytes(), media_type="image/png" if p.suffix == ".png" else "image/jpeg")
    return Response(content=_generate_fallback_sample_jpeg(), media_type="image/jpeg")


@app.post("/api/check")
async def check_work(file: UploadFile = File(...), language: str = Form("en-GB")):
    session_id = str(uuid.uuid4())
    raw_bytes = await file.read()
    cache_key = (hashlib.sha256(raw_bytes).hexdigest(), language)
    cached = _cache_get(cache_key)

    if cached is not None:
        _, filename, _, _ = await asyncio.to_thread(_prepare_upload_and_ocr, raw_bytes, session_id, file.filename or "", False)
        lines, raw_text, verification_out = cached
        print("--> Cache HIT! Returned instant verified result.")
    else:
        img, filename, lines, b64 = await asyncio.to_thread(_prepare_upload_and_ocr, raw_bytes, session_id, file.filename or "", True)
        print("--> RapidOCR detected lines:", [(ln["id"], ln["text"]) for ln in lines])
        user_msg = (
            f"This handwritten solution has {len(lines)} lines labeled [1] through [{len(lines)}] in the left margin."
            if lines
            else "Read the handwritten solution carefully and verify every step."
        )
        raw_text, verification_out = await call_cloud_llm(user_msg, b64, orig_img=img, lines=lines, language=language)
        if _try_parse_llm_json(raw_text) is not None:
            _cache_put(cache_key, (lines, raw_text, verification_out))

    result = parse_llm_json(raw_text)
    has_error = bool(result.get("has_error", False))
    error_bbox = resolve_error_bbox(result, lines) if has_error else None
    practice_problems = _sanitize_practice_problems(result.get("practice_problems")) if has_error else []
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
            "error_bbox_json": json.dumps(error_bbox) if error_bbox else None,
            "error_bbox": json.dumps(error_bbox) if error_bbox else None,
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
        "error_bbox": error_bbox,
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

        q1_ok, q1_hint, q2_ok, q2_hint, q1_attempts, q2_attempts = _grade_pair(row_dict, problems, req.answer_1, req.answer_2)
        both_correct = q1_ok and q2_ok
        mastery_updated, already_unlocked = False, bool(row_dict.get("unlocked"))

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
        f"Language: {_lang_directive(req.language)}\nGenerate 2 fresh, short, single-line practice problems and output ONLY valid JSON."
    )
    raw_content = await _llm_chat(
        _get_http_client(), DRILL_PROMPT, user_prompt,
        max_tokens=4096, json_mode=True, thinking_level="LOW",
        stage_label="Gemini drill generation", raise_on_error=True,
    )
    parsed = _try_parse_json_with_key(raw_content, "practice_problems")
    problems = _sanitize_practice_problems(parsed.get("practice_problems") if parsed else [])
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

        q1_ok, q1_hint, q2_ok, q2_hint, q1_attempts, q2_attempts = _grade_pair(drill, problems, req.answer_1, req.answer_2)
        both_correct, gain = q1_ok and q2_ok, 0.0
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
    STATIC_DIR = BASE_DIR / "static"
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="frontend")