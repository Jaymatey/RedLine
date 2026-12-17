import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import rough from "roughjs";
import * as math from "mathjs";
import {
  AlertCircle,
  BookOpen,
  Calculator,
  Check,
  CheckCircle2,
  ChevronDown,
  Contrast,
  Download,
  Eye,
  Focus,
  Globe,
  GripHorizontal,
  Lightbulb,
  Loader2,
  Lock,
  Moon,
  Printer,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Sun,
  Target,
  Terminal,
  Trophy,
  Type,
  Unlock,
  Upload,
  Volume2,
  VolumeX,
  X,
  XCircle,
  Zap,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { LANGUAGES, getLangMeta, getTranslator } from "./i18n";

const API = (
  import.meta.env.VITE_API_URL ?? (import.meta.env.DEV ? "http://127.0.0.1:8000" : "")
).replace(/\/$/, "");

/* Consistent, polished English copy across every visible tag, button, and message */
const POLISHED_EN_BASE = {
  brandTag: "Learn by Fixing",
  tabCheck: "Check Work",
  tabMastery: "Mastery",
  dyslexiaBtn: "Dyslexia",
  audio: "Read",
  readAloud: "Read aloud",
  stopAudio: "Stop",
  accessibility: "Display & Reading",
  highContrast: "High Contrast",
  highContrastDesc: "Colourblind-safe palette & sharper borders",
  textSize: "Text Size",
  autoRead: "Auto-read results",
  calculator: "Scientific Calculator",
  solutionSheet: "Solution Sheet",
  upload: "Upload",
  replace: "Replace",
  spotlight: "Spotlight flagged line",
  checkWork: "Check Solution",
  checking: "Analyzing...",
  recheckingFix: "Re-verifying fix for",
  step1: "Reading handwriting",
  step2: "Verifying with SymPy",
  step3: "Crafting targeted drills",
  dropTitle: "Drop your handwritten solution",
  dropSub: "PNG, JPG, or HEIC — click to browse or paste with",
  trySample: "Try Sample Sheet",
  loadingSample: "Loading sample...",
  activeRecall: "Active Recall",
  twoToUnlock: "Solve 2 to unlock",
  unlocked: "Unlocked",
  guidePill: "Learn by Fixing",
  guideDesc:
    "Pinpoint the exact line where your reasoning breaks—then earn the breakdown by mastering the rule.",
  g1Title: "1. Precision RedLine",
  g1Desc:
    "Every handwritten step is verified symbolically with SymPy to underline the exact first mistake.",
  g2Title: "2. Prove the Concept",
  g2Desc:
    "Complete two focused, spoiler-free drills testing the same rule with fresh numbers.",
  g3Title: "3. Lock In Mastery",
  g3Desc:
    "Unlock the concise diagnosis, track recurring error patterns, and drill weak spots before exams.",
  cleanTitle: "Every step verified",
  cleanDesc:
    "Symbolic verification and a second-pass visual audit confirmed zero mistakes across your solution.",
  fixVerifiedTitle: "Fix verified!",
  fixVerifiedDesc:
    "Your revised solution passed every check—this mistake is officially behind you.",
  sympyLog: "Symbolic Verification Proof",
  stepsWord: "steps",
  flaggedLine: "Line",
  mistakeStrip:
    "Solve both targeted drills below to unlock the exact breakdown of what went wrong.",
  insertInto: "Insert into Answer",
  format: "Format",
  typeAnswer: "Enter answer",
  preview: "Preview",
  correct: "Verified correct",
  tryAgain: "Not quite yet",
  hint: "Hint",
  verifyBoth: "Verify Answers & Unlock Breakdown",
  grading: "Checking answers...",
  mistakeUnlocked: "Breakdown Unlocked",
  dupNote: "You have already mastered this exact mistake—mastery score unchanged.",
  rewrotePrompt: "Rewrote your solution cleanly on paper?",
  uploadFix: "Re-verify Fix",
  mistakesResolved: "Mistakes Mastered",
  avgMastery: "Average Mastery",
  trackedPatterns: "Tracked Skills",
  skillMastery: "Skill Mastery",
  practiseWeakest: "Drill Weakest Skill",
  generating: "Generating drill...",
  exportLog: "Print Study Sheet",
  noMistakesYet:
    "No error patterns tracked yet. Check a handwritten solution to build your personalised mastery profile.",
  fixedLabel: "Resolved",
  masteryWord: "mastery",
  loading: "Loading...",
  drillBtn: "Drill",
  archiveTitle: "Resolved Archive",
  archiveHint: "Select any entry to inspect the annotated sheet",
  archiveEmpty:
    "Unlocked breakdowns will appear here so you can review them before exams.",
  mastered: "Mastered",
  improving: "Improving",
  needsPractice: "Focus Area",
  printTitle: "RedLine — Personal Exam Review Sheet",
  answer: "Answer",
  skillDrill: "Targeted Drill",
  currentMastery: "Current mastery",
  gradingDrill: "Checking drill...",
  submitDrill: "Submit Drill",
  drillComplete: "Drill Mastered",
  done: "Done",
  unlockedExplanation: "Verified Breakdown",
};

const POLISHED_EN_US = {
  ...POLISHED_EN_BASE,
  highContrastDesc: "Colorblind-safe palette & sharper borders",
  noMistakesYet:
    "No error patterns tracked yet. Check a handwritten solution to build your personalized mastery profile.",
};

const DOWNLOAD_LABELS = {
  "en-GB": "Download annotated sheet",
  "en-US": "Download annotated sheet",
  "en-AU": "Download annotated sheet",
  "en-IN": "Download annotated sheet",
  "en-CA": "Download annotated sheet",
  ar: "تنزيل الصورة مع الخط الأحمر",
  "zh-CN": "下载带红线标注的图片",
  ru: "Скачать фото с красной линией",
  es: "Descargar imagen con línea roja",
  hi: "लाल रेखा वाली छवि डाउनलोड करें",
  fr: "Télécharger l'image annotée",
  de: "Markiertes Bild herunterladen",
  pt: "Transferir imagem annotada",
  id: "Unduh gambar bertanda merah",
  bn: "লাল দাগসহ ছবি ডাউনলোড করুন",
};

/* Smooth 60fps Gemini-style micro-dot crimson/pink ripple (zero expanding circles) */
function DotRippleLoader({ highContrast = false, theme = "dark", label = "" }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d", { alpha: true });
    if (!ctx) return;

    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

    const palette = highContrast
      ? [
          [255, 140, 0],
          [255, 179, 71],
          [255, 115, 0],
        ]
      : [
          [255, 45, 85],
          [255, 77, 130],
          [255, 118, 168],
          [244, 63, 94],
          [255, 158, 198],
        ];

    let rafId = 0;
    let width = 0;
    let height = 0;
    let dots = [];

    const rebuildGrid = () => {
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = rect.width;
      height = rect.height;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const spacing = 10;
      const cols = Math.ceil(width / spacing) + 2;
      const rows = Math.ceil(height / spacing) + 2;
      const offsetX = (width - (cols - 1) * spacing) / 2;
      const offsetY = (height - (rows - 1) * spacing) / 2;
      const cx = width * 0.5;
      const cy = height * 0.5;
      const maxDist = Math.hypot(cx, cy) || 1;

      const nextDots = [];
      for (let r = 0; r < rows; r++) {
        const shift = (r % 2) * (spacing * 0.5);
        for (let c = 0; c < cols; c++) {
          const x = offsetX + c * spacing + shift - spacing * 0.25;
          const y = offsetY + r * spacing;
          if (x < -3 || x > width + 3 || y < -3 || y > height + 3) continue;
          const dist = Math.hypot(x - cx, y - cy);
          const normDist = dist / maxDist;
          const seed = Math.sin(r * 12.9898 + c * 78.233) * 43758.5453;
          const frac = seed - Math.floor(seed);
          nextDots.push({
            x,
            y,
            dist,
            normDist,
            phase: frac * Math.PI * 2,
            color: palette[Math.floor(frac * palette.length)],
          });
        }
      }
      dots = nextDots;
    };

    rebuildGrid();
    const ro = new ResizeObserver(rebuildGrid);
    ro.observe(canvas);

    const start = performance.now();

    const draw = (now) => {
      const elapsed = prefersReduced ? 1.4 : (now - start) * 0.001;
      ctx.clearRect(0, 0, width, height);

      const cx = width * 0.5;
      const cy = height * 0.5;
      const breathe = 0.5 + 0.5 * Math.sin(elapsed * 1.35);
      const glowRadius = Math.max(width, height) * (0.52 + breathe * 0.08);
      const glow = ctx.createRadialGradient(cx, cy, 0, cx, cy, glowRadius);
      if (highContrast) {
        glow.addColorStop(0, `rgba(255, 140, 0, ${0.14 + breathe * 0.05})`);
        glow.addColorStop(1, "rgba(255, 140, 0, 0)");
      } else {
        glow.addColorStop(0, `rgba(255, 55, 110, ${0.15 + breathe * 0.05})`);
        glow.addColorStop(0.55, `rgba(255, 120, 172, ${0.07 + breathe * 0.03})`);
        glow.addColorStop(1, "rgba(255, 55, 95, 0)");
      }
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, width, height);

      const isLight = theme === "light";
      const minAlpha = isLight ? 0.07 : 0.055;
      const maxAlphaBoost = isLight ? 0.56 : 0.68;

      for (let i = 0; i < dots.length; i++) {
        const d = dots[i];
        const radial = Math.sin(d.dist * 0.034 - elapsed * 2.45);
        const diagonal = Math.sin(d.x * 0.013 + d.y * 0.017 - elapsed * 1.4 + d.phase * 0.25);
        const twinkle = Math.sin(elapsed * 2.0 + d.phase);

        const raw = 0.5 + 0.34 * radial + 0.11 * diagonal + 0.05 * twinkle;
        const clamped = raw < 0 ? 0 : raw > 1 ? 1 : raw;
        const smooth = clamped * clamped * (3 - 2 * clamped);
        const edgeFade = Math.max(0.2, 1 - Math.pow(d.normDist, 2.2) * 0.62);

        const alpha = (minAlpha + smooth * maxAlphaBoost) * edgeFade;
        const radius = 1.0 + smooth * 1.45;
        const [r, g, b] = d.color;

        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(d.x, d.y, radius, 0, Math.PI * 2);
        ctx.fill();
      }

      if (!prefersReduced) {
        rafId = requestAnimationFrame(draw);
      }
    };

    rafId = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, [highContrast, theme]);

  return (
    <div className="rl-ripple-overlay" aria-hidden="true">
      <canvas ref={canvasRef} className="rl-ripple-canvas" />
      {label && (
        <div className="rl-ripple-pill">
          <span className="rl-ripple-pill-dot" />
          <span>{label}</span>
        </div>
      )}
    </div>
  );
}

function TexLabel({ tex }) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex, { throwOnError: false, displayMode: false });
    } catch {
      return tex;
    }
  }, [tex]);
  return <span aria-hidden="true" dangerouslySetInnerHTML={{ __html: html }} />;
}

/* Clear, naturally paced math-to-speech conversion */
function latexExprToSpeech(expr) {
  let s = String(expr || "");
  s = s.replace(/\\displaystyle/g, "");
  s = s.replace(/\\(?:left|right|,|;|quad|qquad|!)/g, " ");
  s = s.replace(/\\frac\s*\{d([a-zA-Z])\}\s*\{d([a-zA-Z])\}/g, " d $1 by d $2 ");
  s = s.replace(/\bd([a-zA-Z])\s*\/\s*d([a-zA-Z])\b/g, " d $1 by d $2 ");
  s = s.replace(/\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}/g, " $1, over $2, ");
  s = s.replace(/\\sqrt\s*\[3\]\s*\{([^{}]+)\}/g, " cube root of $1, ");
  s = s.replace(/\\sqrt\s*\{([^{}]+)\}/g, " square root of $1, ");
  s = s.replace(/\\int/g, " integral of ");
  s = s.replace(/\\sin\^\{?-1\}?/g, " inverse sine of ");
  s = s.replace(/\\cos\^\{?-1\}?/g, " inverse cosine of ");
  s = s.replace(/\\tan\^\{?-1\}?/g, " inverse tangent of ");
  s = s.replace(/\\cot\^\{?-1\}?/g, " inverse cotangent of ");
  s = s.replace(/\\sec\^\{?-1\}?/g, " inverse secant of ");
  s = s.replace(/\\csc\^\{?-1\}?/g, " inverse cosecant of ");
  s = s.replace(/\\(sin|cos|tan|cot|sec|csc|sinh|cosh|tanh)\b/g, " $1 of ");
  s = s.replace(/\\ln\b/g, " natural log of ");
  s = s.replace(/\\log\b/g, " log of ");
  s = s.replace(/\\mu_\{?0\}?/g, " mu naught ");
  s = s.replace(/\\varepsilon_\{?0\}?|\\epsilon_\{?0\}?/g, " epsilon naught ");
  s = s.replace(/\\theta\b/g, " theta ");
  s = s.replace(/\\alpha\b/g, " alpha ");
  s = s.replace(/\\beta\b/g, " beta ");
  s = s.replace(/\\gamma\b/g, " gamma ");
  s = s.replace(/\\delta\b/g, " delta ");
  s = s.replace(/\\lambda\b/g, " lambda ");
  s = s.replace(/\\omega\b/g, " omega ");
  s = s.replace(/\\pi\b/g, " pi ");
  s = s.replace(/\\pm\b/g, " plus or minus ");
  s = s.replace(/\\le(?:q)?\b/g, " is less than or equal to ");
  s = s.replace(/\\ge(?:q)?\b/g, " is greater than or equal to ");
  s = s.replace(/\\ne(?:q)?\b/g, " is not equal to ");
  s = s.replace(/\\times|\\cdot/g, " times ");
  s = s.replace(/=/g, ", equals, ");
  s = s.replace(/\^\{?-(\d+)\}?/g, " to the power of minus $1 ");
  s = s.replace(/\^2\b|\^\{2\}/g, " squared ");
  s = s.replace(/\^3\b|\^\{3\}/g, " cubed ");
  s = s.replace(/\^\{([^{}]+)\}/g, " to the power of $1 ");
  s = s.replace(/\^(\w+)/g, " to the power of $1 ");
  s = s.replace(/_\{?(\d+)\}?/g, " sub $1 ");
  s = s.replace(/[{}()]/g, " ");
  return s.replace(/\s+/g, " ").trim();
}

function buildSpeechChunks(rawText) {
  if (!rawText) return [];
  const spoken = String(rawText)
    .replace(/\$\$([\s\S]+?)\$\$|\$([^$]+?)\$/g, (_, block, inline) =>
      ` ${latexExprToSpeech(block ?? inline)} `
    )
    .replace(/`([^`]+)`/g, " $1 ")
    .replace(/\b(?:arccot|acot)\b/gi, "inverse cotangent")
    .replace(/\b(?:arcsin|asin)\b/gi, "inverse sine")
    .replace(/\b(?:arccos|acos)\b/gi, "inverse cosine")
    .replace(/\b(?:arctan|atan)\b/gi, "inverse tangent")
    .replace(/\b(?:arcsec|asec)\b/gi, "inverse secant")
    .replace(/\b(?:arccsc|acsc)\b/gi, "inverse cosecant")
    .replace(/\s+/g, " ")
    .trim();

  if (!spoken) return [];

  const segments = spoken.match(/[^.!?;:]+[.!?;:]*/g) || [spoken];
  const chunks = [];
  for (const seg of segments) {
    const trimmed = seg.trim();
    if (!trimmed) continue;
    const lastChar = trimmed.slice(-1);
    const pauseMs =
      lastChar === "." || lastChar === "!" || lastChar === "?"
        ? 380
        : lastChar === ";" || lastChar === ":"
        ? 280
        : 220;
    const cleanText = trimmed.replace(/[;:]+$/, "").trim();
    if (cleanText) chunks.push({ text: cleanText, pauseMs });
  }
  return chunks;
}

const NOVELTY_VOICES =
  /zarvox|trinoids|bells|bubbles|whisper|albert|bad news|good news|jester|boing|cellos|organ|wobble|superstar|bahh|ralph/i;

function pickBestVoice(voices, speechLang) {
  if (!voices || !voices.length) return null;
  const target = speechLang.toLowerCase();
  const base = target.split("-")[0];

  const scored = voices
    .filter((v) => !NOVELTY_VOICES.test(v.name))
    .map((v) => {
      const vl = v.lang.toLowerCase();
      let score = 0;
      if (vl === target) score += 100;
      else if (vl.startsWith(base)) score += 60;
      else return { v, score: -1 };

      if (/enhanced|premium|natural|neural|siri/i.test(v.name)) score += 35;
      if (/daniel|serena|martha|kate|samantha|karen|moira|rishi|tessa|google/i.test(v.name)) {
        score += 20;
      }
      if (v.localService) score += 8;
      return { v, score };
    })
    .filter((x) => x.score >= 0)
    .sort((a, b) => b.score - a.score);

  return scored[0]?.v || null;
}

function MathText({ text, displayInline = true }) {
  if (!text) return null;

  const cleanText = String(text).replace(/\s+/g, " ").trim();
  const tokens = cleanText.split(/(\$\$[\s\S]+?\$\$|\$[^$]+?\$|`[^`]+`)/g);

  return (
    <>
      {tokens.map((part, idx) => {
        if (!part) return null;

        if (part.startsWith("`") && part.endsWith("`")) {
          return (
            <code key={idx} className="rl-code">
              {part.slice(1, -1)}
            </code>
          );
        }

        const isBlock = part.startsWith("$$") && part.endsWith("$$");
        const isInline = part.startsWith("$") && part.endsWith("$");

        if (isBlock || isInline) {
          const rawExpr = isBlock ? part.slice(2, -2).trim() : part.slice(1, -1).trim();
          const expr =
            displayInline && !rawExpr.startsWith("\\displaystyle")
              ? `\\displaystyle ${rawExpr}`
              : rawExpr;
          const spoken = latexExprToSpeech(rawExpr);
          let html = rawExpr;
          try {
            html = katex.renderToString(expr, {
              throwOnError: false,
              displayMode: false,
            });
          } catch {
            return (
              <span key={idx} className="rl-math-ltr">
                {rawExpr}
              </span>
            );
          }
          return (
            <span key={idx} className="rl-math-ltr">
              <span className="sr-only">{spoken}</span>
              <span aria-hidden="true" dangerouslySetInnerHTML={{ __html: html }} />
            </span>
          );
        }

        return <span key={idx}>{part}</span>;
      })}
    </>
  );
}

function AutoFitBlock({ children, watchKey }) {
  const outerRef = useRef(null);
  const innerRef = useRef(null);
  const [fit, setFit] = useState({ scale: 1, height: null });

  useLayoutEffect(() => {
    const outer = outerRef.current;
    const inner = innerRef.current;
    if (!outer || !inner) return;

    const measure = () => {
      const avail = outer.clientWidth;
      const natW = inner.scrollWidth;
      const natH = inner.offsetHeight;
      if (avail > 0 && natW > avail + 1) {
        const scale = Math.max(0.5, avail / natW);
        setFit((prev) =>
          Math.abs(prev.scale - scale) < 0.005 && prev.height === Math.ceil(natH * scale)
            ? prev
            : { scale, height: Math.ceil(natH * scale) }
        );
      } else {
        setFit((prev) =>
          prev.scale === 1 && prev.height === null ? prev : { scale: 1, height: null }
        );
      }
    };

    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(outer);
    ro.observe(inner);
    return () => ro.disconnect();
  }, [watchKey]);

  return (
    <div
      ref={outerRef}
      className="rl-autofit-outer"
      style={fit.height !== null ? { height: `${fit.height}px` } : undefined}
    >
      <div
        ref={innerRef}
        className="rl-autofit-inner"
        style={fit.scale < 1 ? { transform: `scale(${fit.scale})` } : undefined}
      >
        {children}
      </div>
    </div>
  );
}

function isSubstantialEquation(token) {
  const inner = String(token || "")
    .replace(/^\$+|\$+$/g, "")
    .replace(/\\displaystyle/g, "")
    .replace(/\\(?:left|right|quad|qquad|,|;|!)/g, "")
    .trim();
  if (!inner) return false;

  if (/^(?:\\(?:d|t)?frac\s*\{d[a-zA-Z]\}\s*\{d[a-zA-Z]\}|d[a-zA-Z]\s*\/\s*d[a-zA-Z])$/.test(inner)) {
    return false;
  }
  if (/^(?:\\[a-zA-Z]+|[a-zA-Z])(?:_\{?[a-zA-Z0-9]+\}?)?$/.test(inner)) {
    return false;
  }
  if (
    /[=<>]|\\(?:le|leq|ge|geq|neq|ne|int|sum|prod|lim|frac|dfrac|tfrac|sqrt|sin|cos|tan|cot|sec|csc|ln|log)\b/.test(
      inner
    )
  ) {
    return true;
  }
  return /[+\-*^/]/.test(inner) && inner.length >= 4;
}

function splitQuestionParts(rawQuestion) {
  const clean = String(rawQuestion || "").replace(/\s+/g, " ").trim();
  if (!clean) return { instruction: "", equation: null };

  const mathMatches = [...clean.matchAll(/\$\$[\s\S]+?\$\$|\$[^$]+?\$/g)];

  const hasProseClause = (text) =>
    /(?:,\s*|\b(?:if|when|where|given|and|or|such\s+that|assuming)\b)/i.test(text);

  const endWithSemicolon = (lead) => {
    const trimmed = lead.replace(/[:;,.–—-]+\s*$/, "").trim();
    return trimmed ? `${trimmed};` : "";
  };

  if (mathMatches.length === 1 && /^(\$\$[\s\S]+?\$\$|\$[^$]+?\$)\s*[.?!]*$/.test(clean)) {
    return isSubstantialEquation(mathMatches[0][0])
      ? { instruction: "", equation: mathMatches[0][0].trim() }
      : { instruction: clean, equation: null };
  }

  if (mathMatches.length >= 3) {
    return { instruction: clean, equation: null };
  }

  const qualifiedMatch = clean.match(
    /^([\s\S]*?\S)\s*(\$\$[\s\S]+?\$\$|\$[^$]+?\$)\s+((?:for|with\s+respect\s+to|w\.r\.t\.?|at|on|over|in\s+terms\s+of)\s+[\s\S]{1,42}?)[.?!]*$/i
  );
  if (qualifiedMatch) {
    const lead = qualifiedMatch[1].replace(/[:;,.–—-]+\s*$/, "").trim();
    const eq = qualifiedMatch[2].trim();
    const tail = qualifiedMatch[3].replace(/[.?!]+$/, "").trim();
    const tailMath = [...tail.matchAll(/\$\$[\s\S]+?\$\$|\$[^$]+?\$/g)];
    const tailHasEquation = tailMath.some((m) => isSubstantialEquation(m[0]));

    if (
      isSubstantialEquation(eq) &&
      !tailHasEquation &&
      !hasProseClause(lead) &&
      !hasProseClause(tail)
    ) {
      return {
        instruction: endWithSemicolon(`${lead} ${tail}`),
        equation: eq,
      };
    }
  }

  const trailingMatch = clean.match(/^([\s\S]*?\S)\s*(\$\$[\s\S]+?\$\$|\$[^$]+?\$)\s*[.?!]*$/);
  if (trailingMatch) {
    const lead = trailingMatch[1];
    const eq = trailingMatch[2].trim();
    const leadClean = lead.replace(/[:;,.–—-]+\s*$/, "").trim();
    if (
      isSubstantialEquation(eq) &&
      !hasProseClause(leadClean) &&
      !/\b(?:is|are|was|were)\s*$/i.test(leadClean)
    ) {
      return {
        instruction: endWithSemicolon(leadClean),
        equation: eq,
      };
    }
  }

  const colonMatch = clean.match(/^([^:$]{3,60}):\s*(.+)$/);
  if (colonMatch && !hasProseClause(colonMatch[1]) && /[=^/\\]/.test(colonMatch[2])) {
    return {
      instruction: endWithSemicolon(colonMatch[1]),
      equation: colonMatch[2].trim(),
    };
  }

  return { instruction: clean, equation: null };
}

function PracticeQuestion({ badge, question, speakId, speakingId, onSpeak, readLabel, textScale }) {
  const { instruction, equation } = useMemo(() => splitQuestionParts(question), [question]);

  return (
    <div className="rl-q-row">
      <div className="rl-q-body">
        <span className="rl-q-badge">{badge}</span>
        {instruction && <MathText text={instruction} displayInline={false} />}
        {equation && (
          <div className="rl-math-line">
            <AutoFitBlock watchKey={`${equation}-${textScale}`}>
              <MathText text={equation} displayInline={true} />
            </AutoFitBlock>
          </div>
        )}
      </div>
      <SpeakButton
        id={speakId}
        text={question}
        speakingId={speakingId}
        onSpeak={onSpeak}
        label={readLabel}
      />
    </div>
  );
}

function asciiToLatexPreview(raw) {
  let s = raw.trim();
  if (!s) return "";
  s = s.replace(/\*\*/g, "^").replace(/−/g, "-");
  s = s.replace(/<=/g, " \\le ").replace(/>=/g, " \\ge ").replace(/!=/g, " \\neq ");
  s = s.replace(/\b(sin|cos|tan|cot|sec|csc)\s*\^\s*\(?-1\)?/gi, (_, fn) => `\\${fn.toLowerCase()}^{-1}`);
  s = s.replace(/\b(asin|arcsin)\b/gi, "\\sin^{-1}");
  s = s.replace(/\b(acos|arccos)\b/gi, "\\cos^{-1}");
  s = s.replace(/\b(atan|arctan)\b/gi, "\\tan^{-1}");
  s = s.replace(/\b(acot|arccot)\b/gi, "\\cot^{-1}");
  s = s.replace(/\b(asec|arcsec)\b/gi, "\\sec^{-1}");
  s = s.replace(/\b(acsc|arccsc)\b/gi, "\\csc^{-1}");
  s = s.replace(/\bpi\b/gi, "\\pi");
  s = s.replace(/\bsqrt\s*\(([^()]+)\)/gi, "\\sqrt{$1}");
  s = s.replace(/\bAbs\s*\(([^()]+)\)/gi, "\\left|$1\\right|");
  s = s.replace(/\b(sin|cos|tan|cot|sec|csc|ln|log)\b/gi, "\\$1");
  s = s.replace(/\^(-?\d+(?:\.\d+)?)/g, "^{$1}");
  s = s.replace(/\*/g, " \\times ");
  return s;
}

function calcExprToLatex(raw) {
  let s = String(raw || "").trim();
  if (!s) return "";
  s = s
    .replace(/μ₀/g, "\\mu_0")
    .replace(/ε₀/g, "\\varepsilon_0")
    .replace(/kₑ/g, "k_e")
    .replace(/qₑ/g, "q_e")
    .replace(/ħ/g, "\\hbar")
    .replace(/Nₐ/g, "N_A")
    .replace(/k_B/g, "k_B")
    .replace(/mₑ/g, "m_e")
    .replace(/mₚ/g, "m_p")
    .replace(/π/g, "\\pi ")
    .replace(/×/g, " \\times ")
    .replace(/÷/g, " \\div ")
    .replace(/−/g, "-")
    .replace(/sinh⁻¹/g, "\\sinh^{-1}")
    .replace(/cosh⁻¹/g, "\\cosh^{-1}")
    .replace(/tanh⁻¹/g, "\\tanh^{-1}")
    .replace(/sin⁻¹/g, "\\sin^{-1}")
    .replace(/cos⁻¹/g, "\\cos^{-1}")
    .replace(/tan⁻¹/g, "\\tan^{-1}")
    .replace(/csc⁻¹/g, "\\csc^{-1}")
    .replace(/sec⁻¹/g, "\\sec^{-1}")
    .replace(/cot⁻¹/g, "\\cot^{-1}")
    .replace(/\b(?:asin|arcsin)\b/gi, "\\sin^{-1}")
    .replace(/\b(?:acos|arccos)\b/gi, "\\cos^{-1}")
    .replace(/\b(?:atan|arctan)\b/gi, "\\tan^{-1}")
    .replace(/\b(?:acsc|arccsc)\b/gi, "\\csc^{-1}")
    .replace(/\b(?:asec|arcsec)\b/gi, "\\sec^{-1}")
    .replace(/\b(?:acot|arccot)\b/gi, "\\cot^{-1}")
    .replace(/log₂/g, "\\log_2")
    .replace(/√\(([^()]+)\)/g, "\\sqrt{$1}")
    .replace(/∛\(([^()]+)\)/g, "\\sqrt[3]{$1}")
    .replace(/√/g, "\\sqrt{}")
    .replace(/∛/g, "\\sqrt[3]{}")
    .replace(/\b(sin|cos|tan|csc|sec|cot|sinh|cosh|tanh|ln|log)\b/g, "\\$1")
    .replace(/\bmod\b/g, " \\bmod ")
    .replace(/\^(-?\d+(?:\.\d+)?)/g, "^{$1}")
    .replace(/\*/g, " \\times ");
  return s;
}

function LiveAnswerPreview({ value, label, textScale }) {
  const trimmed = value.trim();
  if (!trimmed) return null;
  let html = "";
  try {
    html = katex.renderToString(asciiToLatexPreview(trimmed), {
      throwOnError: false,
      displayMode: false,
    });
  } catch {
    return null;
  }
  return (
    <div className="rl-preview-bar">
      <span style={{ fontSize: 11, fontWeight: 600, color: "var(--text-muted)", flexShrink: 0 }}>
        {label}
      </span>
      <div style={{ flex: 1, minWidth: 0 }}>
        <AutoFitBlock watchKey={`${trimmed}-${textScale}`}>
          <span className="rl-math-ltr" dangerouslySetInnerHTML={{ __html: html }} />
        </AutoFitBlock>
      </div>
    </div>
  );
}

function SpeakButton({ id, text, speakingId, onSpeak, label }) {
  if (!text || typeof window === "undefined" || !("speechSynthesis" in window)) return null;
  const isPlaying = speakingId === id;
  return (
    <button
      type="button"
      onClick={() => onSpeak(id, text)}
      className={`rl-speak-btn ${isPlaying ? "playing" : ""}`}
      aria-label={label}
      title={label}
    >
      {isPlaying ? <VolumeX size={14} /> : <Volume2 size={14} />}
    </button>
  );
}

function SymPyProofDrawer({ log, title, stepsWord }) {
  const [open, setOpen] = useState(false);
  if (!log || !log.trim()) return null;

  const lines = log
    .split("\n")
    .map((l) => l.trimEnd())
    .filter(Boolean);

  if (lines.length === 0) return null;

  const stepCount = lines.filter((l) => l.startsWith("Line")).length;

  return (
    <div className="rl-proof">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="rl-proof-toggle"
        aria-expanded={open}
      >
        <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
          <Terminal size={13.5} style={{ color: "var(--blue)" }} />
          <span>
            {title}
            {stepCount > 0 ? ` (${stepCount} ${stepsWord})` : ""}
          </span>
        </span>
        <ChevronDown size={14} className={`rl-chevron ${open ? "open" : ""}`} />
      </button>

      {open && (
        <div className="rl-proof-body">
          {lines.map((line, i) => {
            const m = line.match(/^(Line\s*\[[^\]]+\])\s*:\s*(MATCH|MISMATCH|SKIP)\s*(.*)$/i);
            if (m) {
              const [, label, status, detail] = m;
              const cls = status.toLowerCase();
              return (
                <div key={i} className="rl-proof-row">
                  <span style={{ color: "var(--text)", fontWeight: 600 }}>{label}</span>
                  <span className={`rl-proof-badge ${cls}`}>{status.toUpperCase()}</span>
                  <span style={{ color: "var(--text-secondary)" }}>{detail}</span>
                </div>
              );
            }
            return (
              <div key={i} className="rl-proof-detail">
                {line.trim()}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

function RoughUnderline({ bbox, highContrast = false, spotlight = false, seed = 42 }) {
  const svgRef = useRef(null);

  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    svg.innerHTML = "";
    if (!Array.isArray(bbox) || bbox.length < 4) return;

    const [ymin, xmin, ymax, xmax] = bbox;
    const strokeColor = highContrast ? "#ff8c00" : "#ff375f";
    const ns = "http://www.w3.org/2000/svg";

    if (spotlight) {
      const top = Math.max(0, ymin - 14);
      const bot = Math.min(1000, ymax + 18);
      const left = Math.max(0, xmin - 16);
      const right = Math.min(1000, xmax + 16);
      const rects = [
        [0, 0, 1000, top],
        [0, bot, 1000, 1000 - bot],
        [0, top, left, bot - top],
        [right, top, 1000 - right, bot - top],
      ];
      rects.forEach(([x, y, w, h]) => {
        if (w <= 0 || h <= 0) return;
        const r = document.createElementNS(ns, "rect");
        r.setAttribute("x", String(x));
        r.setAttribute("y", String(y));
        r.setAttribute("width", String(w));
        r.setAttribute("height", String(h));
        r.setAttribute("fill", "rgba(0,0,0,0.52)");
        svg.appendChild(r);
      });
    }

    if (highContrast) {
      const band = document.createElementNS(ns, "rect");
      band.setAttribute("x", String(Math.max(0, xmin - 8)));
      band.setAttribute("y", String(Math.max(0, ymin - 4)));
      band.setAttribute("width", String(Math.min(1000, xmax - xmin + 16)));
      band.setAttribute("height", String(Math.max(12, ymax - ymin + 8)));
      band.setAttribute("rx", "6");
      band.setAttribute("fill", "rgba(255, 140, 0, 0.16)");
      band.setAttribute("stroke", strokeColor);
      band.setAttribute("stroke-width", "3");
      band.setAttribute("stroke-dasharray", "10 6");
      svg.appendChild(band);

      const badgeX = Math.max(20, xmin - 24);
      const badgeY = (ymin + ymax) / 2;
      const circle = document.createElementNS(ns, "circle");
      circle.setAttribute("cx", String(badgeX));
      circle.setAttribute("cy", String(badgeY));
      circle.setAttribute("r", "16");
      circle.setAttribute("fill", strokeColor);
      svg.appendChild(circle);

      const excl = document.createElementNS(ns, "text");
      excl.setAttribute("x", String(badgeX));
      excl.setAttribute("y", String(badgeY + 7));
      excl.setAttribute("text-anchor", "middle");
      excl.setAttribute("fill", "#000000");
      excl.setAttribute("font-size", "22");
      excl.setAttribute("font-weight", "800");
      excl.textContent = "!";
      svg.appendChild(excl);
    }

    const rc = rough.svg(svg);
    const y = Math.min(992, ymax + 5);
    const line = rc.line(xmin, y, xmax, y, {
      stroke: strokeColor,
      strokeWidth: highContrast ? 6 : 4.5,
      roughness: 2.1,
      bowing: 1.5,
      seed,
    });

    line.querySelectorAll("path").forEach((path) => {
      const len = path.getTotalLength();
      path.style.strokeDasharray = `${len}`;
      path.style.strokeDashoffset = `${len}`;
      path.style.transition = "stroke-dashoffset 0.5s cubic-bezier(0.22, 1, 0.36, 1)";
      requestAnimationFrame(() => {
        path.style.strokeDashoffset = "0";
      });
    });

    svg.appendChild(line);
  }, [bbox, highContrast, spotlight, seed]);

  return (
    <svg
      ref={svgRef}
      viewBox="0 0 1000 1000"
      preserveAspectRatio="none"
      className="rl-svg-overlay"
      aria-hidden="true"
    />
  );
}

async function downloadAnnotatedImage({
  imageSrc,
  bbox,
  highContrast = false,
  spotlight = false,
  filename = "redline-annotated.png",
}) {
  if (!imageSrc) return;
  let objectUrlToRevoke = null;
  try {
    let loadSrc = imageSrc;
    if (!imageSrc.startsWith("blob:") && !imageSrc.startsWith("data:")) {
      const res = await fetch(imageSrc);
      if (!res.ok) throw new Error("Failed to fetch image");
      const blob = await res.blob();
      objectUrlToRevoke = URL.createObjectURL(blob);
      loadSrc = objectUrlToRevoke;
    }

    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = reject;
      el.src = loadSrc;
    });

    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);

    if (Array.isArray(bbox) && bbox.length >= 4) {
      const [ymin, xmin, ymax, xmax] = bbox;
      const sx = w / 1000;
      const sy = h / 1000;
      const x1 = xmin * sx;
      const x2 = xmax * sx;
      const y1 = ymin * sy;
      const y2 = ymax * sy;
      const strokeColor = highContrast ? "#ff8c00" : "#ff375f";

      if (spotlight) {
        const top = Math.max(0, (ymin - 14) * sy);
        const bot = Math.min(h, (ymax + 18) * sy);
        const left = Math.max(0, (xmin - 16) * sx);
        const right = Math.min(w, (xmax + 16) * sx);
        ctx.save();
        ctx.fillStyle = "rgba(0, 0, 0, 0.52)";
        if (top > 0) ctx.fillRect(0, 0, w, top);
        if (h - bot > 0) ctx.fillRect(0, bot, w, h - bot);
        if (left > 0 && bot > top) ctx.fillRect(0, top, left, bot - top);
        if (w - right > 0 && bot > top) ctx.fillRect(right, top, w - right, bot - top);
        ctx.restore();
      }

      if (highContrast) {
        ctx.save();
        const bx = Math.max(0, (xmin - 8) * sx);
        const by = Math.max(0, (ymin - 4) * sy);
        const bw = Math.min(w - bx, (xmax - xmin + 16) * sx);
        const bh = Math.max(12 * sy, (ymax - ymin + 8) * sy);
        ctx.fillStyle = "rgba(255, 140, 0, 0.16)";
        ctx.fillRect(bx, by, bw, bh);
        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = Math.max(2, 3 * sx);
        ctx.setLineDash([10 * sx, 6 * sx]);
        ctx.strokeRect(bx, by, bw, bh);
        ctx.setLineDash([]);

        const badgeX = Math.max(20 * sx, (xmin - 24) * sx);
        const badgeY = (y1 + y2) / 2;
        const r = Math.max(10, 16 * Math.min(sx, sy));
        ctx.beginPath();
        ctx.arc(badgeX, badgeY, r, 0, Math.PI * 2);
        ctx.fillStyle = strokeColor;
        ctx.fill();

        ctx.fillStyle = "#000000";
        ctx.font = `800 ${Math.round(r * 1.35)}px -apple-system, BlinkMacSystemFont, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("!", badgeX, badgeY + 1);
        ctx.restore();
      }

      const lineY = Math.min(h - 6 * sy, (ymax + 5) * sy);
      const rc = rough.canvas(canvas);
      ctx.save();
      ctx.shadowColor = highContrast ? "rgba(255, 140, 0, 0.55)" : "rgba(255, 55, 95, 0.62)";
      ctx.shadowBlur = Math.max(4, Math.min(w, h) * 0.008);
      rc.line(x1, lineY, x2, lineY, {
        stroke: strokeColor,
        strokeWidth: (highContrast ? 6 : 4.5) * Math.max(0.8, Math.min(sx, sy)),
        roughness: 2.1,
        bowing: 1.5,
        seed: 42,
      });
      ctx.restore();
    }

    const outBlob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
    if (!outBlob) return;
    const dlUrl = URL.createObjectURL(outBlob);
    const a = document.createElement("a");
    a.href = dlUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(dlUrl), 1500);
  } finally {
    if (objectUrlToRevoke) URL.revokeObjectURL(objectUrlToRevoke);
  }
}

const CALC_CONSTANTS = [
  { id: "pi", tex: "\\pi", insert: "π", name: "Pi", valueText: "3.14159265" },
  { id: "e", tex: "e", insert: "e", name: "Euler's e", valueText: "2.71828183" },
  { id: "mu0", tex: "\\mu_0", insert: "μ₀", name: "Vacuum perm.", valueText: "4π × 10⁻⁷" },
  { id: "eps0", tex: "\\varepsilon_0", insert: "ε₀", name: "Permittivity", valueText: "8.854 × 10⁻¹²" },
  { id: "ke", tex: "k_e", insert: "kₑ", name: "Coulomb const.", valueText: "8.988 × 10⁹" },
  { id: "qe", tex: "q_e", insert: "qₑ", name: "Elem. charge", valueText: "1.602 × 10⁻¹⁹" },
  { id: "c", tex: "c", insert: "c", name: "Speed of light", valueText: "2.998 × 10⁸" },
  { id: "g", tex: "g", insert: "g", name: "Std. gravity", valueText: "9.80665" },
  { id: "G", tex: "G", insert: "G", name: "Gravitational", valueText: "6.674 × 10⁻¹¹" },
  { id: "h", tex: "h", insert: "h", name: "Planck const.", valueText: "6.626 × 10⁻³⁴" },
  { id: "hbar", tex: "\\hbar", insert: "ħ", name: "Reduced Planck", valueText: "1.055 × 10⁻³⁴" },
  { id: "NA", tex: "N_A", insert: "Nₐ", name: "Avogadro", valueText: "6.022 × 10²³" },
  { id: "R", tex: "R", insert: "R", name: "Gas constant", valueText: "8.3145" },
  { id: "kB", tex: "k_B", insert: "k_B", name: "Boltzmann", valueText: "1.381 × 10⁻²³" },
  { id: "me", tex: "m_e", insert: "mₑ", name: "Electron mass", valueText: "9.109 × 10⁻³¹" },
  { id: "mp", tex: "m_p", insert: "mₚ", name: "Proton mass", valueText: "1.673 × 10⁻²⁷" },
];

function evaluateExpression(expr, isDeg, lastAns) {
  let normalized = String(expr || "").trim();
  if (!normalized) return 0;

  normalized = normalized
    .replace(/([\d)])\s*(μ₀|ε₀|kₑ|qₑ|ħ|Nₐ|k_B|mₑ|mₚ|π|√|∛)/g, "$1*$2")
    .replace(/μ₀/g, "mu0_c")
    .replace(/ε₀/g, "eps0_c")
    .replace(/kₑ/g, "ke_c")
    .replace(/qₑ/g, "qe_c")
    .replace(/ħ/g, "hbar_c")
    .replace(/Nₐ/g, "NA_c")
    .replace(/k_B/g, "kB_c")
    .replace(/mₑ/g, "me_c")
    .replace(/mₚ/g, "mp_c")
    .replace(/sinh⁻¹\s*\(/g, "asinh(")
    .replace(/cosh⁻¹\s*\(/g, "acosh(")
    .replace(/tanh⁻¹\s*\(/g, "atanh(")
    .replace(/sin⁻¹\s*\(/g, "asin(")
    .replace(/cos⁻¹\s*\(/g, "acos(")
    .replace(/tan⁻¹\s*\(/g, "atan(")
    .replace(/csc⁻¹\s*\(/g, "acsc(")
    .replace(/sec⁻¹\s*\(/g, "asec(")
    .replace(/cot⁻¹\s*\(/g, "acot(")
    .replace(/\b(sin|cos|tan|csc|sec|cot)\s*\^\s*\(?-1\)?\s*\(/gi, (_, fn) => `a${fn.toLowerCase()}(`)
    .replace(/\barc(sin|cos|tan|csc|sec|cot)\s*\(/gi, (_, fn) => `a${fn.toLowerCase()}(`)
    .replace(/log₂\s*\(/g, "log2(")
    .replace(/√\s*\(/g, "sqrt(")
    .replace(/∛\s*\(/g, "cbrt(")
    .replace(/√([0-9.]+|[a-zA-Z_]+)/g, "sqrt($1)")
    .replace(/∛([0-9.]+|[a-zA-Z_]+)/g, "cbrt($1)")
    .replace(/π/g, "pi")
    .replace(/×/g, "*")
    .replace(/÷/g, "/")
    .replace(/−/g, "-")
    .replace(/(\d+(?:\.\d+)?|\))%(?!\s*[\d.(])/g, "($1/100)");

  const openCount = (normalized.match(/\(/g) || []).length;
  const closeCount = (normalized.match(/\)/g) || []).length;
  if (openCount > closeCount) {
    normalized += ")".repeat(openCount - closeCount);
  }

  const snapZero = (v) => (Math.abs(v) < 1e-14 ? 0 : v);
  const toRad = (x) => (isDeg ? (x * Math.PI) / 180 : x);
  const fromRad = (x) => (isDeg ? (x * 180) / Math.PI : x);

  const scope = {
    Ans: lastAns,
    mu0_c: 4 * Math.PI * 1e-7,
    eps0_c: 8.8541878128e-12,
    ke_c: 8.9875517923e9,
    qe_c: 1.602176634e-19,
    hbar_c: 1.054571817e-34,
    NA_c: 6.02214076e23,
    kB_c: 1.380649e-23,
    me_c: 9.1093837015e-31,
    mp_c: 1.67262192369e-27,
    c: 299792458,
    g: 9.80665,
    G: 6.6743e-11,
    h: 6.62607015e-34,
    R: 8.314462618,
    ln: (x) => Math.log(x),
    log: (x) => Math.log10(x),
    log2: (x) => Math.log2(x),
    sin: (x) => snapZero(Math.sin(toRad(x))),
    cos: (x) => snapZero(Math.cos(toRad(x))),
    tan: (x) => snapZero(Math.tan(toRad(x))),
    csc: (x) => 1 / Math.sin(toRad(x)),
    sec: (x) => 1 / Math.cos(toRad(x)),
    cot: (x) => 1 / Math.tan(toRad(x)),
    asin: (x) => fromRad(Math.asin(x)),
    acos: (x) => fromRad(Math.acos(x)),
    atan: (x) => fromRad(Math.atan(x)),
    acsc: (x) => fromRad(Math.asin(1 / x)),
    asec: (x) => fromRad(Math.acos(1 / x)),
    acot: (x) => fromRad(Math.PI / 2 - Math.atan(x)),
    sinh: (x) => Math.sinh(x),
    cosh: (x) => Math.cosh(x),
    tanh: (x) => Math.tanh(x),
    asinh: (x) => Math.asinh(x),
    acosh: (x) => Math.acosh(x),
    atanh: (x) => Math.atanh(x),
    cbrt: (x) => Math.cbrt(x),
    abs: (x) => Math.abs(x),
    floor: (x) => Math.floor(x),
    ceil: (x) => Math.ceil(x),
    nCr: (n, r) => math.combinations(n, r),
    nPr: (n, r) => math.permutations(n, r),
  };

  const result = math.evaluate(normalized, scope);
  if (typeof result === "number") {
    if (!Number.isFinite(result)) throw new Error("Non-finite");
    return Number(result.toPrecision(10));
  }
  return result;
}

const MATH_SYMBOLS = [
  { id: "sqrt", title: "Square root", insert: "sqrt()", cursorOffset: -1, tex: "\\sqrt{x}" },
  { id: "pow", title: "Exponent", insert: "^", cursorOffset: 0, tex: "x^n" },
  { id: "frac", title: "Fraction", insert: "()/()", cursorOffset: -4, tex: "\\tfrac{a}{b}" },
  { id: "sci", title: "Scientific notation", insert: "*10^", cursorOffset: 0, tex: "\\times 10^n" },
  { id: "pi", title: "Pi", insert: "pi", cursorOffset: 0, tex: "\\pi" },
  { id: "exp", title: "Exponential", insert: "e^()", cursorOffset: -1, tex: "e^x" },
  { id: "ln", title: "Natural log", insert: "ln()", cursorOffset: -1, tex: "\\ln" },
  { id: "log", title: "Logarithm", insert: "log()", cursorOffset: -1, tex: "\\log" },
  { id: "asin", title: "Inverse sine", insert: "sin^-1()", cursorOffset: -1, tex: "\\sin^{-1}" },
  { id: "acos", title: "Inverse cosine", insert: "cos^-1()", cursorOffset: -1, tex: "\\cos^{-1}" },
  { id: "atan", title: "Inverse tangent", insert: "tan^-1()", cursorOffset: -1, tex: "\\tan^{-1}" },
  { id: "abs", title: "Absolute value", insert: "Abs()", cursorOffset: -1, tex: "|x|" },
];

const CALC_MAIN_KEYS = [
  { id: "sin", insert: "sin(", tex: "\\sin", unary: true },
  { id: "cos", insert: "cos(", tex: "\\cos", unary: true },
  { id: "tan", insert: "tan(", tex: "\\tan", unary: true },
  { id: "ln", insert: "ln(", tex: "\\ln", unary: true },
  { id: "log", insert: "log(", tex: "\\log", unary: true },

  { id: "x2", insert: "^2", tex: "x^2" },
  { id: "xy", insert: "^", tex: "x^y" },
  { id: "sqrt", insert: "√(", tex: "\\sqrt{x}", unary: true },
  { id: "lp", insert: "(", label: "(" },
  { id: "rp", insert: ")", label: ")" },

  { id: "pi", insert: "π", tex: "\\pi" },
  { id: "e", insert: "e", tex: "e" },
  { id: "ee", insert: "×10^", tex: "\\times 10^x" },
  { id: "bk", action: "back", label: "⌫", variant: "danger" },
  { id: "ac", action: "clear", label: "AC", variant: "danger" },

  { id: "7", insert: "7", label: "7", variant: "num" },
  { id: "8", insert: "8", label: "8", variant: "num" },
  { id: "9", insert: "9", label: "9", variant: "num" },
  { id: "div", insert: "÷", tex: "\\div", variant: "op" },
  { id: "inv", insert: "1÷(", tex: "\\tfrac{1}{x}", unary: true },

  { id: "4", insert: "4", label: "4", variant: "num" },
  { id: "5", insert: "5", label: "5", variant: "num" },
  { id: "6", insert: "6", label: "6", variant: "num" },
  { id: "mul", insert: "×", tex: "\\times", variant: "op" },
  { id: "fact", insert: "!", tex: "n!" },

  { id: "1", insert: "1", label: "1", variant: "num" },
  { id: "2", insert: "2", label: "2", variant: "num" },
  { id: "3", insert: "3", label: "3", variant: "num" },
  { id: "sub", insert: "−", tex: "-", variant: "op" },
  { id: "ans", insert: "Ans", label: "Ans" },

  { id: "0", insert: "0", label: "0", variant: "num" },
  { id: "dot", insert: ".", label: ".", variant: "num" },
  { id: "pct", insert: "%", label: "%" },
  { id: "add", insert: "+", tex: "+", variant: "op" },
  { id: "eq", action: "eval", label: "=", variant: "eq" },
];

const CALC_FUNCTIONS = [
  { id: "sin_f", insert: "sin(", tex: "\\sin", title: "Sine", unary: true },
  { id: "cos_f", insert: "cos(", tex: "\\cos", title: "Cosine", unary: true },
  { id: "tan_f", insert: "tan(", tex: "\\tan", title: "Tangent", unary: true },
  { id: "csc_f", insert: "csc(", tex: "\\csc", title: "Cosecant", unary: true },

  { id: "sec_f", insert: "sec(", tex: "\\sec", title: "Secant", unary: true },
  { id: "cot_f", insert: "cot(", tex: "\\cot", title: "Cotangent", unary: true },
  { id: "asin", insert: "sin⁻¹(", tex: "\\sin^{-1}", title: "Inverse sine", unary: true },
  { id: "acos", insert: "cos⁻¹(", tex: "\\cos^{-1}", title: "Inverse cosine", unary: true },

  { id: "atan", insert: "tan⁻¹(", tex: "\\tan^{-1}", title: "Inverse tangent", unary: true },
  { id: "acsc", insert: "csc⁻¹(", tex: "\\csc^{-1}", title: "Inverse cosecant", unary: true },
  { id: "asec", insert: "sec⁻¹(", tex: "\\sec^{-1}", title: "Inverse secant", unary: true },
  { id: "acot", insert: "cot⁻¹(", tex: "\\cot^{-1}", title: "Inverse cotangent", unary: true },

  { id: "sinh", insert: "sinh(", tex: "\\sinh", title: "Hyperbolic sine", unary: true },
  { id: "cosh", insert: "cosh(", tex: "\\cosh", title: "Hyperbolic cosine", unary: true },
  { id: "tanh", insert: "tanh(", tex: "\\tanh", title: "Hyperbolic tangent", unary: true },
  { id: "asinh", insert: "sinh⁻¹(", tex: "\\sinh^{-1}", title: "Inverse sinh", unary: true },

  { id: "acosh", insert: "cosh⁻¹(", tex: "\\cosh^{-1}", title: "Inverse cosh", unary: true },
  { id: "atanh", insert: "tanh⁻¹(", tex: "\\tanh^{-1}", title: "Inverse tanh", unary: true },
  { id: "log2", insert: "log₂(", tex: "\\log_2", title: "Log base 2", unary: true },
  { id: "abs", insert: "abs(", tex: "|x|", title: "Absolute value", unary: true },

  { id: "ex", insert: "e^(", tex: "e^x", title: "Exponential", unary: true },
  { id: "10x", insert: "10^(", tex: "10^x", title: "Power of 10", unary: true },
  { id: "x3", insert: "^3", tex: "x^3", title: "Cube" },
  { id: "cbrt", insert: "∛(", tex: "\\sqrt[3]{x}", title: "Cube root", unary: true },

  { id: "ncr", insert: "nCr(", tex: "{^n}C_r", title: "Combinations nCr(n, r)" },
  { id: "npr", insert: "nPr(", tex: "{^n}P_r", title: "Permutations nPr(n, r)" },
  { id: "floor", insert: "floor(", tex: "\\lfloor x \\rfloor", title: "Floor", unary: true },
  { id: "ceil", insert: "ceil(", tex: "\\lceil x \\rceil", title: "Ceiling", unary: true },

  { id: "mod", insert: " mod ", tex: "\\bmod", title: "Modulo" },
  { id: "comma", insert: ", ", label: ",", title: "Separator" },
  { id: "lp2", insert: "(", label: "(", title: "Open bracket" },
  { id: "eq2", action: "eval", label: "=", variant: "eq", title: "Evaluate" },
];

function InsertSymbolRibbon({ activeField, insertIntoLabel, onInsert }) {
  return (
    <div className="rl-sym-bar">
      <span className="rl-sym-label">
        {insertIntoLabel} {activeField}:
      </span>
      {MATH_SYMBOLS.map((sym) => (
        <button
          key={sym.id}
          type="button"
          title={sym.title}
          aria-label={sym.title}
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => onInsert(sym)}
          className="rl-sym-btn"
        >
          <TexLabel tex={sym.tex} />
        </button>
      ))}
    </div>
  );
}

const TEXT_SCALES = [
  { label: "90%", value: 0.9 },
  { label: "100%", value: 1 },
  { label: "115%", value: 1.15 },
  { label: "130%", value: 1.3 },
];

export default function App() {
  const [theme, setTheme] = useState(
    () =>
      localStorage.getItem("redline-theme") ||
      document.documentElement.getAttribute("data-theme") ||
      "dark"
  );
  const [highContrast, setHighContrast] = useState(
    () => localStorage.getItem("redline-contrast") === "high"
  );
  const [dyslexiaMode, setDyslexiaMode] = useState(
    () => localStorage.getItem("redline-dyslexia") === "true"
  );
  const [textScale, setTextScale] = useState(() => {
    const v = parseFloat(localStorage.getItem("redline-scale") || "1");
    return v >= 0.9 && v <= 1.35 ? v : 1;
  });
  const [lang, setLang] = useState(() => localStorage.getItem("redline-lang") || "en-GB");
  const [autoRead, setAutoRead] = useState(
    () => localStorage.getItem("redline-autoread") === "true"
  );
  const [spotlight, setSpotlight] = useState(false);

  const [a11yOpen, setA11yOpen] = useState(false);
  const [langOpen, setLangOpen] = useState(false);
  const [speakingId, setSpeakingId] = useState(null);
  const [liveStatus, setLiveStatus] = useState("");

  const [tab, setTab] = useState("check");
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);

  const [checking, setChecking] = useState(false);
  const [loadingSample, setLoadingSample] = useState(false);
  const [pipelineStep, setPipelineStep] = useState(0);
  const [checkData, setCheckData] = useState(null);
  const [errorMsg, setErrorMsg] = useState("");
  const [recheckTarget, setRecheckTarget] = useState("");

  const [ans1, setAns1] = useState("");
  const [ans2, setAns2] = useState("");
  const [activeField, setActiveField] = useState(1);
  const [submitting, setSubmitting] = useState(false);
  const [submitRes, setSubmitRes] = useState(null);

  // Movable Scientific Calculator state
  const [calcOpen, setCalcOpen] = useState(false);
  const [calcTab, setCalcTab] = useState("main");
  const [calcExpr, setCalcExpr] = useState("");
  const [calcHistory, setCalcHistory] = useState("");
  const [calcError, setCalcError] = useState("");
  const [calcJustEval, setCalcJustEval] = useState(false);
  const [lastAns, setLastAns] = useState(0);
  const [isDeg, setIsDeg] = useState(true);
  const [calcPos, setCalcPos] = useState({ x: 0, y: 0 });
  const [calcDragging, setCalcDragging] = useState(false);

  // Detect primary touchscreen devices so mobile soft keyboard never interrupts calculator taps
  const [isTouchDevice, setIsTouchDevice] = useState(() =>
    typeof window !== "undefined"
      ? window.matchMedia("(pointer: coarse)").matches
      : false
  );

  const [progress, setProgress] = useState({ skills: [], history: [] });
  const [reviewItem, setReviewItem] = useState(null);

  const [drillLoadingTag, setDrillLoadingTag] = useState(null);
  const [drillData, setDrillData] = useState(null);
  const [drillAns1, setDrillAns1] = useState("");
  const [drillAns2, setDrillAns2] = useState("");
  const [drillActiveField, setDrillActiveField] = useState(1);
  const [drillSubmitting, setDrillSubmitting] = useState(false);
  const [drillRes, setDrillRes] = useState(null);
  const [drillError, setDrillError] = useState("");

  const fileInputRef = useRef(null);
  const viewerFrameRef = useRef(null);
  const panStartRef = useRef(null);
  const calcRef = useRef(null);
  const calcInputRef = useRef(null);
  const calcDragRef = useRef(null);
  const ans1Ref = useRef(null);
  const ans2Ref = useRef(null);
  const drillAns1Ref = useRef(null);
  const drillAns2Ref = useRef(null);
  const a11yWrapRef = useRef(null);
  const langWrapRef = useRef(null);
  const speechRunRef = useRef(0);
  const speechTimerRef = useRef(null);
  const voicesRef = useRef([]);

  const baseT = useMemo(() => getTranslator(lang), [lang]);
  const t = useMemo(() => {
    if (lang.startsWith("en")) {
      const overrides =
        lang === "en-US" || lang === "en-CA" ? POLISHED_EN_US : POLISHED_EN_BASE;
      return (key) => overrides[key] ?? baseT(key);
    }
    return baseT;
  }, [lang, baseT]);

  const langMeta = useMemo(() => getLangMeta(lang), [lang]);
  const downloadLabel = DOWNLOAD_LABELS[lang] || DOWNLOAD_LABELS["en-GB"];

  const calcPreviewHtml = useMemo(() => {
    const tex = calcExprToLatex(calcExpr);
    if (!tex || /^[-+]?\d+(?:\.\d+)?(?:e[+-]?\d+)?$/i.test(calcExpr.trim())) return "";
    try {
      return katex.renderToString(tex, { throwOnError: false, displayMode: false });
    } catch {
      return "";
    }
  }, [calcExpr]);

  const calcHistoryHtml = useMemo(() => {
    const tex = calcExprToLatex(calcHistory);
    if (!tex) return "";
    try {
      return katex.renderToString(`${tex} =`, { throwOnError: false, displayMode: false });
    } catch {
      return "";
    }
  }, [calcHistory]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const mq = window.matchMedia("(pointer: coarse)");
    const sync = (e) => setIsTouchDevice(e.matches);
    setIsTouchDevice(mq.matches);
    if (mq.addEventListener) {
      mq.addEventListener("change", sync);
      return () => mq.removeEventListener("change", sync);
    }
    mq.addListener?.(sync);
    return () => mq.removeListener?.(sync);
  }, []);

  // Keep browser tab title consistent with app state
  useEffect(() => {
    document.title =
      tab === "progress" ? "RedLine — Mastery & Archive" : "RedLine — Learn by Fixing";
  }, [tab]);

  useEffect(() => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    const synth = window.speechSynthesis;
    const syncVoices = () => {
      voicesRef.current = synth.getVoices();
    };
    syncVoices();
    synth.addEventListener?.("voiceschanged", syncVoices);
    return () => {
      synth.removeEventListener?.("voiceschanged", syncVoices);
      if (speechTimerRef.current) clearTimeout(speechTimerRef.current);
      synth.cancel();
    };
  }, []);

  // Auto-focus calculator typing input on desktop only (never pop up phone keyboard)
  useEffect(() => {
    if (!calcOpen || isTouchDevice) return;
    const raf = requestAnimationFrame(() => {
      const el = calcInputRef.current;
      if (el) {
        el.focus();
        el.setSelectionRange(el.value.length, el.value.length);
      }
    });
    return () => cancelAnimationFrame(raf);
  }, [calcOpen, isTouchDevice]);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("redline-theme", theme);
  }, [theme]);

  useEffect(() => {
    if (highContrast) {
      document.documentElement.setAttribute("data-contrast", "high");
      localStorage.setItem("redline-contrast", "high");
    } else {
      document.documentElement.removeAttribute("data-contrast");
      localStorage.setItem("redline-contrast", "normal");
    }
  }, [highContrast]);

  useEffect(() => {
    if (dyslexiaMode) {
      document.documentElement.setAttribute("data-dyslexia", "true");
    } else {
      document.documentElement.removeAttribute("data-dyslexia");
    }
    localStorage.setItem("redline-dyslexia", String(dyslexiaMode));
  }, [dyslexiaMode]);

  useEffect(() => {
    document.documentElement.style.setProperty("--scale", String(textScale));
    localStorage.setItem("redline-scale", String(textScale));
  }, [textScale]);

  useEffect(() => {
    document.documentElement.lang = langMeta.code;
    document.documentElement.dir = langMeta.dir;
    localStorage.setItem("redline-lang", langMeta.code);
  }, [langMeta]);

  useEffect(() => {
    localStorage.setItem("redline-autoread", String(autoRead));
  }, [autoRead]);

  useEffect(() => {
    if (zoom <= 1) setPan({ x: 0, y: 0 });
  }, [zoom]);

  useEffect(() => {
    const onResize = () => setCalcPos({ x: 0, y: 0 });
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  useEffect(() => {
    const onPointerDown = (e) => {
      if (a11yWrapRef.current && !a11yWrapRef.current.contains(e.target)) {
        setA11yOpen(false);
      }
      if (langWrapRef.current && !langWrapRef.current.contains(e.target)) {
        setLangOpen(false);
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    if (!checking) {
      setPipelineStep(0);
      return;
    }
    setPipelineStep(0);
    const t1 = setTimeout(() => setPipelineStep(1), 1300);
    const t2 = setTimeout(() => setPipelineStep(2), 3100);
    return () => {
      clearTimeout(t1);
      clearTimeout(t2);
    };
  }, [checking]);

  useEffect(() => {
    const onPaste = (e) => {
      if (tab !== "check" || drillData || reviewItem) return;
      const activeTag = document.activeElement?.tagName;
      if (activeTag === "INPUT" || activeTag === "TEXTAREA") return;
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) {
            e.preventDefault();
            loadImageFile(blob);
          }
          break;
        }
      }
    };
    const onKeyDown = (e) => {
      if (e.key === "Escape") {
        setReviewItem(null);
        setCalcOpen(false);
        setA11yOpen(false);
        setLangOpen(false);
        if (!drillSubmitting) setDrillData(null);
      }
    };
    window.addEventListener("paste", onPaste);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("paste", onPaste);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [tab, drillData, reviewItem, drillSubmitting]);

  const stopSpeech = () => {
    speechRunRef.current += 1;
    if (speechTimerRef.current) {
      clearTimeout(speechTimerRef.current);
      speechTimerRef.current = null;
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setSpeakingId(null);
  };

  const speakText = (id, rawText) => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    if (speakingId === id) {
      stopSpeech();
      return;
    }
    const chunks = buildSpeechChunks(rawText);
    if (!chunks.length) return;

    stopSpeech();
    const runId = speechRunRef.current;
    const synth = window.speechSynthesis;
    const voices = voicesRef.current.length ? voicesRef.current : synth.getVoices();
    const chosenVoice = pickBestVoice(voices, langMeta.speech);
    const rate = dyslexiaMode ? 0.8 : 0.88;

    setSpeakingId(id);

    const speakIndex = (idx) => {
      if (speechRunRef.current !== runId) return;
      if (idx >= chunks.length) {
        setSpeakingId((cur) => (cur === id ? null : cur));
        return;
      }
      const { text, pauseMs } = chunks[idx];
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = langMeta.speech;
      if (chosenVoice) utter.voice = chosenVoice;
      utter.rate = rate;
      utter.pitch = 1.0;

      utter.onend = () => {
        if (speechRunRef.current !== runId) return;
        if (idx + 1 >= chunks.length) {
          setSpeakingId((cur) => (cur === id ? null : cur));
        } else {
          speechTimerRef.current = setTimeout(() => speakIndex(idx + 1), pauseMs);
        }
      };
      utter.onerror = () => {
        if (speechRunRef.current === runId) {
          setSpeakingId((cur) => (cur === id ? null : cur));
        }
      };
      synth.speak(utter);
    };

    speakIndex(0);
  };

  const handleHeaderAudio = () => {
    if (speakingId) {
      stopSpeech();
      return;
    }
    if (tab === "progress") {
      const summary = `${t("mistakesResolved")}: ${progress.history.length}. ${t("avgMastery")}: ${avgMastery}%.`;
      speakText("header-summary", summary);
      return;
    }
    if (!checkData) {
      speakText("header-guide", `${t("guidePill")}. ${t("guideDesc")}`);
      return;
    }
    if (!checkData.has_error) {
      speakText("header-clean", `${t("cleanTitle")}. ${t("cleanDesc")}`);
      return;
    }
    if (submitRes?.unlocked) {
      speakText(
        "header-unlock",
        `${submitRes.error_display_name || t("mistakeUnlocked")}. ${submitRes.mistake_explanation}`
      );
      return;
    }
    const lineNotice = checkData.error_line_ids?.length
      ? `${t("flaggedLine")} ${checkData.error_line_ids[0]}. `
      : "";
    const qs = (checkData.practice_problems || [])
      .map((p, i) => `Problem ${i + 1}: ${p.question}`)
      .join(". ");
    speakText("header-problems", `${lineNotice}${t("mistakeStrip")} ${qs}`);
  };

  const loadImageFile = (f, keepRecheck = false) => {
    if (!f || !f.type.startsWith("image/")) return;
    stopSpeech();
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setSpotlight(false);
    setCheckData(null);
    setSubmitRes(null);
    setAns1("");
    setAns2("");
    setActiveField(1);
    setErrorMsg("");
    if (!keepRecheck) setRecheckTarget("");
  };

  const handleViewerPointerDown = (e) => {
    if (zoom <= 1) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    panStartRef.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y };
    setIsPanning(true);
  };

  const handleViewerPointerMove = (e) => {
    if (!panStartRef.current || zoom <= 1) return;
    const frame = viewerFrameRef.current;
    const maxX = frame ? (frame.clientWidth * (zoom - 1)) / 2 + 40 : 260;
    const maxY = frame ? (frame.clientHeight * (zoom - 1)) / 2 + 40 : 260;
    const nx = panStartRef.current.panX + (e.clientX - panStartRef.current.x);
    const ny = panStartRef.current.panY + (e.clientY - panStartRef.current.y);
    setPan({
      x: Math.max(-maxX, Math.min(maxX, nx)),
      y: Math.max(-maxY, Math.min(maxY, ny)),
    });
  };

  const handleViewerPointerUp = () => {
    panStartRef.current = null;
    setIsPanning(false);
  };

  const handleCalcDragStart = (e) => {
    if (isTouchDevice || window.innerWidth <= 640 || e.target.closest("button")) return;
    const el = calcRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    e.currentTarget.setPointerCapture(e.pointerId);
    calcDragRef.current = {
      startX: e.clientX,
      startY: e.clientY,
      origX: calcPos.x,
      origY: calcPos.y,
      minX: calcPos.x - (rect.left - 10),
      maxX: calcPos.x + (window.innerWidth - rect.right - 10),
      minY: calcPos.y - (rect.top - 10),
      maxY: calcPos.y + (window.innerHeight - rect.bottom - 10),
    };
    setCalcDragging(true);
  };

  const handleCalcDragMove = (e) => {
    const drag = calcDragRef.current;
    if (!drag) return;
    const nx = Math.max(drag.minX, Math.min(drag.maxX, drag.origX + (e.clientX - drag.startX)));
    const ny = Math.max(drag.minY, Math.min(drag.maxY, drag.origY + (e.clientY - drag.startY)));
    setCalcPos({ x: nx, y: ny });
  };

  const handleCalcDragEnd = () => {
    calcDragRef.current = null;
    setCalcDragging(false);
  };

  const readJsonSafe = async (res) => {
    const text = await res.text();
    try {
      return JSON.parse(text);
    } catch {
      throw new Error(
        res.status === 502 || res.status === 503 || res.status === 504
          ? "Server is waking up from sleep — please try again in a few seconds."
          : `Server returned an unexpected response (${res.status}).`
      );
    }
  };

  const compressImageForUpload = async (inputFile) => {
    if (!inputFile || inputFile.size < 450 * 1024) return inputFile;
    if (!/^image\/(jpeg|jpg|png|webp)$/i.test(inputFile.type || "")) return inputFile;
    return new Promise((resolve) => {
      const img = new Image();
      const objUrl = URL.createObjectURL(inputFile);
      img.onload = () => {
        URL.revokeObjectURL(objUrl);
        let { width, height } = img;
        const maxDim = 1440;
        if (Math.max(width, height) > maxDim) {
          const s = maxDim / Math.max(width, height);
          width = Math.round(width * s);
          height = Math.round(height * s);
        }
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext("2d");
        if (!ctx) return resolve(inputFile);
        ctx.drawImage(img, 0, 0, width, height);
        canvas.toBlob(
          (blob) => {
            if (!blob || blob.size >= inputFile.size) return resolve(inputFile);
            resolve(new File([blob], "sheet.jpg", { type: "image/jpeg" }));
          },
          "image/jpeg",
          0.86
        );
      };
      img.onerror = () => {
        URL.revokeObjectURL(objUrl);
        resolve(inputFile);
      };
      img.src = objUrl;
    });
  };

  const loadProgress = async () => {
    try {
      const res = await fetch(`${API}/api/progress`);
      if (res.ok) setProgress(await readJsonSafe(res));
    } catch {
      /* backend unreachable or waking up */
    }
  };

  useEffect(() => {
    if (tab === "progress") loadProgress();
  }, [tab]);

  const runCheckOnFile = async (targetFile) => {
    if (!targetFile) return;
    stopSpeech();
    setChecking(true);
    setErrorMsg("");
    setCheckData(null);
    setSubmitRes(null);
    setLiveStatus(t("checking"));
    try {
      const optimizedFile = await compressImageForUpload(targetFile);
      const form = new FormData();
      form.append("file", optimizedFile);
      form.append("language", lang);
      const res = await fetch(`${API}/api/check`, { method: "POST", body: form });
      const data = await readJsonSafe(res);
      if (!res.ok) throw new Error(data.detail || "Verification failed. Please try again.");
      setCheckData(data);

      const spokenResult = data.has_error
        ? `${data.error_line_ids?.length ? `${t("flaggedLine")} ${data.error_line_ids[0]}. ` : ""}${t("mistakeStrip")}`
        : `${t("cleanTitle")}. ${t("cleanDesc")}`;
      setLiveStatus(spokenResult);
      if (autoRead) speakText("auto-check", spokenResult);
    } catch (err) {
      setErrorMsg(
        err.message || "Unable to connect to the verification service. Please try again."
      );
    } finally {
      setChecking(false);
    }
  };

  const handleCheck = () => runCheckOnFile(file);

  const handleTrySample = async (e) => {
    e.stopPropagation();
    setLoadingSample(true);
    setErrorMsg("");
    try {
      let res = await fetch("/sample.jpeg");
      if (!res.ok || !res.headers.get("content-type")?.startsWith("image/")) {
        res = await fetch(`${API}/api/sample`);
      }
      if (!res.ok) {
        throw new Error(
          res.status === 502 || res.status === 503 || res.status === 504
            ? "Server is waking up from sleep — please try again in a few seconds."
            : "Could not load the sample sheet."
        );
      }
      const blob = await res.blob();
      const sampleFile = new File([blob], "sample.jpeg", {
        type: blob.type || "image/jpeg",
      });
      loadImageFile(sampleFile);
      setLoadingSample(false);
      await runCheckOnFile(sampleFile);
    } catch (err) {
      setErrorMsg(err.message || "Could not load the sample sheet.");
      setLoadingSample(false);
    }
  };

  const handleStartRecheck = () => {
    const targetName = submitRes?.error_display_name || "previous mistake";
    setRecheckTarget(targetName);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
      fileInputRef.current.click();
    }
  };

  const handleSubmitPractice = async (e) => {
    e.preventDefault();
    if (!checkData?.session_id) return;
    setSubmitting(true);
    setErrorMsg("");
    try {
      const res = await fetch(`${API}/api/submit`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: checkData.session_id,
          answer_1: ans1,
          answer_2: ans2,
        }),
      });
      const data = await readJsonSafe(res);
      if (!res.ok) throw new Error(data.detail || "Could not grade answers.");
      setSubmitRes(data);

      if (data.unlocked) {
        const msg = `${data.error_display_name || t("mistakeUnlocked")}. ${data.mistake_explanation}`;
        setLiveStatus(msg);
        if (autoRead) speakText("auto-unlock", msg);
      } else {
        if (data.q1_correct && !data.q2_correct) {
          setActiveField(2);
          if (!isTouchDevice) requestAnimationFrame(() => ans2Ref.current?.focus());
        } else if (!data.q1_correct) {
          setActiveField(1);
          if (!isTouchDevice) requestAnimationFrame(() => ans1Ref.current?.focus());
        }
        const hints = [
          !data.q1_correct && data.q1_hint ? `Problem 1: ${data.q1_hint}` : "",
          !data.q2_correct && data.q2_hint ? `Problem 2: ${data.q2_hint}` : "",
        ]
          .filter(Boolean)
          .join(". ");
        if (hints) {
          setLiveStatus(hints);
          if (autoRead) speakText("auto-hint", hints);
        }
      }
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  const handleStartSkillDrill = async (errorTag = null) => {
    setDrillLoadingTag(errorTag || "__weakest__");
    setDrillError("");
    try {
      const res = await fetch(`${API}/api/practice-skill`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ error_tag: errorTag, language: lang }),
      });
      const data = await readJsonSafe(res);
      if (!res.ok) throw new Error(data.detail || "Could not generate drill.");
      setDrillData(data);
      setDrillAns1("");
      setDrillAns2("");
      setDrillActiveField(1);
      setDrillRes(null);
    } catch (err) {
      setDrillError(err.message);
    } finally {
      setDrillLoadingTag(null);
    }
  };

  const handleSubmitDrill = async (e) => {
    e.preventDefault();
    if (!drillData?.drill_id) return;
    setDrillSubmitting(true);
    setDrillError("");
    try {
      const res = await fetch(`${API}/api/submit-drill`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          drill_id: drillData.drill_id,
          answer_1: drillAns1,
          answer_2: drillAns2,
        }),
      });
      const data = await readJsonSafe(res);
      if (!res.ok) throw new Error(data.detail || "Could not grade drill.");
      setDrillRes(data);
      if (data.completed) loadProgress();
    } catch (err) {
      setDrillError(err.message);
    } finally {
      setDrillSubmitting(false);
    }
  };

  const handleClear = () => {
    stopSpeech();
    setFile(null);
    setPreviewUrl(null);
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setSpotlight(false);
    setCheckData(null);
    setSubmitRes(null);
    setRecheckTarget("");
    setAns1("");
    setAns2("");
    setActiveField(1);
    setErrorMsg("");
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const insertSymbolInto = (sym, isDrill = false) => {
    if (!isDrill && submitRes?.unlocked) return;
    if (isDrill && drillRes?.completed) return;

    const field = isDrill ? drillActiveField : activeField;
    const isFirst = field === 1;
    const inputEl = isDrill
      ? isFirst
        ? drillAns1Ref.current
        : drillAns2Ref.current
      : isFirst
      ? ans1Ref.current
      : ans2Ref.current;
    const current = isDrill ? (isFirst ? drillAns1 : drillAns2) : isFirst ? ans1 : ans2;
    const setter = isDrill
      ? isFirst
        ? setDrillAns1
        : setDrillAns2
      : isFirst
      ? setAns1
      : setAns2;

    const start = inputEl?.selectionStart ?? current.length;
    const end = inputEl?.selectionEnd ?? current.length;
    const next = current.slice(0, start) + sym.insert + current.slice(end);
    setter(next);

    requestAnimationFrame(() => {
      if (!inputEl) return;
      inputEl.focus();
      const pos = start + sym.insert.length + sym.cursorOffset;
      inputEl.setSelectionRange(pos, pos);
    });
  };

  const focusCalcAt = (pos) => {
    if (isTouchDevice) return;
    requestAnimationFrame(() => {
      const el = calcInputRef.current;
      if (!el) return;
      el.focus();
      const clamped = Math.max(0, Math.min(el.value.length, pos));
      el.setSelectionRange(clamped, clamped);
    });
  };

  const handleCalcEval = () => {
    if (!calcExpr.trim()) return;
    try {
      const val = evaluateExpression(calcExpr, isDeg, lastAns);
      const ansStr = String(val);
      setCalcHistory(calcExpr);
      setCalcExpr(ansStr);
      setCalcError("");
      setCalcJustEval(true);
      if (typeof val === "number" && !Number.isNaN(val)) setLastAns(val);
      focusCalcAt(ansStr.length);
    } catch {
      setCalcError("Invalid expression");
      setCalcJustEval(false);
      focusCalcAt(calcExpr.length);
    }
  };

  const handleCalcKey = (keyObj, returnToMain = false) => {
    const el = calcInputRef.current;
    setCalcError("");

    if (keyObj.action === "clear") {
      setCalcExpr("");
      setCalcHistory("");
      setCalcJustEval(false);
      focusCalcAt(0);
      return;
    }

    if (keyObj.action === "back") {
      const start = isTouchDevice ? calcExpr.length : (el?.selectionStart ?? calcExpr.length);
      const end = isTouchDevice ? calcExpr.length : (el?.selectionEnd ?? calcExpr.length);
      let next = calcExpr;
      let nextPos = start;
      if (start !== end) {
        next = calcExpr.slice(0, start) + calcExpr.slice(end);
        nextPos = start;
      } else if (start > 0) {
        next = calcExpr.slice(0, start - 1) + calcExpr.slice(start);
        nextPos = start - 1;
      }
      setCalcExpr(next);
      setCalcJustEval(false);
      focusCalcAt(nextPos);
      return;
    }

    if (keyObj.action === "eval") {
      handleCalcEval();
      return;
    }

    if (keyObj.insert) {
      if (calcJustEval && keyObj.unary && calcExpr.trim()) {
        const wrapped = `${keyObj.insert}${calcExpr})`;
        setCalcExpr(wrapped);
        setCalcJustEval(false);
        if (returnToMain) setCalcTab("main");
        focusCalcAt(wrapped.length);
        return;
      }

      if (calcJustEval && keyObj.variant === "num") {
        const starter = keyObj.insert === "." ? "0." : keyObj.insert;
        setCalcExpr(starter);
        setCalcJustEval(false);
        focusCalcAt(starter.length);
        return;
      }

      const start = isTouchDevice ? calcExpr.length : (el?.selectionStart ?? calcExpr.length);
      const end = isTouchDevice ? calcExpr.length : (el?.selectionEnd ?? calcExpr.length);
      const next = calcExpr.slice(0, start) + keyObj.insert + calcExpr.slice(end);
      setCalcExpr(next);
      setCalcJustEval(false);
      if (returnToMain) setCalcTab("main");
      focusCalcAt(start + keyObj.insert.length);
    }
  };

  const calcSendableVal = useMemo(() => {
    const trimmed = calcExpr.trim();
    if (/^[-+]?\d+(?:\.\d+)?(?:e[+-]?\d+)?$/i.test(trimmed)) return trimmed;
    return lastAns !== 0 ? String(lastAns) : "";
  }, [calcExpr, lastAns]);

  const masteryTier = (score) => {
    if (score >= 80)
      return { label: t("mastered"), color: "var(--green)", bg: "var(--green-soft)" };
    if (score >= 50)
      return { label: t("improving"), color: "var(--amber)", bg: "var(--amber-soft)" };
    return { label: t("needsPractice"), color: "var(--red)", bg: "var(--red-soft)" };
  };

  const avgMastery = progress.skills.length
    ? Math.round(
        progress.skills.reduce((sum, s) => sum + (Number(s.mastery_score) || 0), 0) /
          progress.skills.length
      )
    : 0;

  const pipelineLabels = [t("step1"), t("step2"), t("step3")];

  return (
    <div className="rl-shell">
      <div className="sr-only" role="status" aria-live="polite">
        {liveStatus}
      </div>

      <header className="rl-header rl-no-print">
        <div className="rl-header-inner">
          <div className="rl-brand">
            <div className="rl-logo-mark" aria-hidden="true">
              <div className="rl-logo-line" />
            </div>
            <div>
              <h1 className="rl-brand-title">
                Red<span>Line</span>
              </h1>
              <div className="rl-brand-tag">{t("brandTag")}</div>
            </div>
          </div>

          <nav className="rl-segmented" aria-label="Workspace navigation">
            <button
              type="button"
              onClick={() => setTab("check")}
              className={`rl-seg-btn ${tab === "check" ? "active" : ""}`}
            >
              <Sparkles size={14.5} /> {t("tabCheck")}
            </button>
            <button
              type="button"
              onClick={() => setTab("progress")}
              className={`rl-seg-btn ${tab === "progress" ? "active" : ""}`}
            >
              <Trophy size={14.5} /> {t("tabMastery")}
            </button>
          </nav>

          <div className="rl-header-actions">
            <button
              type="button"
              onClick={() => setDyslexiaMode((d) => !d)}
              className={`rl-btn rl-dyslexia-btn ${dyslexiaMode ? "on" : ""}`}
              aria-pressed={dyslexiaMode}
              title={t("dyslexiaBtn")}
            >
              <Type size={14.5} />
              <span>{t("dyslexiaBtn")}</span>
            </button>

            <button
              type="button"
              onClick={handleHeaderAudio}
              className={`rl-btn ${speakingId ? "rl-btn-speaking" : ""}`}
              aria-label={speakingId ? t("stopAudio") : t("readAloud")}
              title={speakingId ? t("stopAudio") : t("readAloud")}
            >
              {speakingId ? <VolumeX size={14.5} /> : <Volume2 size={14.5} />}
              <span>{speakingId ? t("stopAudio") : t("audio")}</span>
            </button>

            <div className="rl-popover-wrap" ref={a11yWrapRef}>
              <button
                type="button"
                onClick={() => {
                  setA11yOpen((o) => !o);
                  setLangOpen(false);
                }}
                className={`rl-btn ${a11yOpen || highContrast || textScale !== 1 ? "rl-btn-active" : ""}`}
                aria-expanded={a11yOpen}
                aria-label={t("accessibility")}
                title={t("accessibility")}
              >
                <Contrast size={14.5} />
                <span>Aa</span>
              </button>

              {a11yOpen && (
                <div className="rl-popover" role="dialog" aria-label={t("accessibility")}>
                  <div style={{ fontWeight: 700, fontSize: 13.5, marginBottom: 6 }}>
                    {t("accessibility")}
                  </div>

                  <div className="rl-pop-row">
                    <div>
                      <div style={{ fontWeight: 600, fontSize: 13 }}>{t("highContrast")}</div>
                      <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 2 }}>
                        {t("highContrastDesc")}
                      </div>
                    </div>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={highContrast}
                      onClick={() => setHighContrast((c) => !c)}
                      className={`rl-switch ${highContrast ? "on" : ""}`}
                    >
                      <span className="rl-switch-knob" />
                    </button>
                  </div>

                  <div className="rl-pop-row" style={{ flexDirection: "column", alignItems: "stretch" }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span style={{ fontWeight: 600, fontSize: 13 }}>{t("textSize")}</span>
                      <span style={{ fontSize: 12, fontWeight: 700, color: "var(--blue)" }}>
                        {Math.round(textScale * 100)}%
                      </span>
                    </div>
                    <div className="rl-scale-pills">
                      {TEXT_SCALES.map((s) => (
                        <button
                          key={s.label}
                          type="button"
                          onClick={() => setTextScale(s.value)}
                          className={`rl-scale-pill ${textScale === s.value ? "active" : ""}`}
                        >
                          {s.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="rl-pop-row">
                    <span style={{ fontWeight: 600, fontSize: 13 }}>{t("autoRead")}</span>
                    <button
                      type="button"
                      role="switch"
                      aria-checked={autoRead}
                      onClick={() => setAutoRead((a) => !a)}
                      className={`rl-switch ${autoRead ? "on" : ""}`}
                    >
                      <span className="rl-switch-knob" />
                    </button>
                  </div>
                </div>
              )}
            </div>

            <div className="rl-popover-wrap" ref={langWrapRef}>
              <button
                type="button"
                onClick={() => {
                  setLangOpen((o) => !o);
                  setA11yOpen(false);
                }}
                className={`rl-btn ${langOpen ? "rl-btn-active" : ""}`}
                aria-expanded={langOpen}
                aria-label="Language"
                title={langMeta.label}
              >
                <Globe size={14.5} />
                <span>{langMeta.short}</span>
                <ChevronDown size={13} />
              </button>

              {langOpen && (
                <div className="rl-popover rl-lang-menu" role="listbox" aria-label="Select Language">
                  {LANGUAGES.map((item) => (
                    <button
                      key={item.code}
                      type="button"
                      role="option"
                      aria-selected={lang === item.code}
                      onClick={() => {
                        stopSpeech();
                        setLang(item.code);
                        setLangOpen(false);
                      }}
                      className={`rl-lang-item ${lang === item.code ? "active" : ""}`}
                    >
                      <span>{item.label}</span>
                      {lang === item.code && <Check size={14} />}
                    </button>
                  ))}
                </div>
              )}
            </div>

            <button
              type="button"
              onClick={() => setCalcOpen((o) => !o)}
              className={`rl-btn rl-btn-icon ${calcOpen ? "rl-btn-active" : ""}`}
              aria-label={t("calculator")}
              title={t("calculator")}
            >
              <Calculator size={15.5} />
            </button>

            <button
              type="button"
              onClick={() => setTheme((cur) => (cur === "dark" ? "light" : "dark"))}
              className="rl-btn rl-btn-icon"
              aria-label="Toggle Light/Dark Theme"
              title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            >
              {theme === "dark" ? <Sun size={15.5} /> : <Moon size={15.5} />}
            </button>
          </div>
        </div>
      </header>

      <main className="rl-main rl-no-print">
        {tab === "check" ? (
          <div className="rl-workspace">
            {/* LEFT PANEL: Solution Upload & Annotated Viewer */}
            <section className="rl-card">
              <div className="rl-card-head">
                <h2 className="rl-card-title">
                  <BookOpen size={15.5} style={{ color: "var(--red)" }} />
                  {t("solutionSheet")}
                </h2>

                <div className="rl-toolbar">
                  <label className="rl-btn" style={{ cursor: "pointer" }}>
                    <Upload size={14.5} />
                    {previewUrl ? t("replace") : t("upload")}
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="image/*"
                      onChange={(e) => {
                        const picked = e.target.files?.[0];
                        if (!picked) return;
                        const wasRecheck = Boolean(recheckTarget);
                        loadImageFile(picked, wasRecheck);
                        if (wasRecheck) runCheckOnFile(picked);
                      }}
                      hidden
                    />
                  </label>

                  {previewUrl && (
                    <>
                      {checkData?.has_error && checkData?.error_bbox && (
                        <>
                          <button
                            type="button"
                            onClick={() =>
                              downloadAnnotatedImage({
                                imageSrc: previewUrl,
                                bbox: checkData.error_bbox,
                                highContrast,
                                spotlight,
                                filename: `redline-line-${checkData.error_line_ids?.[0] || "annotated"}.png`,
                              })
                            }
                            className="rl-btn rl-btn-icon"
                            title={downloadLabel}
                            aria-label={downloadLabel}
                          >
                            <Download size={14.5} />
                          </button>
                          <button
                            type="button"
                            onClick={() => setSpotlight((s) => !s)}
                            className={`rl-btn rl-btn-icon ${spotlight ? "rl-btn-active" : ""}`}
                            title={t("spotlight")}
                            aria-label={t("spotlight")}
                            aria-pressed={spotlight}
                          >
                            <Focus size={14.5} />
                          </button>
                        </>
                      )}
                      <button
                        type="button"
                        onClick={() => setZoom((z) => Math.max(1, Number((z - 0.25).toFixed(2))))}
                        disabled={zoom <= 1}
                        className="rl-btn rl-btn-icon"
                        aria-label="Zoom out"
                        title="Zoom out"
                      >
                        <ZoomOut size={14.5} />
                      </button>
                      <button
                        type="button"
                        onClick={() => setZoom((z) => Math.min(2.25, Number((z + 0.25).toFixed(2))))}
                        disabled={zoom >= 2.25}
                        className="rl-btn rl-btn-icon"
                        aria-label="Zoom in"
                        title="Zoom in"
                      >
                        <ZoomIn size={14.5} />
                      </button>
                      <button
                        type="button"
                        onClick={handleClear}
                        className="rl-btn rl-btn-icon"
                        aria-label="Clear image"
                        title="Clear sheet"
                      >
                        <RotateCcw size={14.5} />
                      </button>
                    </>
                  )}

                  <button
                    type="button"
                    onClick={handleCheck}
                    disabled={!file || checking}
                    className="rl-btn rl-btn-primary"
                  >
                    {checking ? (
                      <>
                        <Loader2 size={14.5} className="rl-spin" /> {t("checking")}
                      </>
                    ) : (
                      t("checkWork")
                    )}
                  </button>
                </div>
              </div>

              {recheckTarget && (
                <div className="rl-recheck-bar">
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
                    <RefreshCw size={14} style={{ color: "var(--blue)" }} />
                    <span>
                      {t("recheckingFix")} <strong>{recheckTarget}</strong>
                    </span>
                  </span>
                  <button
                    type="button"
                    onClick={() => setRecheckTarget("")}
                    className="rl-calc-pill"
                    aria-label="Dismiss"
                  >
                    <X size={12} />
                  </button>
                </div>
              )}

              {errorMsg && (
                <div className="rl-error-banner" role="alert">
                  <AlertCircle size={16} style={{ flexShrink: 0 }} />
                  <span>{errorMsg}</span>
                </div>
              )}

              {previewUrl ? (
                <>
                  <div
                    ref={viewerFrameRef}
                    className={`rl-viewer-frame ${zoom > 1 ? "zoomable" : ""} ${isPanning ? "panning" : ""}`}
                    onPointerDown={handleViewerPointerDown}
                    onPointerMove={handleViewerPointerMove}
                    onPointerUp={handleViewerPointerUp}
                    onPointerCancel={handleViewerPointerUp}
                    onDoubleClick={() => {
                      if (zoom > 1) {
                        setZoom(1);
                        setPan({ x: 0, y: 0 });
                      }
                    }}
                  >
                    <div
                      className="rl-viewer-stage"
                      style={{
                        transform:
                          zoom > 1
                            ? `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`
                            : "none",
                      }}
                    >
                      <img src={previewUrl} alt="Uploaded solution" className="rl-viewer-img" />
                      {checkData?.has_error && checkData?.error_bbox && (
                        <RoughUnderline
                          bbox={checkData.error_bbox}
                          highContrast={highContrast}
                          spotlight={spotlight}
                        />
                      )}
                    </div>

                    {checking && (
                      <DotRippleLoader
                        highContrast={highContrast}
                        theme={theme}
                        label={`${pipelineLabels[pipelineStep]}...`}
                      />
                    )}
                  </div>

                  {checking && (
                    <div className="rl-pipeline">
                      {pipelineLabels.map((label, i) => {
                        const state =
                          i < pipelineStep ? "done" : i === pipelineStep ? "active" : "";
                        return (
                          <div key={label} className={`rl-step ${state}`}>
                            {i < pipelineStep ? (
                              <Check size={14} />
                            ) : i === pipelineStep ? (
                              <Loader2 size={14} className="rl-spin" />
                            ) : (
                              <Target size={14} />
                            )}
                            <span>{label}</span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </>
              ) : (
                <div
                  role="button"
                  tabIndex={0}
                  className={`rl-dropzone ${dragging ? "dragging" : ""}`}
                  onClick={() => fileInputRef.current?.click()}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      fileInputRef.current?.click();
                    }
                  }}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragging(true);
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragging(false);
                    loadImageFile(e.dataTransfer.files?.[0]);
                  }}
                >
                  <div className="rl-drop-icon">
                    <Upload size={22} />
                  </div>
                  <div>
                    <div className="rl-drop-title">{t("dropTitle")}</div>
                    <div className="rl-drop-sub">
                      {t("dropSub")} <span className="rl-kbd">⌘V</span> /{" "}
                      <span className="rl-kbd">Ctrl+V</span>
                    </div>
                  </div>
                  <div className="rl-drop-divider">or</div>
                  <button
                    type="button"
                    onClick={handleTrySample}
                    disabled={loadingSample || checking}
                    className="rl-btn rl-btn-sm"
                    style={{
                      borderColor: "rgba(255, 55, 95, 0.45)",
                      background: "var(--red-soft)",
                      color: "var(--red)",
                    }}
                  >
                    {loadingSample ? (
                      <>
                        <Loader2 size={13} className="rl-spin" /> {t("loadingSample")}
                      </>
                    ) : (
                      <>
                        <Sparkles size={13} /> {t("trySample")}
                      </>
                    )}
                  </button>
                </div>
              )}
            </section>

            {/* RIGHT PANEL: Active-Recall Practice & Unlock */}
            <section className="rl-card">
              <div className="rl-card-head">
                <h2 className="rl-card-title">
                  {checkData && !checkData.has_error ? (
                    <ShieldCheck size={16} style={{ color: "var(--green)" }} />
                  ) : submitRes?.unlocked ? (
                    <Unlock size={15.5} style={{ color: "var(--green)" }} />
                  ) : (
                    <Lock size={15.5} style={{ color: "var(--blue)" }} />
                  )}
                  {t("activeRecall")}
                </h2>
                {checkData?.has_error && (
                  <span
                    className="rl-badge-pill"
                    style={{
                      background: submitRes?.unlocked ? "var(--green-soft)" : "var(--red-soft)",
                      color: submitRes?.unlocked ? "var(--green)" : "var(--red)",
                    }}
                  >
                    {submitRes?.unlocked ? t("unlocked") : t("twoToUnlock")}
                  </span>
                )}
              </div>

              {!checkData ? (
                <div className="rl-guide">
                  <span className="rl-guide-pill">
                    <Sparkles size={12} /> {t("guidePill")}
                  </span>
                  <div className="rl-guide-lead">{t("guideDesc")}</div>

                  <div className="rl-guide-steps">
                    <div className="rl-guide-row">
                      <div
                        className="rl-guide-num"
                        style={{ background: "var(--red-soft)", color: "var(--red)" }}
                      >
                        1
                      </div>
                      <div>
                        <div style={{ fontWeight: 700 }}>{t("g1Title")}</div>
                        <div style={{ fontSize: "0.9em", color: "var(--text-secondary)", marginTop: 3, lineHeight: 1.5 }}>
                          {t("g1Desc")}
                        </div>
                      </div>
                    </div>

                    <div className="rl-guide-row">
                      <div
                        className="rl-guide-num"
                        style={{ background: "var(--blue-soft)", color: "var(--blue)" }}
                      >
                        2
                      </div>
                      <div>
                        <div style={{ fontWeight: 700 }}>{t("g2Title")}</div>
                        <div style={{ fontSize: "0.9em", color: "var(--text-secondary)", marginTop: 3, lineHeight: 1.5 }}>
                          {t("g2Desc")}
                        </div>
                      </div>
                    </div>

                    <div className="rl-guide-row">
                      <div
                        className="rl-guide-num"
                        style={{ background: "var(--green-soft)", color: "var(--green)" }}
                      >
                        3
                      </div>
                      <div>
                        <div style={{ fontWeight: 700 }}>{t("g3Title")}</div>
                        <div style={{ fontSize: "0.9em", color: "var(--text-secondary)", marginTop: 3, lineHeight: 1.5 }}>
                          {t("g3Desc")}
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              ) : !checkData.has_error ? (
                <div className="rl-success">
                  <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: 12 }}>
                    <div style={{ display: "flex", alignItems: "flex-start", gap: 12 }}>
                      <CheckCircle2
                        size={22}
                        style={{ color: "var(--green)", flexShrink: 0, marginTop: 2 }}
                      />
                      <div>
                        <div style={{ fontWeight: 700 }}>
                          {recheckTarget ? t("fixVerifiedTitle") : t("cleanTitle")}
                        </div>
                        <p style={{ margin: "4px 0 0", color: "var(--text-secondary)", lineHeight: 1.55 }}>
                          {recheckTarget ? t("fixVerifiedDesc") : t("cleanDesc")}
                        </p>
                      </div>
                    </div>
                    <SpeakButton
                      id="clean-card"
                      text={`${recheckTarget ? t("fixVerifiedTitle") : t("cleanTitle")}. ${
                        recheckTarget ? t("fixVerifiedDesc") : t("cleanDesc")
                      }`}
                      speakingId={speakingId}
                      onSpeak={speakText}
                      label={t("readAloud")}
                    />
                  </div>
                  <SymPyProofDrawer
                    log={checkData.verification_log}
                    title={t("sympyLog")}
                    stepsWord={t("stepsWord")}
                  />
                </div>
              ) : (
                <form
                  onSubmit={handleSubmitPractice}
                  style={{ display: "flex", flexDirection: "column", gap: 14 }}
                >
                  <div className="rl-status-strip">
                    <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                      <span
                        style={{
                          width: 8,
                          height: 8,
                          borderRadius: "50%",
                          background: "var(--red)",
                          boxShadow: "0 0 10px var(--red)",
                          flexShrink: 0,
                        }}
                      />
                      <span>
                        {checkData.error_line_ids?.length > 0 && (
                          <strong>
                            {t("flaggedLine")} #{checkData.error_line_ids[0]} —{" "}
                          </strong>
                        )}
                        {t("mistakeStrip")}
                      </span>
                    </div>
                    <SpeakButton
                      id="status-strip"
                      text={`${
                        checkData.error_line_ids?.length
                          ? `${t("flaggedLine")} ${checkData.error_line_ids[0]}. `
                          : ""
                      }${t("mistakeStrip")}`}
                      speakingId={speakingId}
                      onSpeak={speakText}
                      label={t("readAloud")}
                    />
                  </div>

                  {!submitRes?.unlocked && (
                    <InsertSymbolRibbon
                      activeField={activeField}
                      insertIntoLabel={t("insertInto")}
                      onInsert={(sym) => insertSymbolInto(sym, false)}
                    />
                  )}

                  {checkData.practice_problems.map((p, idx) => {
                    const isFirst = idx === 0;
                    const value = isFirst ? ans1 : ans2;
                    const setValue = isFirst ? setAns1 : setAns2;
                    const inputRef = isFirst ? ans1Ref : ans2Ref;
                    const isCorrect = submitRes
                      ? isFirst
                        ? submitRes.q1_correct
                        : submitRes.q2_correct
                      : null;
                    const hint = submitRes
                      ? isFirst
                        ? submitRes.q1_hint
                        : submitRes.q2_hint
                      : "";

                    const stateClass =
                      isCorrect === true
                        ? "correct"
                        : isCorrect === false
                        ? "wrong"
                        : activeField === idx + 1 && !submitRes?.unlocked
                        ? "focused"
                        : "";

                    return (
                      <div key={p.id} className={`rl-problem ${stateClass}`}>
                        <PracticeQuestion
                          badge={`Q${idx + 1}`}
                          question={p.question}
                          speakId={`q-${p.id}`}
                          speakingId={speakingId}
                          onSpeak={speakText}
                          readLabel={t("readAloud")}
                          textScale={textScale}
                        />

                        {p.answer_format_hint && (
                          <div style={{ fontSize: "0.84em", color: "var(--text-muted)", marginBottom: 8 }}>
                            {t("format")}: <MathText text={p.answer_format_hint} displayInline={false} />
                          </div>
                        )}

                        <input
                          ref={inputRef}
                          type="text"
                          dir="ltr"
                          value={value}
                          onFocus={() => setActiveField(idx + 1)}
                          onChange={(e) => setValue(e.target.value)}
                          placeholder={`${t("typeAnswer")} ${idx + 1}...`}
                          disabled={submitRes?.unlocked}
                          className="rl-input"
                        />

                        {!submitRes?.unlocked && (
                          <LiveAnswerPreview
                            value={value}
                            label={t("preview")}
                            textScale={textScale}
                          />
                        )}

                        {isCorrect === true && (
                          <div
                            style={{
                              color: "var(--green)",
                              fontSize: "0.88em",
                              fontWeight: 700,
                              marginTop: 8,
                              display: "flex",
                              alignItems: "center",
                              gap: 6,
                            }}
                          >
                            <CheckCircle2 size={15} /> {t("correct")}
                          </div>
                        )}

                        {isCorrect === false && (
                          <div className="rl-hint">
                            <div
                              style={{
                                display: "flex",
                                alignItems: "center",
                                justifyContent: "space-between",
                                marginBottom: 4,
                              }}
                            >
                              <span
                                style={{
                                  display: "inline-flex",
                                  alignItems: "center",
                                  gap: 6,
                                  fontWeight: 700,
                                  color: "var(--red)",
                                }}
                              >
                                <XCircle size={15} /> {t("tryAgain")}
                              </span>
                              <SpeakButton
                                id={`hint-${p.id}`}
                                text={`${t("hint")}: ${hint}`}
                                speakingId={speakingId}
                                onSpeak={speakText}
                                label={t("readAloud")}
                              />
                            </div>
                            <div style={{ display: "flex", alignItems: "flex-start", gap: 6 }}>
                              <Lightbulb
                                size={15}
                                style={{ color: "var(--amber)", flexShrink: 0, marginTop: 3 }}
                              />
                              <span>
                                <strong>{t("hint")}:</strong>{" "}
                                <MathText text={hint} displayInline={false} />
                              </span>
                            </div>
                          </div>
                        )}
                      </div>
                    );
                  })}

                  {!submitRes?.unlocked && (
                    <button
                      type="submit"
                      disabled={submitting}
                      className="rl-btn rl-btn-lg rl-btn-blue"
                    >
                      {submitting ? (
                        <>
                          <Loader2 size={15.5} className="rl-spin" /> {t("grading")}
                        </>
                      ) : (
                        t("verifyBoth")
                      )}
                    </button>
                  )}

                  {submitRes?.unlocked && (
                    <div className="rl-unlock">
                      <div
                        style={{
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "space-between",
                          gap: 8,
                          marginBottom: 6,
                        }}
                      >
                        <div
                          style={{
                            display: "flex",
                            alignItems: "center",
                            gap: 8,
                            fontWeight: 700,
                            color: "var(--green)",
                          }}
                        >
                          <Unlock size={16} />
                          <span>{submitRes.error_display_name || t("mistakeUnlocked")}</span>
                        </div>
                        <SpeakButton
                          id="unlock-exp"
                          text={`${submitRes.error_display_name || t("mistakeUnlocked")}. ${submitRes.mistake_explanation}`}
                          speakingId={speakingId}
                          onSpeak={speakText}
                          label={t("readAloud")}
                        />
                      </div>

                      <p style={{ margin: 0, lineHeight: 1.65 }}>
                        <MathText text={submitRes.mistake_explanation} displayInline={false} />
                      </p>

                      {submitRes.mastery_updated === false && (
                        <div style={{ marginTop: 8, fontSize: "0.85em", color: "var(--text-muted)" }}>
                          {t("dupNote")}
                        </div>
                      )}

                      <SymPyProofDrawer
                        log={submitRes.verification_log}
                        title={t("sympyLog")}
                        stepsWord={t("stepsWord")}
                      />

                      <div className="rl-unlock-actions">
                        <span style={{ fontSize: "0.88em", color: "var(--text-secondary)" }}>
                          {t("rewrotePrompt")}
                        </span>
                        <button
                          type="button"
                          onClick={handleStartRecheck}
                          className="rl-btn rl-btn-sm rl-btn-blue"
                        >
                          <RefreshCw size={13.5} /> {t("uploadFix")}
                        </button>
                      </div>
                    </div>
                  )}
                </form>
              )}
            </section>
          </div>
        ) : (
          <div>
            {/* KPI Summary Row */}
            <div className="rl-stats-grid">
              <div className="rl-stat-card">
                <div>
                  <div className="rl-stat-val" style={{ color: "var(--green)" }}>
                    {progress.history.length}
                  </div>
                  <div className="rl-stat-label">{t("mistakesResolved")}</div>
                </div>
                <div
                  style={{
                    width: 40,
                    height: 40,
                    borderRadius: 12,
                    background: "var(--green-soft)",
                    color: "var(--green)",
                    display: "grid",
                    placeItems: "center",
                  }}
                >
                  <CheckCircle2 size={20} />
                </div>
              </div>

              <div className="rl-stat-card">
                <div>
                  <div className="rl-stat-val" style={{ color: "var(--blue)" }}>
                    {avgMastery}%
                  </div>
                  <div className="rl-stat-label">{t("avgMastery")}</div>
                </div>
                <div
                  style={{
                    width: 40,
                    height: 40,
                    borderRadius: 12,
                    background: "var(--blue-soft)",
                    color: "var(--blue)",
                    display: "grid",
                    placeItems: "center",
                  }}
                >
                  <Trophy size={20} />
                </div>
              </div>

              <div className="rl-stat-card">
                <div>
                  <div className="rl-stat-val" style={{ color: "var(--violet)" }}>
                    {progress.skills.length}
                  </div>
                  <div className="rl-stat-label">{t("trackedPatterns")}</div>
                </div>
                <div
                  style={{
                    width: 40,
                    height: 40,
                    borderRadius: 12,
                    background: "var(--violet-soft)",
                    color: "var(--violet)",
                    display: "grid",
                    placeItems: "center",
                  }}
                >
                  <Target size={20} />
                </div>
              </div>
            </div>

            {drillError && !drillData && (
              <div className="rl-error-banner" role="alert">
                <AlertCircle size={16} style={{ flexShrink: 0 }} />
                <span>{drillError}</span>
              </div>
            )}

            <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
              <section className="rl-card">
                <div className="rl-card-head">
                  <h2 className="rl-card-title">
                    <Trophy size={15.5} style={{ color: "var(--blue)" }} />
                    {t("skillMastery")}
                  </h2>
                  <div className="rl-toolbar">
                    {progress.skills.length > 0 && (
                      <button
                        type="button"
                        onClick={() => handleStartSkillDrill(null)}
                        disabled={Boolean(drillLoadingTag)}
                        className="rl-btn rl-btn-sm rl-btn-violet"
                      >
                        {drillLoadingTag === "__weakest__" ? (
                          <>
                            <Loader2 size={13.5} className="rl-spin" /> {t("generating")}
                          </>
                        ) : (
                          <>
                            <Zap size={13.5} /> {t("practiseWeakest")}
                          </>
                        )}
                      </button>
                    )}
                    {(progress.skills.length > 0 || progress.history.length > 0) && (
                      <button
                        type="button"
                        onClick={() => window.print()}
                        className="rl-btn rl-btn-sm"
                      >
                        <Printer size={13.5} /> {t("exportLog")}
                      </button>
                    )}
                  </div>
                </div>

                {progress.skills.length === 0 ? (
                  <p style={{ color: "var(--text-secondary)", margin: 0 }}>{t("noMistakesYet")}</p>
                ) : (
                  <div className="rl-skills-grid">
                    {progress.skills.map((s) => {
                      const tier = masteryTier(s.mastery_score);
                      const pct = Math.max(0, Math.min(100, Math.round(s.mastery_score)));
                      const loadingThis = drillLoadingTag === s.error_tag;
                      return (
                        <div key={s.error_tag} className="rl-problem">
                          <div
                            style={{
                              display: "flex",
                              justifyContent: "space-between",
                              alignItems: "center",
                              gap: 8,
                            }}
                          >
                            <strong>{s.display_name}</strong>
                            <span
                              className="rl-badge-pill"
                              style={{ background: tier.bg, color: tier.color }}
                            >
                              {tier.label}
                            </span>
                          </div>
                          <div
                            style={{
                              fontSize: "0.86em",
                              color: "var(--text-secondary)",
                              margin: "6px 0 10px",
                            }}
                          >
                            {s.subject} · {s.topic} · {t("fixedLabel")} {s.times_resolved}/
                            {s.times_encountered}
                          </div>
                          <div className="rl-progress-track">
                            <div
                              className="rl-progress-fill"
                              style={{ width: `${pct}%`, background: tier.color }}
                            />
                          </div>
                          <div
                            style={{
                              marginTop: 10,
                              display: "flex",
                              alignItems: "center",
                              justifyContent: "space-between",
                            }}
                          >
                            <span style={{ fontSize: "0.85em", fontWeight: 600, color: "var(--text-muted)" }}>
                              {pct}% {t("masteryWord")}
                            </span>
                            <button
                              type="button"
                              onClick={() => handleStartSkillDrill(s.error_tag)}
                              disabled={Boolean(drillLoadingTag)}
                              className="rl-calc-pill"
                            >
                              {loadingThis ? (
                                <>
                                  <Loader2 size={12} className="rl-spin" /> {t("loading")}
                                </>
                              ) : (
                                <>
                                  <Zap size={12} /> {t("drillBtn")}
                                </>
                              )}
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </section>

              <section className="rl-card">
                <div className="rl-card-head">
                  <h2 className="rl-card-title">
                    <BookOpen size={15.5} style={{ color: "var(--green)" }} />
                    {t("archiveTitle")}
                  </h2>
                  <span style={{ fontSize: "0.84em", color: "var(--text-muted)" }}>
                    {t("archiveHint")}
                  </span>
                </div>

                {progress.history.length === 0 ? (
                  <p style={{ color: "var(--text-secondary)", margin: 0 }}>{t("archiveEmpty")}</p>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    {progress.history.map((h) => (
                      <button
                        key={h.id}
                        type="button"
                        onClick={() => setReviewItem(h)}
                        className="rl-history-item"
                      >
                        <div style={{ minWidth: 0 }}>
                          <div style={{ fontWeight: 650 }}>
                            {h.error_display_name}{" "}
                            <span style={{ fontWeight: 500, color: "var(--text-muted)", fontSize: "0.88em" }}>
                              ({h.subject} · {h.topic})
                            </span>
                          </div>
                          <div
                            style={{
                              marginTop: 5,
                              fontSize: "0.92em",
                              color: "var(--text-secondary)",
                              lineHeight: 1.5,
                            }}
                          >
                            <MathText text={h.hidden_explanation} displayInline={false} />
                          </div>
                        </div>
                        <span
                          className="rl-btn rl-btn-icon"
                          style={{ flexShrink: 0, pointerEvents: "none" }}
                        >
                          <Eye size={15} />
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </section>
            </div>
          </div>
        )}
      </main>

      <footer className="rl-footer rl-no-print">
        <span>
          <strong>RedLine</strong> — Learn by Fixing
        </span>
        <span className="rl-footer-meta">
          <span className="rl-footer-dot" aria-hidden="true" />
          <span>SymPy Symbolic Verification · Gemini Vision · Active-Recall Mastery</span>
        </span>
      </footer>

      {/* Print-Only Exam Review Sheet */}
      <div className="rl-print-only">
        <div className="rl-print-head">
          <div>
            <h1 style={{ margin: 0, fontSize: 22 }}>{t("printTitle")}</h1>
            <div style={{ fontSize: 12, color: "#4b5563", marginTop: 3 }}>
              {t("avgMastery")}: {avgMastery}% · {t("mistakesResolved")}: {progress.history.length}
            </div>
          </div>
          <div style={{ fontSize: 12, color: "#4b5563" }}>
            {new Date().toLocaleDateString(langMeta.code)}
          </div>
        </div>

        {progress.skills.length > 0 && (
          <div className="rl-print-section">
            <h2 style={{ fontSize: 15, margin: "0 0 8px" }}>{t("trackedPatterns")}</h2>
            <table className="rl-print-table">
              <thead>
                <tr>
                  <th>{t("skillMastery")}</th>
                  <th>Subject / Topic</th>
                  <th>{t("fixedLabel")}</th>
                  <th>{t("masteryWord")}</th>
                </tr>
              </thead>
              <tbody>
                {progress.skills.map((s) => (
                  <tr key={s.error_tag}>
                    <td>{s.display_name}</td>
                    <td>
                      {s.subject} · {s.topic}
                    </td>
                    <td>
                      {s.times_resolved}/{s.times_encountered}
                    </td>
                    <td>{Math.round(s.mastery_score)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {progress.history.length > 0 && (
          <div className="rl-print-section">
            <h2 style={{ fontSize: 15, margin: "0 0 10px" }}>{t("archiveTitle")}</h2>
            {progress.history.map((h) => (
              <div key={h.id} className="rl-print-card">
                <div style={{ fontWeight: 700, fontSize: 14 }}>
                  {h.error_display_name}{" "}
                  <span style={{ fontWeight: 400, color: "#4b5563", fontSize: 12 }}>
                    ({h.subject} · {h.topic})
                  </span>
                </div>
                <div style={{ marginTop: 4, fontSize: 13, lineHeight: 1.55 }}>
                  <MathText text={h.hidden_explanation} displayInline={false} />
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Movable Floating Scientific Calculator (Docked Sheet on Touchscreens) */}
      {calcOpen && (
        <aside
          ref={calcRef}
          className={`rl-calc rl-no-print ${calcDragging ? "dragging" : ""}`}
          dir="ltr"
          aria-label={t("calculator")}
          style={
            isTouchDevice
              ? undefined
              : { transform: `translate3d(${calcPos.x}px, ${calcPos.y}px, 0)` }
          }
        >
          <div
            className="rl-calc-dragbar"
            onPointerDown={handleCalcDragStart}
            onPointerMove={handleCalcDragMove}
            onPointerUp={handleCalcDragEnd}
            onPointerCancel={handleCalcDragEnd}
            onDoubleClick={() => {
              if (!isTouchDevice) setCalcPos({ x: 0, y: 0 });
            }}
            title={isTouchDevice ? undefined : "Drag to move · Double-click to reset position"}
          >
            <span className="rl-calc-title">
              {!isTouchDevice && (
                <GripHorizontal size={15} style={{ color: "var(--text-muted)" }} />
              )}
              {t("calculator")}
            </span>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => setIsDeg((d) => !d)}
                className="rl-calc-pill"
              >
                {isDeg ? "DEG" : "RAD"}
              </button>
              <button
                type="button"
                onClick={() => setCalcOpen(false)}
                className="rl-calc-pill"
                aria-label="Close calculator"
                style={{ padding: "4px 6px" }}
              >
                <X size={13} />
              </button>
            </div>
          </div>

          <div
            className="rl-calc-screen"
            onClick={() => {
              if (!isTouchDevice) calcInputRef.current?.focus();
            }}
          >
            {calcHistoryHtml && (
              <div
                className="rl-calc-hist"
                dangerouslySetInnerHTML={{ __html: calcHistoryHtml }}
              />
            )}
            {calcPreviewHtml && (
              <div className="rl-calc-tex-line">
                <AutoFitBlock watchKey={calcExpr}>
                  <span dangerouslySetInnerHTML={{ __html: calcPreviewHtml }} />
                </AutoFitBlock>
              </div>
            )}
            <input
              ref={calcInputRef}
              value={calcExpr}
              readOnly={isTouchDevice}
              inputMode={isTouchDevice ? "none" : "text"}
              tabIndex={isTouchDevice ? -1 : 0}
              onFocus={(e) => {
                if (isTouchDevice) e.target.blur();
              }}
              onChange={(e) => {
                setCalcExpr(e.target.value);
                setCalcError("");
                setCalcJustEval(false);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  e.stopPropagation();
                  handleCalcEval();
                }
              }}
              placeholder={isTouchDevice ? "0" : "Type calculation & press Enter..."}
              className="rl-calc-expr"
              aria-label="Calculator expression"
            />
            {calcError && <div className="rl-calc-err">{calcError}</div>}
          </div>

          <div className="rl-calc-tabs" role="tablist" aria-label="Calculator modes">
            <button
              type="button"
              role="tab"
              aria-selected={calcTab === "main"}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => setCalcTab("main")}
              className={`rl-calc-tab ${calcTab === "main" ? "active" : ""}`}
            >
              Main
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={calcTab === "fn"}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => setCalcTab("fn")}
              className={`rl-calc-tab ${calcTab === "fn" ? "active" : ""}`}
            >
              <TexLabel tex="f(x)" />
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={calcTab === "values"}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => setCalcTab("values")}
              className={`rl-calc-tab ${calcTab === "values" ? "active" : ""}`}
            >
              Constants
            </button>
          </div>

          {calcTab === "main" && (
            <div className="rl-calc-grid">
              {CALC_MAIN_KEYS.map((k) => (
                <button
                  key={k.id}
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => handleCalcKey(k)}
                  className={`rl-calc-key ${k.variant || ""}`}
                >
                  {k.tex ? <TexLabel tex={k.tex} /> : k.label}
                </button>
              ))}
            </div>
          )}

          {calcTab === "fn" && (
            <div className="rl-calc-fn-grid">
              {CALC_FUNCTIONS.map((k) => (
                <button
                  key={k.id}
                  type="button"
                  title={k.title}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => handleCalcKey(k, k.action !== "eval")}
                  className={`rl-calc-key ${k.variant || ""}`}
                >
                  {k.tex ? <TexLabel tex={k.tex} /> : k.label}
                </button>
              ))}
            </div>
          )}

          {calcTab === "values" && (
            <div className="rl-calc-const-grid">
              {CALC_CONSTANTS.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => handleCalcKey({ insert: c.insert }, true)}
                  className="rl-calc-const-btn"
                  title={`${c.name} = ${c.valueText}`}
                >
                  <span className="rl-calc-const-sym">
                    <TexLabel tex={c.tex} />
                  </span>
                  <span className="rl-calc-const-meta">
                    <div className="rl-calc-const-name">{c.name}</div>
                    <div className="rl-calc-const-val">{c.valueText}</div>
                  </span>
                </button>
              ))}
            </div>
          )}

          {calcSendableVal && (
            <div style={{ display: "flex", gap: 8, marginTop: 10 }}>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() =>
                  drillData ? setDrillAns1(calcSendableVal) : setAns1(calcSendableVal)
                }
                className="rl-btn rl-btn-sm"
                style={{ flex: 1 }}
              >
                → {t("answer")} 1
              </button>
              <button
                type="button"
                onMouseDown={(e) => e.preventDefault()}
                onClick={() =>
                  drillData ? setDrillAns2(calcSendableVal) : setAns2(calcSendableVal)
                }
                className="rl-btn rl-btn-sm"
                style={{ flex: 1 }}
              >
                → {t("answer")} 2
              </button>
            </div>
          )}
        </aside>
      )}

      {/* Targeted Skill Drill Modal */}
      {drillData && (
        <div
          className="rl-modal-backdrop rl-no-print"
          onClick={() => !drillSubmitting && setDrillData(null)}
        >
          <div className="rl-modal" onClick={(e) => e.stopPropagation()}>
            <div className="rl-card-head">
              <div>
                <h2 className="rl-card-title">
                  <Zap size={16} style={{ color: "var(--violet)" }} />
                  {t("skillDrill")}: {drillData.display_name}
                </h2>
                <div style={{ fontSize: "0.85em", color: "var(--text-muted)", marginTop: 3 }}>
                  {drillData.subject} · {drillData.topic} · {t("currentMastery")}:{" "}
                  {drillRes?.completed ? drillRes.new_mastery_score : drillData.mastery_score}%
                </div>
              </div>
              <button
                type="button"
                onClick={() => setDrillData(null)}
                disabled={drillSubmitting}
                className="rl-btn rl-btn-icon"
                aria-label="Close drill"
              >
                <X size={16} />
              </button>
            </div>

            {drillError && (
              <div className="rl-error-banner" role="alert">
                <AlertCircle size={16} style={{ flexShrink: 0 }} />
                <span>{drillError}</span>
              </div>
            )}

            <form
              onSubmit={handleSubmitDrill}
              style={{ display: "flex", flexDirection: "column", gap: 14 }}
            >
              {!drillRes?.completed && (
                <InsertSymbolRibbon
                  activeField={drillActiveField}
                  insertIntoLabel={t("insertInto")}
                  onInsert={(sym) => insertSymbolInto(sym, true)}
                />
              )}

              {drillData.practice_problems.map((p, idx) => {
                const isFirst = idx === 0;
                const value = isFirst ? drillAns1 : drillAns2;
                const setValue = isFirst ? setDrillAns1 : setDrillAns2;
                const inputRef = isFirst ? drillAns1Ref : drillAns2Ref;
                const isCorrect = drillRes
                  ? isFirst
                    ? drillRes.q1_correct
                    : drillRes.q2_correct
                  : null;
                const hint = drillRes ? (isFirst ? drillRes.q1_hint : drillRes.q2_hint) : "";

                const stateClass =
                  isCorrect === true
                    ? "correct"
                    : isCorrect === false
                    ? "wrong"
                    : drillActiveField === idx + 1 && !drillRes?.completed
                    ? "focused"
                    : "";

                return (
                  <div key={p.id} className={`rl-problem ${stateClass}`}>
                    <PracticeQuestion
                      badge={`D${idx + 1}`}
                      question={p.question}
                      speakId={`drill-${p.id}`}
                      speakingId={speakingId}
                      onSpeak={speakText}
                      readLabel={t("readAloud")}
                      textScale={textScale}
                    />
                    {p.answer_format_hint && (
                      <div style={{ fontSize: "0.84em", color: "var(--text-muted)", marginBottom: 8 }}>
                        {t("format")}: <MathText text={p.answer_format_hint} displayInline={false} />
                      </div>
                    )}
                    <input
                      ref={inputRef}
                      type="text"
                      dir="ltr"
                      value={value}
                      onFocus={() => setDrillActiveField(idx + 1)}
                      onChange={(e) => setValue(e.target.value)}
                      placeholder={`${t("typeAnswer")} ${idx + 1}...`}
                      disabled={drillRes?.completed}
                      className="rl-input"
                    />
                    {!drillRes?.completed && (
                      <LiveAnswerPreview
                        value={value}
                        label={t("preview")}
                        textScale={textScale}
                      />
                    )}

                    {isCorrect === true && (
                      <div
                        style={{
                          color: "var(--green)",
                          fontSize: "0.88em",
                          fontWeight: 700,
                          marginTop: 8,
                          display: "flex",
                          alignItems: "center",
                          gap: 6,
                        }}
                      >
                        <CheckCircle2 size={15} /> {t("correct")}
                      </div>
                    )}

                    {isCorrect === false && (
                      <div className="rl-hint">
                        <div
                          style={{
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "space-between",
                            marginBottom: 4,
                          }}
                        >
                          <span
                            style={{
                              display: "inline-flex",
                              alignItems: "center",
                              gap: 6,
                              fontWeight: 700,
                              color: "var(--red)",
                            }}
                          >
                            <XCircle size={15} /> {t("tryAgain")}
                          </span>
                          <SpeakButton
                            id={`drill-hint-${p.id}`}
                            text={`${t("hint")}: ${hint}`}
                            speakingId={speakingId}
                            onSpeak={speakText}
                            label={t("readAloud")}
                          />
                        </div>
                        <div style={{ display: "flex", alignItems: "flex-start", gap: 6 }}>
                          <Lightbulb
                            size={15}
                            style={{ color: "var(--amber)", flexShrink: 0, marginTop: 3 }}
                          />
                          <span>
                            <strong>{t("hint")}:</strong>{" "}
                            <MathText text={hint} displayInline={false} />
                          </span>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}

              {!drillRes?.completed ? (
                <button
                  type="submit"
                  disabled={drillSubmitting}
                  className="rl-btn rl-btn-lg rl-btn-violet"
                >
                  {drillSubmitting ? (
                    <>
                      <Loader2 size={15.5} className="rl-spin" /> {t("gradingDrill")}
                    </>
                  ) : (
                    t("submitDrill")
                  )}
                </button>
              ) : (
                <div className="rl-unlock">
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 10,
                      flexWrap: "wrap",
                    }}
                  >
                    <div>
                      <div
                        style={{
                          fontWeight: 700,
                          color: "var(--green)",
                          display: "flex",
                          alignItems: "center",
                          gap: 7,
                        }}
                      >
                        <CheckCircle2 size={17} /> {t("drillComplete")} (+{drillRes.gain}%)
                      </div>
                      <div style={{ fontSize: "0.9em", color: "var(--text-secondary)", marginTop: 4 }}>
                        {drillData.display_name}: {drillRes.new_mastery_score}% {t("masteryWord")}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => setDrillData(null)}
                      className="rl-btn rl-btn-sm"
                    >
                      {t("done")}
                    </button>
                  </div>
                </div>
              )}
            </form>
          </div>
        </div>
      )}

      {/* History Review Modal */}
      {reviewItem && (
        <div className="rl-modal-backdrop rl-no-print" onClick={() => setReviewItem(null)}>
          <div className="rl-modal" onClick={(e) => e.stopPropagation()}>
            <div className="rl-card-head">
              <div>
                <h2 className="rl-card-title">{reviewItem.error_display_name}</h2>
                <div style={{ fontSize: "0.85em", color: "var(--text-muted)", marginTop: 3 }}>
                  {reviewItem.subject} · {reviewItem.topic}
                </div>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 7 }}>
                {reviewItem.image_filename && (
                  <button
                    type="button"
                    onClick={() =>
                      downloadAnnotatedImage({
                        imageSrc: `${API}/uploads/${reviewItem.image_filename}`,
                        bbox: reviewItem.error_bbox,
                        highContrast,
                        spotlight: false,
                        filename: `redline-${reviewItem.id.slice(0, 8)}.png`,
                      })
                    }
                    className="rl-btn rl-btn-icon"
                    title={downloadLabel}
                    aria-label={downloadLabel}
                  >
                    <Download size={14.5} />
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setReviewItem(null)}
                  className="rl-btn rl-btn-icon"
                  aria-label="Close modal"
                >
                  <X size={16} />
                </button>
              </div>
            </div>

            {reviewItem.image_filename && (
              <div className="rl-viewer-frame rl-viewer-frame--modal" style={{ marginBottom: 14 }}>
                <div className="rl-viewer-stage">
                  <img
                    src={`${API}/uploads/${reviewItem.image_filename}`}
                    alt="Archived solution"
                    className="rl-viewer-img"
                  />
                  {reviewItem.error_bbox && (
                    <RoughUnderline bbox={reviewItem.error_bbox} highContrast={highContrast} />
                  )}
                </div>
              </div>
            )}

            <div className="rl-unlock">
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  marginBottom: 4,
                }}
              >
                <span style={{ fontWeight: 700, color: "var(--green)" }}>
                  {t("unlockedExplanation")}
                </span>
                <SpeakButton
                  id={`hist-${reviewItem.id}`}
                  text={`${reviewItem.error_display_name}. ${reviewItem.hidden_explanation}`}
                  speakingId={speakingId}
                  onSpeak={speakText}
                  label={t("readAloud")}
                />
              </div>
              <p style={{ margin: 0, lineHeight: 1.6 }}>
                <MathText text={reviewItem.hidden_explanation} displayInline={false} />
              </p>
              <SymPyProofDrawer
                log={reviewItem.verification_log}
                title={t("sympyLog")}
                stepsWord={t("stepsWord")}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}