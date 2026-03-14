# app.py — Antarlekh (Streamlit, no separate backend)
# --------------------------------------------------
# A single-file Streamlit app that:
# 1) Lets user upload handwriting images
# 2) Preprocesses (grayscale, binarize, deskew)
# 3) Extracts interpretable metrics (slant, baseline, spacing, margins, pressure, etc.)
# 4) Maps metrics to Big-Five trait scores (demo heuristic)
# 5) Generates a careful natural-language explanation via OpenAI (optional)
# 6) Visualizes overlays + radar chart + lets user export a report (JSON)
#
# How to run:
#   pip install -r requirements.txt
#   streamlit run app.py
#
# Place your OpenAI key in an environment variable OPENAI_API_KEY or paste in the sidebar (masked)

import os
import io
import json
import math
import base64
from dataclasses import dataclass, asdict
from typing import Dict, Any, Tuple, List

import numpy as np
from PIL import Image

import streamlit as st
import cv2
import plotly.graph_objs as go

# ---------------------------
# Page config
# ---------------------------
st.set_page_config(
    page_title="Antarlekh — Handwriting Personality (Demo)",
    page_icon="✍️",
    layout="wide",
)

# ---------------------------
# Utilities
# ---------------------------

def pil_to_cv(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def cv_to_pil(img_cv: np.ndarray) -> Image.Image:
    if len(img_cv.shape) == 2:
        return Image.fromarray(img_cv)
    return Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

def to_gray(image_bgr: np.ndarray) -> np.ndarray:
    if len(image_bgr.shape) == 2:
        return image_bgr
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

def binarize(gray: np.ndarray) -> np.ndarray:
    # robust to uneven lighting
    thr = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 15
    )
    return thr

def deskew(gray: np.ndarray) -> Tuple[np.ndarray, float]:
    # Estimate skew using Hough transform on edges
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 120)
    angle = 0.0
    if lines is not None and len(lines) > 0:
        angles = []
        for rho, theta in lines[:, 0, :]:
            # Near horizontal lines (exclude verticals)
            deg = (theta * 180 / np.pi) - 90
            if -30 <= deg <= 30:
                angles.append(deg)
        if len(angles) > 0:
            angle = np.median(angles)
    # rotate to correct skew (positive angle means rotate clockwise by -angle)
    h, w = gray.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, 1.0)
    rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return rotated, angle

def estimate_slant(binary: np.ndarray) -> float:
    # Estimate overall stroke slant via structure tensor orientation
    inv = 255 - binary
    gx = cv2.Sobel(inv, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(inv, cv2.CV_64F, 0, 1, ksize=3)
    Jxx = (gx * gx).sum()
    Jyy = (gy * gy).sum()
    Jxy = (gx * gy).sum()
    theta = 0.0 if (Jxx - Jyy) == 0 else 0.5 * math.atan2(2 * Jxy, (Jxx - Jyy))
    return float((theta * 180 / math.pi))

def estimate_baseline_slope(binary: np.ndarray) -> float:
    # Use Hough lines on the binary to find near-horizontal text baselines
    lines = cv2.HoughLinesP(binary, 1, np.pi / 180, threshold=80, minLineLength=40, maxLineGap=10)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines[:, 0, :]:
        dx, dy = (x2 - x1), (y2 - y1)
        if abs(dx) < 1:
            continue
        angle = math.degrees(math.atan2(dy, dx))  # 0 = horizontal
        if -20 <= angle <= 20:
            angles.append(angle)
    if not angles:
        return 0.0
    return float(np.median(angles))

def connected_components(binary: np.ndarray):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    return num_labels, labels, stats, centroids

def estimate_letter_size(binary: np.ndarray) -> float:
    # Use connected components; consider mid-sized components as letters
    num_labels, _, stats, _ = connected_components(binary)
    heights = []
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if 5 < h < 200 and 10 < area < 2000:
            heights.append(h)
    if not heights:
        return 0.0
    return float(np.median(heights))

def estimate_word_spacing(binary: np.ndarray) -> float:
    # Morph closing to join letters into words; then compute gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))
    words = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    num, _, stats, _ = connected_components(words)
    components = [(stats[i][0], stats[i][1], stats[i][2], stats[i][3]) for i in range(1, num)]
    if len(components) < 2:
        return 0.0
    components.sort(key=lambda b: (b[1], b[0]))
    spacings = []
    line = []
    last_y = None
    for (x, y, w, h) in components:
        cy = y + h // 2
        if last_y is None or abs(cy - last_y) < 20:
            line.append((x, y, w, h))
            last_y = cy
        else:
            line.sort(key=lambda b: b[0])
            for i in range(1, len(line)):
                prev = line[i-1]
                gap = line[i][0] - (prev[0] + prev[2])
                if 1 <= gap <= 200:
                    spacings.append(gap)
            line = [(x, y, w, h)]
            last_y = cy
    if line:
        line.sort(key=lambda b: b[0])
        for i in range(1, len(line)):
            prev = line[i-1]
            gap = line[i][0] - (prev[0] + prev[2])
            if 1 <= gap <= 200:
                spacings.append(gap)
    if not spacings:
        return 0.0
    return float(np.median(spacings))

def estimate_margins(binary: np.ndarray) -> Tuple[float, float]:
    h, w = binary.shape
    rows = np.arange(0, h, max(1, h // 50))  # sample ~50 rows
    lefts, rights = [], []
    for r in rows:
        row = binary[r, :]
        xs = np.where(row > 0)[0]
        if xs.size == 0:
            continue
        lefts.append(xs.min())
        rights.append(w - xs.max())
    if not lefts:
        return 0.0, 0.0
    return float(np.median(lefts)), float(np.median(rights))

def estimate_pressure(gray: np.ndarray, binary: np.ndarray) -> float:
    # Pressure proxy: mean darkness where text exists
    mask = binary > 0
    if mask.sum() == 0:
        return 0.0
    darkness = (255 - gray)[mask] / 255.0  # 1 = darkest
    return float(darkness.mean())

def estimate_connectivity(binary: np.ndarray) -> float:
    # Heuristic: fewer components per area => more connectivity
    num_labels, _, stats, _ = connected_components(binary)
    h, w = binary.shape
    area = h * w
    # exclude background
    component_count = max(1, num_labels - 1)
    density = binary.sum() / 255.0 / area  # fraction of ink pixels
    # connectivity increases with density and decreases with components
    raw = density / (component_count / 1000.0 + 1e-6)
    # normalize to 0..1 roughly
    return float(np.clip(raw * 2.0, 0.0, 1.0))

def estimate_loops(binary: np.ndarray) -> float:
    # Estimate openness by counting internal holes in contours
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0.0
    hierarchy = hierarchy[0]
    holes = 0
    for i, hinfo in enumerate(hierarchy):
        parent = hinfo[3]
        if parent != -1:  # a hole inside a parent contour
            holes += 1
    # scale by image area to avoid bias
    h_img, w_img = binary.shape
    score = holes / max(1.0, (h_img * w_img) / 100000.0)
    return float(np.clip(score / 10.0, 0.0, 1.0))

# ---------------------------
# Trait mapping (demo heuristic)
# ---------------------------
@dataclass
class Metrics:
    baseline_slope: float
    slant_deg: float
    avg_letter_height: float
    avg_word_spacing: float
    margin_left: float
    margin_right: float
    pressure_index: float
    connectivity_ratio: float
    loop_openness: float

def map_to_bigfive(m: Metrics) -> Dict[str, float]:
    # Normalize raw metrics (robust ranges picked for typical A4 scans at ~300–600px height)
    norm = lambda x, lo, hi: float(np.clip((x - lo) / (hi - lo + 1e-6), 0.0, 1.0))

    slant = norm(abs(m.slant_deg), 0, 25)              # more tilt -> more extraversion (heuristic)
    baseline = 1 - norm(abs(m.baseline_slope), 0, 10)  # straighter baseline -> emotional stability
    size = norm(m.avg_letter_height, 8, 40)            # bigger letters -> extraversion
    spacing = norm(m.avg_word_spacing, 2, 40)          # wider spacing -> independence/openness
    pressure = m.pressure_index                        # higher pressure -> emotional intensity
    connect = m.connectivity_ratio                     # more connected -> conscientious
    loops = m.loop_openness                            # more loops/open -> openness

    # Heuristic linear blend to 0..1 for Big Five
    O = float(np.clip(0.20 + 0.55 * spacing + 0.25 * loops, 0, 1))
    C = float(np.clip(0.30 + 0.60 * connect + 0.10 * baseline, 0, 1))
    E = float(np.clip(0.25 + 0.50 * size + 0.25 * slant, 0, 1))
    A = float(np.clip(0.35 + 0.40 * spacing + 0.25 * loops, 0, 1))
    N = float(np.clip(0.60 * (1 - baseline) + 0.40 * pressure, 0, 1))  # higher when baseline wavy + heavy pressure

    return {"Openness": O, "Conscientiousness": C, "Extraversion": E, "Agreeableness": A, "Neuroticism": N}

# ---------------------------
# OpenAI explainer (optional)
# ---------------------------

def explain_with_openai(metrics: Dict[str, Any], bigfive: Dict[str, float], api_key: str, model: str = "gpt-4o-mini") -> str:
    try:
        from openai import OpenAI
    except Exception:
        return "OpenAI SDK not installed. Skipping explanation."

    if not api_key:
        return "No OpenAI API key provided."

    client = OpenAI(api_key=api_key)

    sys_prompt = (
        "You are a careful scientific explainer. Never make diagnostic claims. "
        "Use cautious language (may/could/appears). Acknowledge uncertainty. "
        "Limit to ~150 words and include one ethical reminder sentence."
    )

    user_prompt = (
        "Features (numeric):\n" + json.dumps(metrics, indent=2) +
        "\nBigFive (0..1):\n" + json.dumps(bigfive, indent=2) +
        "\nTask: Write a brief, neutral summary for a student."
    )

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.5,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"OpenAI error: {e}"

# ---------------------------
# Visualization helpers
# ---------------------------

def draw_overlays(original: np.ndarray, binary: np.ndarray, show_baseline=True, show_slant=True, show_boxes=False) -> np.ndarray:
    vis = original.copy()
    if len(vis.shape) == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    if show_baseline:
        lines = cv2.HoughLinesP(binary, 1, np.pi / 180, 80, minLineLength=60, maxLineGap=10)
        if lines is not None:
            for x1, y1, x2, y2 in lines[:, 0, :]:
                cv2.line(vis, (x1, y1), (x2, y2), (0, 200, 255), 2)

    if show_slant:
        # draw small orientation ticks using gradients
        inv = 255 - binary
        gy, gx = np.gradient(inv.astype(np.float32))
        step = max(8, min(vis.shape[0], vis.shape[1]) // 60)
        for y in range(step // 2, vis.shape[0], step):
            for x in range(step // 2, vis.shape[1], step):
                vx, vy = gx[y, x], gy[y, x]
                if abs(vx) + abs(vy) < 20:  # skip blank zones
                    continue
                # small line in gradient direction (proxy for stroke orientation)
                x2 = int(x + 0.4 * vx)
                y2 = int(y + 0.4 * vy)
                cv2.line(vis, (x, y), (x2, y2), (255, 80, 80), 1)

    if show_boxes:
        num, _, stats, _ = connected_components(binary)
        for i in range(1, num):
            x, y, w, h, area = stats[i]
            if 10 < area < 5000:
                cv2.rectangle(vis, (x, y), (x + w, y + h), (120, 240, 120), 1)
    return vis

def bigfive_radar(scores: Dict[str, float]):
    traits = list(scores.keys())
    vals = list(scores.values())
    # close the loop for radar
    traits += [traits[0]]
    vals += [vals[0]]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=vals, theta=traits, fill='toself', name='Big Five', line=dict(width=2)))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=False,
        margin=dict(l=10, r=10, t=20, b=10)
    )
    return fig

def download_json_button(label: str, payload: Dict[str, Any], filename: str):
    b = json.dumps(payload, indent=2).encode("utf-8")
    st.download_button(label, b, file_name=filename, mime="application/json")

# ---------------------------
# Confidence & recommendations
# ---------------------------

def softmax(v):
    v = np.array(v, dtype=float)
    e = np.exp(v - v.max())
    return (e / (e.sum() + 1e-9)).tolist()

def compute_confidence(gray: np.ndarray, binary: np.ndarray, scores: dict) -> dict:
    # q1: contrast (stddev) in ink pixels
    mask = binary > 0
    if mask.sum() == 0:
        return {"overall": 0.0, "q1_contrast": 0.0, "q2_coverage": 0.0, "q3_agreement": 0.0}
    ink_vals = (255 - gray)[mask].astype(np.float32)
    q1 = float(np.clip(ink_vals.std() / 64.0, 0.0, 1.0))
    # q2: coverage (ink fraction)
    q2 = float(np.clip(mask.mean() / 0.18, 0.0, 1.0))  # ~18% ink is plenty for a paragraph
    # q3: agreement via OCEAN entropy (peaked => higher agreement)
    s = np.array(list(scores.values()), dtype=float) + 1e-6
    p = softmax(s)
    ent = -sum(pi * math.log(pi + 1e-9) for pi in p) / math.log(len(p))
    q3 = float(np.clip(1.0 - ent, 0.0, 1.0))
    overall = float(np.clip(0.4*q1 + 0.3*q2 + 0.3*q3, 0.0, 1.0))
    return {"overall": overall, "q1_contrast": q1, "q2_coverage": q2, "q3_agreement": q3}

def audience_recommendations(ocean: dict, profile: str) -> dict:
    O, C, E, A, N = [ocean[k] for k in ["Openness","Conscientiousness","Extraversion","Agreeableness","Neuroticism"]]
    strengths, risks, recs = [], [], []
    if C > 0.6: strengths.append("Reliable and organized in day-to-day tasks")
    if O > 0.6: strengths.append("Adaptive, curious, and creative thinking")
    if A > 0.6: strengths.append("Cooperative and prosocial in groups")
    if E > 0.6: strengths.append("Comfortable with social interaction and expression")
    if N < 0.4: strengths.append("Emotionally steady under routine pressure")
    if C < 0.4: risks.append("May struggle with planning or follow-through")
    if O < 0.4: risks.append("May prefer routine and resist novel approaches")
    if A < 0.4: risks.append("May appear blunt; potential friction in teams")
    if E < 0.4: risks.append("May avoid participation; quieter in groups")
    if N > 0.6: risks.append("Higher stress reactivity; mood variability")
    if profile == "student":
        if C < 0.5: recs.append("Use weekly planners and checklists; 25-min Pomodoros with 5-min breaks")
        if N > 0.5: recs.append("Brief daily journaling or breathwork before study sessions")
        if O > 0.6: recs.append("Choose project topics with creative latitude to maintain engagement")
        if E < 0.5: recs.append("Prefer small study groups or asynchronous discussion boards")
        if A < 0.5: recs.append("Set explicit team agreements to reduce misunderstandings")
    else:  # police_rehab
        if N > 0.5: recs.append("Self-regulation training: short breathing drills and trigger tracking")
        if C < 0.5: recs.append("Structure day with routine blocks; visual schedule for commitments")
        if A < 0.5: recs.append("Prosocial skills: perspective-taking and respectful request scripts")
        if E > 0.6: recs.append("Channel energy into supervised group or vocational activities")
        if O > 0.6: recs.append("Offer creative outlets to support adaptive expression")
    return {"strengths": strengths, "risks": risks, "recommendations": recs}

# ---------------------------
# Personality label + career suggestions (fallback if no OpenAI)
# ---------------------------

def personality_label(ocean: dict) -> str:
    O, C, E, A, N = [ocean[k] for k in ["Openness","Conscientiousness","Extraversion","Agreeableness","Neuroticism"]]
    # treat Stability as inverse of Neuroticism
    drivers = {"Openness": O, "Conscientiousness": C, "Extraversion": E, "Agreeableness": A, "Stability": 1.0 - N}
    top = sorted(drivers.items(), key=lambda x: x[1], reverse=True)[:2]
    names = {
        ("Agreeableness","Stability"): "Supportive Listener",
        ("Conscientiousness","Agreeableness"): "Dependable Collaborator",
        ("Conscientiousness","Stability"): "Reliable Organizer",
        ("Extraversion","Agreeableness"): "People-Centric Energizer",
        ("Openness","Conscientiousness"): "Methodical Creator",
        ("Openness","Extraversion"): "Expressive Explorer",
        ("Openness","Stability"): "Calm Innovator",
    }
    key = tuple(sorted([top[0][0], top[1][0]], key=lambda s: s))
    return names.get(key, f"{top[0][0]}-driven Profile")

def suggest_careers(ocean: dict, top_k: int = 5) -> List[Dict[str, Any]]:
    O, C, E, A, N = [ocean[k] for k in ["Openness","Conscientiousness","Extraversion","Agreeableness","Neuroticism"]]
    options: List[Dict[str, Any]] = []

    def add(title, score, why):
        options.append({"title": title, "fit_score": round(float(score), 2), "why": why})

    # Openness / creativity
    add("UX / Product Designer", 0.5*O + 0.3*(1-N), "Creative problem-solving and iteration")
    add("Research & Innovation (R&D)", 0.55*O + 0.25*C, "Curiosity plus method supports experimentation")

    # Conscientiousness / structure
    add("Operations / Project Manager", 0.6*C + 0.2*(1-N), "Planning, reliability, follow-through")
    add("Data / Business Analyst", 0.5*C + 0.3*O, "Detail orientation with analytical curiosity")
    add("Quality Assurance", 0.5*C + 0.3*(1-N), "Precision and steadiness")

    # Extraversion / people-facing
    add("Sales / Partnerships", 0.6*E + 0.2*A, "Energy and people orientation")
    add("Marketing / Community", 0.55*E + 0.25*O, "Communication with creative campaigns")

    # Agreeableness / people support
    add("Human Resources / L&D", 0.6*A + 0.2*C, "Empathy with process and coaching")
    add("Counseling / Support Roles*", 0.6*A + 0.2*(1-N), "Prosocial temperament (exploratory)")

    # Stability (low Neuroticism)
    add("Emergency Coordination*", 0.55*(1-N) + 0.25*C, "Calm under pressure with structure")

    options.sort(key=lambda d: d["fit_score"], reverse=True)
    return options[:top_k]

# ---------------------------
# OpenAI Full Analysis (returns label & careers)
# ---------------------------

def full_analysis_openai(subject_id: str,
                         metrics: dict,
                         ocean: dict,
                         confidence: dict,
                         observed: list,
                         audience_profile: str,
                         api_key: str,
                         model: str = "gpt-4o-mini") -> dict | str:
    try:
        from openai import OpenAI
    except Exception:
        return "OpenAI SDK not installed."
    if not api_key:
        return "No OpenAI API key provided."

    sys = (
        "You are a careful, neutral behavioral explainer for an educational prototype. "
        "Do NOT diagnose. Use may/could/suggests language and include uncertainty. "
        "Tailor advice to the audience_profile. Return STRICT JSON. "
        "You MUST include fields: personality_label (short), career_matches (array of {title, fit_reason}), "
        "and final_conclusion (single sentence)."
    )
    user = {
        "project": "Antarlekh",
        "audience_profile": audience_profile,
        "subject_id": subject_id,
        "metrics": metrics,
        "ocean_scores": ocean,
        "confidence": confidence,
        "observed_handwriting_features": observed,
        "response_schema": {
            "summary_short": "string <= 60 words",
            "personality_label": "short string label",
            "strengths": ["string"],
            "risks": ["string"],
            "recommendations": ["string"],
            "career_matches": [{"title": "string", "fit_reason": "string"}],
            "narrative": "string <= 200 words",
            "final_conclusion": "single sentence neutral conclusion",
            "disclaimers": ["string"]
        }
    }
    client = OpenAI(api_key=api_key)
    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=0.4,
            messages=[{"role": "system", "content": sys}, {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]
        )
        text = (resp.choices[0].message.content or "").strip().strip("`").strip()
        if text.startswith("{") and text.endswith("}"):
            return json.loads(text)
        return text
    except Exception as e:
        return f"OpenAI error: {e}"

# ---------------------------
# Context-rich OpenAI analysis (derivation rules + schema)
# ---------------------------

def full_analysis_openai_context(subject_id: str,
                                profile: str,
                                ocean: dict,
                                confidence: dict,
                                observed_cues: list,
                                metrics_raw: dict,
                                api_key: str,
                                model: str = "gpt-4o-mini") -> dict | str:
    try:
        from openai import OpenAI
    except Exception:
        return "OpenAI SDK not installed."
    if not api_key:
        return "No OpenAI API key provided."

    SYSTEM_PROMPT = (
        "You are a careful behavioral explainer for an educational prototype (Antarlekh). "
        "Do NOT diagnose or imply certainty. Use 'may/could/suggests' language. "
        "Respect privacy and dignity; avoid stigma. "
        "Tailor advice to the audience_profile (student or police_rehab). "
        "End with a single-sentence neutral FINAL CONCLUSION of the personality profile. "
        "Use the derivation rules below consistently.\n\n"
        "DERIVATION RULES:\n"
        "- Baseline straight -> lower Neuroticism; wavy -> higher Neuroticism.\n"
        "- Right slant -> more expressiveness/extraversion; upright -> self-control; left -> reserve.\n"
        "- Larger letters -> visibility/extraversion; smaller -> focus/introversion.\n"
        "- Wider spacing -> independence/openness; cramped -> need for structure/social caution.\n"
        "- Heavier pressure -> higher energy/intensity; lighter -> sensitivity/introversion.\n"
        "- Higher connectivity -> conscientiousness/structure.\n"
        "- More open loops -> openness; closed loops -> privacy/caution.\n\n"
        "OCEAN -> GUIDANCE (STUDENT):\n"
        "- High C -> planners/checklists/stretch goals; Low C -> Pomodoro + micro-deadlines.\n"
        "- High N -> stress hygiene (breathwork/journaling/sleep).\n"
        "- High O -> creative latitude; Low O -> scaffolded steps.\n"
        "- Low E -> small groups; High E -> presentations/debates.\n"
        "- Low A -> team contracts; High A -> peer support roles.\n\n"
        "OCEAN -> GUIDANCE (POLICE/REHAB):\n"
        "- High N -> self-regulation drills, trigger tracking, de-escalation scripts.\n"
        "- Low C -> structured day blocks, visual schedules, task rehearsal.\n"
        "- Low A -> prosocial skills: perspective-taking, respectful requests.\n"
        "- High E -> supervised group/vocational tasks.\n"
        "- High O -> constructive creative outlets.\n\n"
        "Return STRICT JSON only (no markdown, no prose outside JSON). "
        "Include a 'final_conclusion' field as a single sentence. "
        "Return STRICT JSON only and include: personality_label, career_matches (array of {title, fit_reason}), and final_conclusion."
    )

    user_payload = {
        "subject_id": subject_id,
        "audience_profile": profile,
        "ocean_scores": ocean,
        "confidence": confidence,
        "observed_cues": observed_cues,
        "metrics_raw": metrics_raw
    }

    client = OpenAI(api_key=api_key)
    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=0.4,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)}
            ]
        )
        text = (resp.choices[0].message.content or "").strip().strip("`").strip()
        return json.loads(text) if text.startswith("{") and text.endswith("}") else text
    except Exception as e:
        return f"OpenAI error: {e}"

# ---------------------------
# UI
# ---------------------------

st.title("✍️ Antarlekh — Handwriting Personality (No-Backend Demo)")
st.caption("Education-focused, non-diagnostic prototype. Images stay local; only numeric features may be sent to OpenAI for wording.")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("OpenAI API Key (optional)", type="password", value=os.getenv("OPENAI_API_KEY", ""))
    openai_model = st.selectbox("OpenAI model", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"], index=0)

    st.subheader("Profile")
    profile = st.selectbox("Audience Profile", ["student", "police_rehab"], index=0)
    subject_id = st.text_input("Subject ID (optional)", value="anonymous")

    st.subheader("Overlays")
    show_baseline = st.checkbox("Baseline", value=True)
    show_slant = st.checkbox("Slant ticks", value=True)
    show_boxes = st.checkbox("Letter boxes", value=False)

    st.divider()
    st.markdown("**Export**")
    include_image_in_export = st.checkbox("Embed preview image in JSON", value=False)

# Upload area
col_left, col_right = st.columns([1.1, 0.9], gap="large")

with col_left:
    uploaded = st.file_uploader("Upload a clear photo/scan of handwritten text (PNG/JPG)", type=["png", "jpg", "jpeg"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded", width="stretch")

        # Preprocess
        bgr = pil_to_cv(image)
        gray = to_gray(bgr)
        gray_deskew, skew_angle = deskew(gray)
        binary = binarize(gray_deskew)

        st.markdown(f"Skew corrected by **{skew_angle:.2f}°**. Toggle overlays on the right to visualize features.")

        # Overlays
        vis = draw_overlays(cv2.cvtColor(gray_deskew, cv2.COLOR_GRAY2BGR), binary,
                            show_baseline=show_baseline, show_slant=show_slant, show_boxes=show_boxes)
        st.image(cv_to_pil(vis), caption="Preprocess + Overlays", width="stretch")

        # Metrics
        with st.expander("Computed Metrics", expanded=True):
            baseline_slope = estimate_baseline_slope(binary)
            slant_deg = estimate_slant(binary)
            avg_letter_height = estimate_letter_size(binary)
            avg_word_spacing = estimate_word_spacing(binary)
            margin_left, margin_right = estimate_margins(binary)
            pressure_index = estimate_pressure(gray_deskew, binary)
            connectivity_ratio = estimate_connectivity(binary)
            loop_openness = estimate_loops(binary)

            m = Metrics(
                baseline_slope=baseline_slope,
                slant_deg=slant_deg,
                avg_letter_height=avg_letter_height,
                avg_word_spacing=avg_word_spacing,
                margin_left=margin_left,
                margin_right=margin_right,
                pressure_index=pressure_index,
                connectivity_ratio=connectivity_ratio,
                loop_openness=loop_openness,
            )
            st.json(asdict(m))

        # Trait scores
        scores = map_to_bigfive(m)

with col_right:
    if uploaded:
        st.subheader("Big Five (Demo Mapping)")
        radar = bigfive_radar(scores)
        st.plotly_chart(radar, width="stretch")

        # Confidence & audience-tailored recs
        conf = compute_confidence(gray_deskew, binary, scores)
        audit = audience_recommendations(scores, profile)

        st.subheader("Quality & Confidence")
        st.json(conf)

        st.subheader("Strengths / Risks / Recommendations")
        st.json(audit)

        # Optional immediate heuristic summary (no API)
        with st.expander("Immediate Heuristic Summary (no AI call)", expanded=False):
            lbl_heur = personality_label(scores)
            st.markdown(f"**Personality label:** {lbl_heur}")
            st.markdown("**Top career matches:**")
            for c in suggest_careers(scores)[:3]:
                st.write(f"- {c['title']} — {c['why']} (fit {c['fit_score']})")

        st.subheader("Narrative (AI)")
        if st.button("Generate Explanation with OpenAI"):
            msg = explain_with_openai(
                metrics=asdict(m),
                bigfive=scores,
                api_key=api_key,
                model=openai_model,
            )
            st.write(msg)
        else:
            st.info("Click the button to generate a careful, non-diagnostic summary using your metrics.")

        st.subheader("OpenAI — Full JSON Analysis (includes Final Personality & Careers)")
        if st.button("Generate Full JSON Analysis"):
            observed = []
            observed.append("slight right slant" if m.slant_deg > 3 else ("left slant" if m.slant_deg < -3 else "upright slant"))
            observed.append("medium pressure" if 0.35 < m.pressure_index < 0.7 else ("light pressure" if m.pressure_index <= 0.35 else "heavy pressure"))
            observed.append("consistent spacing" if m.avg_word_spacing > 4 else "tight spacing")
            observed.append("baseline fairly straight" if abs(m.baseline_slope) < 4 else "baseline wavering")

            result = full_analysis_openai(
                subject_id=subject_id,
                metrics={**asdict(m), "skew_correction_deg": float(skew_angle)},
                ocean=scores,
                confidence=conf,
                observed=observed,
                audience_profile=profile,
                api_key=api_key,
                model=openai_model,
            )

            if isinstance(result, dict):
                if result.get("personality_label"):
                    st.markdown(f"### 🧭 Final Personality: **{result['personality_label']}**")
                careers = result.get("career_matches", [])
                if careers:
                    st.markdown("#### 🎯 Suggested Career Paths")
                    for c in careers[:5]:
                        st.write(f"- **{c.get('title','')}** — {c.get('fit_reason','')}")
                if result.get("final_conclusion"):
                    st.success(result["final_conclusion"])
                st.code(json.dumps(result, indent=2), language="json")
            else:
                # Try to parse JSON; otherwise fallback
                try:
                    parsed = json.loads(result)
                    if parsed.get("personality_label"):
                        st.markdown(f"### 🧭 Final Personality: **{parsed['personality_label']}**")
                    careers = parsed.get("career_matches", [])
                    if careers:
                        st.markdown("#### 🎯 Suggested Career Paths")
                        for c in careers[:5]:
                            st.write(f"- **{c.get('title','')}** — {c.get('fit_reason','')}")
                    if parsed.get("final_conclusion"):
                        st.success(parsed["final_conclusion"])
                    st.code(json.dumps(parsed, indent=2), language="json")
                except Exception:
                    # Fallback (no JSON / API issues): use local heuristics
                    st.warning("Using local heuristic suggestions (no structured AI response).")
                    lbl = personality_label(scores)
                    st.markdown(f"### 🧭 Final Personality: **{lbl}**")
                    st.markdown("#### 🎯 Suggested Career Paths")
                    for c in suggest_careers(scores):
                        st.write(f"- **{c['title']}** — {c['why']} (fit {c['fit_score']})")
                    st.write(result)

        # ---------- Context Analysis section (guarded + persisted) ----------
        st.subheader("OpenAI — Context Analysis (Derivation Rules)")
        ctx = st.session_state.get("ctx_result", None)

        if st.button("Generate Context Analysis JSON"):
            observed = []
            observed.append("slight right slant" if m.slant_deg > 3 else ("left slant" if m.slant_deg < -3 else "upright slant"))
            observed.append("medium pressure" if 0.35 < m.pressure_index < 0.7 else ("light pressure" if m.pressure_index <= 0.35 else "heavy pressure"))
            observed.append("consistent spacing" if m.avg_word_spacing > 4 else "tight spacing")
            observed.append("baseline fairly straight" if abs(m.baseline_slope) < 4 else "baseline wavering")

            ctx = full_analysis_openai_context(
                subject_id=subject_id,
                profile=profile,
                ocean=scores,
                confidence=conf,
                observed_cues=observed,
                metrics_raw={**asdict(m), "skew_correction_deg": float(skew_angle)},
                api_key=api_key,
                model=openai_model
            )
            st.session_state["ctx_result"] = ctx

        if ctx is not None:
            if isinstance(ctx, dict):
                if ctx.get("final_conclusion"):
                    st.success(ctx["final_conclusion"])
                st.code(json.dumps(ctx, indent=2), language="json")
            else:
                try:
                    parsed = json.loads(ctx)
                    if parsed.get("final_conclusion"):
                        st.success(parsed["final_conclusion"])
                    st.code(json.dumps(parsed, indent=2), language="json")
                except Exception:
                    st.write(ctx)
        else:
            st.info("Click the button above to generate the context analysis JSON.")
    else:
        st.info("Upload a handwriting image to begin analysis.")

st.divider()
st.markdown(
    """
**Ethics & Limitations**: This is a research prototype for education. It may be inaccurate and is **not** a diagnostic tool.  
Results depend on image quality, writing conditions, and the simplified mapping used here. Use discretion and do not apply in high-stakes contexts.
"""
)

