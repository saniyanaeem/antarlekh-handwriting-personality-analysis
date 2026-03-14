# Antarlekh — Handwriting Personality Analysis Platform

Antarlekh is a Streamlit-based, educational application for analyzing handwriting images and inferring Big Five (OCEAN) personality traits. Intended for both students (learning styles, motivation) and police/rehabilitation officers (behavioral tendencies), it is themed in olive green and beige for calm, clarity, and professionalism.

---

## Features
- Upload and preprocess scanned handwriting (JPG/PNG)
- Automated extraction of key graphology features
- Explainable OCEAN trait inference with confidence
- Role-based, AI-generated interpretations (Student, Police/Rehab)
- Elegant 2-column UI with previews, visual guides, and radar charts
- Downloadable JSON report (optionally with image)
- All app logic runs client-side (Streamlit; no extra backend)

## Setup (Windows Recommended)

1. **Clone Repo & Enter Folder**
2. **(Optional) Create Virtual Environment:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Run the App:**
   ```bash
   streamlit run app.py
   ```

## Usage Guide
1. Upload a handwriting sample (JPG/PNG).
2. Examine preprocessing and toggle overlays (slant, baseline, boxes).
3. Review extracted handwriting metrics and their OCEAN mapping.
4. Choose Student or Police/Rehab profile for analysis.
5. Generate and review tailored AI explanations (narrative, JSON, context analysis).
6. Export your session as JSON (optionally includes preview image data).

## ⚠️ Ethics & Limitations
- **Antarlekh is for educational and research purposes only!**
- All output is suggestive, not diagnostic, and must not be used for legal or clinical decisions.
- System performance, trait mapping, and interpretations depend on handwriting quality and followed heuristics.
- For the full limitations and ethics statement, see the app footer and code documentation.

---

© 2025 Antarlekh Project
