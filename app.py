import hashlib
import html
import io
import json
import os
import shutil
import time
import unicodedata

import pandas as pd
import pytesseract
import streamlit as st
from PIL import Image
from google import genai
from google.genai import types

try:
    import fitz  
except ImportError:
    fitz = None
WIN_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if shutil.which("tesseract") is None and os.path.exists(WIN_PATH):
    pytesseract.pytesseract.tesseract_cmd = WIN_PATH

MODEL_NAME = "gemini-3.5-flash-lite"
LANGUAGES = {
    "English": ("en", "eng"),
    "Hindi": ("hi", "hin"),
    "Telugu": ("te", "tel"),
    "Tamil": ("ta", "tam"),
}
LANG_NAMES = {"en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil"}
PUNCT = ".,;:!?।"
MAX_PAGES = 3
MAX_WIDTH = 2500
UNCLEAR_COLOR = "#FDE68A"
CHANGED_COLOR = "#BBF7D0"

st.set_page_config(page_title="Multilingual OCR", layout="centered")

st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .stApp, [data-testid="stHeader"], [data-testid="stBottom"],
    [data-testid="stBottom"] > div {background-color: #FFFFFF !important;}
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div {background-color: #F3F4F6 !important;}
    .stApp, .stApp p, .stApp label, .stApp span, .stApp li, .stApp div,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {color: #1F2937 !important;}
    h1 {font-size: 1.6rem !important; font-weight: 600 !important;}
    h2, h3 {font-weight: 600 !important;}
    .stButton > button, [data-testid="stDownloadButton"] > button {
        background-color: #1E3A5F !important; border: 1px solid #1E3A5F !important;
        border-radius: 6px !important; width: 100%;
    }
    .stButton > button p, .stButton > button span,
    [data-testid="stDownloadButton"] > button p, [data-testid="stDownloadButton"] > button span {color: #FFFFFF !important;}
    .stButton > button:hover, [data-testid="stDownloadButton"] > button:hover {background-color: #16304F !important;}
    [data-baseweb="textarea"], [data-baseweb="base-input"], [data-baseweb="input"] {
        background-color: #FFFFFF !important; border-color: #D1D5DB !important;
    }
    textarea, input {background-color: #FFFFFF !important; color: #1F2937 !important;}
    [data-testid="stFileUploader"] section {background-color: #FFFFFF !important; border: 1px dashed #9CA3AF;}
    [data-testid="stFileUploader"] section * {color: #1F2937 !important;}
    [data-testid="stFileUploader"] button {background-color: #1E3A5F !important; border: 1px solid #1E3A5F !important;}
    [data-testid="stFileUploader"] button * {color: #FFFFFF !important;}
    [data-testid="stFileUploaderFile"] * {color: #1F2937 !important;}
    [data-testid="stExpander"] {background-color: #FFFFFF !important; border: 1px solid #E5E7EB !important;}
    .stApp table, .stApp th, .stApp td {color: #1F2937 !important; background-color: #FFFFFF !important;}
    .stApp th {background-color: #F3F4F6 !important;}
    .ocr-box {
        background-color: #F9FAFB; border: 1px solid #E5E7EB; border-radius: 8px;
        padding: 0.9rem 1rem; line-height: 1.9; font-size: 1.05rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
def cached(key, make):
    store = st.session_state.setdefault("store", {})
    if key not in store:
        store[key] = make()
    return store[key]


def shrink(img):
    if img.width > MAX_WIDTH:
        ratio = MAX_WIDTH / img.width
        img = img.resize((MAX_WIDTH, int(img.height * ratio)))
    return img


def load_pages(data, name):
    if name.lower().endswith(".pdf"):
        if fitz is None:
            raise RuntimeError("PDF support needs the pymupdf library.")
        doc = fitz.open(stream=data, filetype="pdf")
        images = []
        for i in range(min(len(doc), MAX_PAGES)):
            pix = doc[i].get_pixmap(dpi=200)
            images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
        return images, len(doc)
    return [Image.open(io.BytesIO(data)).convert("RGB")], 1


def ocr_image(img, tess_lang):
    d = pytesseract.image_to_data(img, lang=tess_lang, output_type=pytesseract.Output.DICT)
    rows = []
    for i, text in enumerate(d["text"]):
        if text.strip():
            rows.append({
                "word": text.strip(),
                "conf": float(d["conf"][i]),
                "line": "%s-%s-%s" % (d["block_num"][i], d["par_num"][i], d["line_num"][i]),
            })
    return pd.DataFrame(rows, columns=["word", "conf", "line"])


def keep_punct(old, new):
    if new and old and old[-1] in PUNCT and new[-1] not in PUNCT:
        return new + old[-1]
    return new


def ask_gemini(client, prompt, tries=4):
    for attempt in range(tries):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json", temperature=0
                ),
            )
            return response.text
        except Exception as e:
            if attempt == tries - 1 or ("503" not in str(e) and "429" not in str(e)):
                raise
            time.sleep(5 * (attempt + 1))


def correct_page(df, code, threshold, api_key):
    words = list(df["word"])
    unclear_idx = {i for i, c in enumerate(df["conf"]) if c < threshold}
    if not unclear_idx:
        return words, {}

    marked = []
    for i, w in enumerate(words):
        marked.append("[[" + str(i) + ":" + w + "]]" if i in unclear_idx else w)

    prompt = (
        "The text below is OCR output in " + LANG_NAMES[code] + ". "
        "Some words were read with low confidence and are marked like [[7:Dclhi]], "
        "where 7 is the word number. For each marked word, use the surrounding "
        "sentence to predict the correct word. Only repair misread words; do not "
        "rewrite or improve the text. If a marked word is already correct, return it "
        "unchanged. If a marked item is not a real word (a stray symbol or noise), "
        "return an empty string for it. Return only a JSON object that maps each word "
        "number to its corrected word, for example {\"7\": \"Delhi\", \"12\": \"\"}. "
        "Do not include words that are not marked.\n\nTEXT:\n" + " ".join(marked)
    )
    client = genai.Client(api_key=api_key)
    raw = ask_gemini(client, prompt).replace("```json", "").replace("```", "").strip()
    fixes = json.loads(raw)

    corrected = list(words)
    changes = {}
    for key, new_word in fixes.items():
        i = int(key)
        if i in unclear_idx and isinstance(new_word, str):
            new_word = keep_punct(words[i], new_word)
            changes[i] = (words[i], new_word)
            corrected[i] = new_word
    return corrected, changes


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def cer(ref, hyp):
    ref, hyp = clean(ref), clean(hyp)
    return edit_distance(ref, hyp) / max(len(ref), 1)


def wer(ref, hyp):
    ref, hyp = clean(ref).split(), clean(hyp).split()
    return edit_distance(ref, hyp) / max(len(ref), 1)


def to_html(words, marks, lines, color):
    out, parts, current = [], [], None
    for w, m, ln in zip(words, marks, lines):
        if ln != current and parts:
            out.append(" ".join(parts))
            parts = []
        current = ln
        if w == "":
            continue
        safe = html.escape(w)
        if m:
            safe = '<span style="background-color:%s;padding:0 3px;border-radius:3px">%s</span>' % (color, safe)
        parts.append(safe)
    if parts:
        out.append(" ".join(parts))
    return '<div class="ocr-box">' + "<br>".join(out) + "</div>"


def to_plain(words, lines):
    out, parts, current = [], [], None
    for w, ln in zip(words, lines):
        if ln != current and parts:
            out.append(" ".join(parts))
            parts = []
        current = ln
        if w != "":
            parts.append(w)
    if parts:
        out.append(" ".join(parts))
    return "\n".join(out) 
st.title("Multilingual OCR")
st.caption(
    "Reads a scan, photo or PDF, flags the words it is unsure about, "
    "and predicts the right word from the sentence around it."
)

api_key = None
try:
    api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

with st.sidebar:
    st.header("Your document")
    uploaded = st.file_uploader("Upload a scan, photo or PDF", type=["png", "jpg", "jpeg", "pdf"])
    language = st.radio("Language of the document", list(LANGUAGES.keys()))
    threshold = st.slider("Unclear-word cut-off (confidence)", 0, 100, 60)
    st.caption("Words below this confidence are checked by Gemini. Hindi and Telugu often improve at 80 to 90.")
    if api_key is None:
        api_key = st.text_input("Gemini API key", type="password")
    read_clicked = st.button("Read document")

if uploaded is None:
    st.info("Upload a document in the sidebar, choose its language and click Read document.")
    st.stop()

data = uploaded.getvalue()
file_id = hashlib.md5(data).hexdigest()
code, tess_lang = LANGUAGES[language]

if read_clicked:
    st.session_state.active = (file_id, code)
if st.session_state.get("active") != (file_id, code):
    st.info("Click Read document in the sidebar.")
    st.stop()

try:
    with st.spinner("Reading the document..."):
        images, total_pages = cached(("imgs", file_id), lambda: load_pages(data, uploaded.name))
        ocr_pages = cached(
            ("ocr", file_id, code),
            lambda: [ocr_image(shrink(im), tess_lang) for im in images],
        )
except Exception as e:
    st.error("Could not read this file: " + str(e)[:200])
    st.stop()

if total_pages > MAX_PAGES:
    st.caption("Only the first " + str(MAX_PAGES) + " of " + str(total_pages) + " pages are read.")

if all(len(df) == 0 for df in ocr_pages):
    st.warning("No text was found. Check the language setting and the image quality.")
    st.stop()

if not api_key:
    st.warning("Add your Gemini API key in the sidebar to get predictions for the unclear words.")

all_before, all_after, plain_pages = [], [], []
n_words = n_unclear = 0
conf_sum = 0.0

for p, df in enumerate(ocr_pages):
    if len(df) == 0:
        continue
    words = list(df["word"])
    confs = list(df["conf"])
    lines = list(df["line"])
    marks = [c < threshold for c in confs]
    n_words += len(words)
    n_unclear += sum(marks)
    conf_sum += sum(confs)

    corrected, changes = words, {}
    if api_key and any(marks):
        try:
            with st.spinner("Predicting the unclear words on page " + str(p + 1) + "..."):
                corrected, changes = cached(
                    ("fix", file_id, code, p, threshold),
                    lambda: correct_page(df, code, threshold, api_key),
                )
        except Exception as e:
            st.warning("Gemini could not be reached for page " + str(p + 1) + ": " + str(e)[:150])

    changed = [i in changes and changes[i][1] != changes[i][0] for i in range(len(words))]
    all_before += words
    all_after += corrected
    plain_pages.append(to_plain(corrected, lines))

    if len(ocr_pages) > 1:
        st.subheader("Page " + str(p + 1))
    st.markdown("**Extracted text** (unclear words highlighted)")
    st.markdown(to_html(words, marks, lines, UNCLEAR_COLOR), unsafe_allow_html=True)
    st.markdown("**Corrected text** (changed words highlighted)")
    st.markdown(to_html(corrected, changed, lines, CHANGED_COLOR), unsafe_allow_html=True)

    rows = []
    for i, flagged in enumerate(marks):
        if flagged:
            if i in changes:
                predicted = changes[i][1] if changes[i][1] != "" else "(removed)"
            else:
                predicted = "-"
            rows.append({"Word": words[i], "Confidence": round(confs[i]), "Predicted": predicted})
    if rows:
        st.markdown("**Unclear words**")
        st.table(pd.DataFrame(rows))

st.markdown("---")
st.write(
    "**" + str(n_words) + "** words read, mean confidence **"
    + str(round(conf_sum / max(n_words, 1), 1)) + "**, **" + str(n_unclear)
    + "** below the cut-off of " + str(threshold) + "."
)

st.download_button(
    "Download corrected text",
    data="\n\n".join(plain_pages).encode("utf-8"),
    file_name="corrected_text.txt",
    mime="text/plain",
)

with st.expander("Check accuracy (optional)"):
    st.write("Paste the correct text of this document to measure the error rates.")
    reference = st.text_area("Correct text", height=150)
    if reference.strip():
        before_text, after_text = " ".join(all_before), " ".join(all_after)
        st.table(pd.DataFrame(
            {
                "CER %": [round(100 * cer(reference, before_text), 1), round(100 * cer(reference, after_text), 1)],
                "WER %": [round(100 * wer(reference, before_text), 1), round(100 * wer(reference, after_text), 1)],
            },
            index=["OCR only", "After Gemini"],
        ))
        st.caption("CER is the share of characters that are wrong, and WER the share of words. Lower is better.")