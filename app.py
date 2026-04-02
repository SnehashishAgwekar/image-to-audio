import streamlit as st
from PIL import Image
import torch
import os
import io
from gtts import gTTS
from transformers import BlipProcessor, BlipForConditionalGeneration
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Image to Story",
    page_icon="🎙️",
    layout="centered",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;600;700&family=Playfair+Display:ital@1&display=swap');

    html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

    .main-title {
        font-size: 2.6rem; font-weight: 700;
        background: linear-gradient(135deg, #f97316, #ec4899, #8b5cf6);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center; color: #94a3b8; font-size: 1rem;
        margin-bottom: 2rem; font-style: italic;
        font-family: 'Playfair Display', serif;
    }
    .step-badge {
        display: inline-block;
        background: linear-gradient(135deg, #f97316, #ec4899);
        color: white; border-radius: 20px; padding: 2px 12px;
        font-size: 0.75rem; font-weight: 600; margin-bottom: 0.4rem;
    }
    .genre-badge {
        display: inline-block; border-radius: 20px;
        padding: 3px 14px; font-size: 0.8rem; font-weight: 600;
    }
    .story-box {
        background: #1e1b4b; border: 1px solid #4338ca; border-radius: 12px;
        padding: 1.4rem; color: #e0e7ff; font-size: 1.05rem;
        line-height: 1.9; font-family: 'Playfair Display', serif;
    }
    .caption-box {
        background: #0f172a; border-left: 4px solid #f97316;
        border-radius: 0 6px 6px 0; padding: 0.8rem 1.2rem;
        color: #cbd5e1; font-size: 0.95rem; margin-top: 0.5rem;
    }
    .pipeline-step {
        background: #0f172a; border: 1px solid #1e293b; border-radius: 8px;
        padding: 0.6rem 1rem; margin: 4px 0; color: #94a3b8; font-size: 0.85rem;
    }
    .stButton > button {
        background: linear-gradient(135deg, #f97316, #ec4899);
        color: white; border: none; border-radius: 8px;
        padding: 0.6rem 2rem; font-size: 1rem; font-weight: 600;
        width: 100%; transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.88; color: white; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Genre Config
# ─────────────────────────────────────────────
GENRES = {
    "✨ Cinematic": {
        "color": "#8b5cf6",
        "system": (
            "You are a cinematic storyteller. Write a vivid, emotionally resonant story "
            "of exactly {length} sentences based on the image caption. "
            "Use rich visual language and a compelling narrative arc. "
            "Do NOT start with 'Once upon a time'."
        ),
    },
    "👻 Horror": {
        "color": "#dc2626",
        "system": (
            "You are a horror writer. Write a dark, unsettling, and suspenseful story "
            "of exactly {length} sentences based on the image caption. "
            "Build dread slowly. Use eerie details. Leave something unexplained. "
            "Do NOT start with 'Once upon a time'."
        ),
    },
    "💕 Romance": {
        "color": "#ec4899",
        "system": (
            "You are a romance novelist. Write a warm, heartfelt, emotionally rich story "
            "of exactly {length} sentences based on the image caption. "
            "Focus on connection, longing, or a tender moment. "
            "Do NOT start with 'Once upon a time'."
        ),
    },
    "🚀 Sci-Fi": {
        "color": "#06b6d4",
        "system": (
            "You are a science fiction author. Write an imaginative, futuristic story "
            "of exactly {length} sentences based on the image caption. "
            "Introduce a unique technology, alien world, or speculative concept. "
            "Do NOT start with 'Once upon a time'."
        ),
    },
    "🧙 Fantasy": {
        "color": "#10b981",
        "system": (
            "You are a fantasy author. Write a magical and adventurous story "
            "of exactly {length} sentences based on the image caption. "
            "Include magical elements, ancient lore, or an epic quest. "
            "Do NOT start with 'Once upon a time'."
        ),
    },
    "😄 Comedy": {
        "color": "#f59e0b",
        "system": (
            "You are a comedic writer. Write a funny, witty, lighthearted story "
            "of exactly {length} sentences based on the image caption. "
            "Use humor, irony, or absurdity. Make the reader smile. "
            "Do NOT start with 'Once upon a time'."
        ),
    },
}

LENGTH_MAP = {
    "Short (3 sentences)": "3",
    "Medium (5 sentences)": "5",
    "Long (7 sentences)": "7",
}

LANG_LABELS = {
    "en": "🇬🇧 English", "hi": "🇮🇳 Hindi",
    "fr": "🇫🇷 French", "es": "🇪🇸 Spanish",
    "de": "🇩🇪 German", "ja": "🇯🇵 Japanese",
}

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")
    groq_api_key = st.text_input(
        "Groq API Key", type="password",
        help="Get your free key at console.groq.com",
        value=os.getenv("GROQ_API_KEY", ""),
    )
    st.markdown("---")
    st.markdown("### 🎛️ Story Controls")

    genre = st.selectbox(
        "Story Genre", options=list(GENRES.keys()), index=0,
        help="Each genre uses a different AI prompt to shape tone and style.",
    )
    story_length = st.select_slider(
        "Story Length", options=list(LENGTH_MAP.keys()),
        value="Medium (5 sentences)",
        help="Controls how many sentences the AI generates.",
    )
    creativity = st.slider(
        "Creativity (Temperature)",
        min_value=0.1, max_value=1.5, value=0.85, step=0.05,
        help="Higher = more creative. Lower = more focused.",
    )
    tts_lang = st.selectbox(
        "Audio Language", options=list(LANG_LABELS.keys()),
        format_func=lambda x: LANG_LABELS[x],
        help="Language for the audio narration.",
    )

    st.markdown("---")
    st.markdown("**Stack:**")
    st.markdown("🖼️ BLIP — Image Captioning")
    st.markdown("🧠 LLaMA 3.3 via Groq — Story LLM")
    st.markdown("🔗 LangChain — Prompt Orchestration")
    st.markdown("🔊 gTTS — Text to Speech")
    st.caption("All models free to use!")

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown('<div class="main-title">🎙️ Image to Story</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Upload an image → AI reads it → LLM crafts a story → hear it spoken aloud</div>',
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# Model Loader
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_blip():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return processor, model

# ─────────────────────────────────────────────
# Core Functions
# ─────────────────────────────────────────────
def caption_image(image: Image.Image) -> str:
    processor, model = load_blip()
    inputs = processor(image, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=60)
    return processor.decode(out[0], skip_special_tokens=True)


def generate_story(caption: str, api_key: str, genre: str, length_key: str, temperature: float) -> str:
    num_sentences = LENGTH_MAP[length_key]
    system_prompt = GENRES[genre]["system"].format(length=num_sentences)

    llm = ChatGroq(
        api_key=api_key,
        model_name="llama-3.3-70b-versatile",
        temperature=temperature,
        max_tokens=600,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Image caption: {caption}\n\nWrite the story now."),
    ])
    chain = prompt | llm
    return (chain.invoke({"caption": caption})).content.strip()


def text_to_speech(text: str, lang: str = "en") -> bytes:
    tts = gTTS(text=text, lang=lang, slow=False)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


# ─────────────────────────────────────────────
# Main UI
# ─────────────────────────────────────────────
st.markdown('<span class="step-badge">STEP 1 — Upload Image</span>', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Upload an image", type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed",
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, use_column_width=True, caption="Your uploaded image")

    # Settings summary pill
    genre_color = GENRES[genre]["color"]
    st.markdown(
        f'<div style="margin:0.8rem 0 0.4rem">'
        f'<span class="genre-badge" style="background:{genre_color}22;color:{genre_color};border:1px solid {genre_color}55">{genre}</span>'
        f'&nbsp;&nbsp;<span style="color:#64748b;font-size:0.85rem">'
        f'{story_length} &nbsp;·&nbsp; Creativity: {creativity} &nbsp;·&nbsp; Audio: {LANG_LABELS[tts_lang]}'
        f'</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<span class="step-badge">STEP 2 — Generate</span>', unsafe_allow_html=True)

    if st.button("✨ Generate Story & Audio"):

        if not groq_api_key:
            st.error("⚠️ Please enter your Groq API key in the sidebar.")
            st.stop()

        # Pipeline tracker
        with st.expander("🔍 Pipeline steps", expanded=True):
            step1 = st.empty()
            step2 = st.empty()
            step3 = st.empty()
            step1.markdown('<div class="pipeline-step">⏳ Step 1/3 — BLIP reading image...</div>', unsafe_allow_html=True)
            step2.markdown('<div class="pipeline-step">⌛ Step 2/3 — LLaMA generating story...</div>', unsafe_allow_html=True)
            step3.markdown('<div class="pipeline-step">⌛ Step 3/3 — gTTS converting to audio...</div>', unsafe_allow_html=True)

        # ── 1. Caption ───────────────────────────
        with st.spinner("🖼️ BLIP is reading your image..."):
            try:
                caption = caption_image(image)
                step1.markdown(
                    f'<div class="pipeline-step">✅ Step 1/3 — BLIP caption: <em>"{caption}"</em></div>',
                    unsafe_allow_html=True,
                )
            except Exception as e:
                st.error(f"Image captioning failed: {e}")
                st.stop()

        st.markdown('<span class="step-badge">IMAGE CAPTION</span>', unsafe_allow_html=True)
        st.markdown(f'<div class="caption-box">📸 {caption}</div>', unsafe_allow_html=True)

        # ── 2. Story ─────────────────────────────
        with st.spinner(f"🧠 LLaMA 3.3 writing a {genre} story..."):
            try:
                story = generate_story(caption, groq_api_key, genre, story_length, creativity)
                step2.markdown(
                    f'<div class="pipeline-step">✅ Step 2/3 — Story generated ({len(story.split())} words)</div>',
                    unsafe_allow_html=True,
                )
            except Exception as e:
                st.error(f"Story generation failed: {e}")
                st.stop()

        st.markdown(
            f'<span class="step-badge">GENERATED STORY</span>&nbsp;'
            f'<span class="genre-badge" style="background:{genre_color}22;color:{genre_color};border:1px solid {genre_color}55">{genre}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(f'<div class="story-box">{story}</div>', unsafe_allow_html=True)
        st.download_button(
            "⬇️ Download Story (.txt)", data=story,
            file_name="story.txt", mime="text/plain",
        )

        # ── 3. Audio ─────────────────────────────
        with st.spinner("🔊 Converting to speech with gTTS..."):
            try:
                audio_bytes = text_to_speech(story, lang=tts_lang)
                step3.markdown(
                    '<div class="pipeline-step">✅ Step 3/3 — Audio ready</div>',
                    unsafe_allow_html=True,
                )
            except Exception as e:
                st.error(f"Audio generation failed: {e}")
                st.stop()

        st.markdown('<span class="step-badge">STEP 3 — Listen</span>', unsafe_allow_html=True)
        st.audio(audio_bytes, format="audio/mp3")
        st.download_button(
            "⬇️ Download Audio (.mp3)", data=audio_bytes,
            file_name="story_audio.mp3", mime="audio/mpeg",
        )

        st.success("✅ All done! Your image has been turned into a story and audio.")
