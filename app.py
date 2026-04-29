from pathlib import Path
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

from src.rag_recommender import load_songs, build_index, retrieve

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Music Recommender",
    page_icon="🎵",
    layout="centered",
)

DATA_DIR = Path(__file__).parent / "data"

MOOD_EMOJI = {
    "happy": "😊", "chill": "😌", "intense": "🔥", "focused": "🎯",
    "moody": "🌙", "energetic": "⚡", "romantic": "❤️",
    "melancholic": "💙", "peaceful": "🕊️", "sad": "😢", "relaxed": "🛋️",
}

# ── Load index once and cache it ──────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading song catalog…")
def get_index():
    songs = load_songs(str(DATA_DIR / "songs.csv"))
    embeddings = build_index(songs, cache_path=str(DATA_DIR / "embeddings_cache.json"))
    return songs, embeddings

songs, embeddings = get_index()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("<h1 style='text-align: center;'>🎵 Recommend That 🎵</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: gray;'>Describe what you want to hear in plain English and get AI-powered recommendations.</p>", unsafe_allow_html=True)
st.divider()

# ── Search input ──────────────────────────────────────────────────────────────
query = st.text_input(
    "What kind of music are you looking for?",
    placeholder="e.g. something chill to study to late at night",
    label_visibility="visible",
)

GENRES = ["Any"] + sorted([
    "A Cappella", "Afro-Cuban", "Afrobeats", "Alternative Rock", "Ambient",
    "Americana", "Art Pop", "Blues", "Bluegrass", "Bossa Nova", "Classic Rock",
    "Classical", "Country", "Dance", "Dance Pop", "Drum & Bass", "Dubstep",
    "EDM", "Experimental", "Flamenco", "Folk", "Funk", "Gospel", "Grunge",
    "Hard Rock", "Hip-Hop", "House", "Indie Pop", "Indie Rock", "Jazz",
    "K-Pop", "Latin", "Lofi", "Metal", "New Age", "Opera", "Orchestral",
    "Pop", "Punk", "R&B", "Rap", "Reggae", "Samba", "Singer-Songwriter",
    "Soul", "Soundtrack", "Synth-Pop", "Synthwave", "Techno", "Trance", "Trap",
])

genre_filter = st.selectbox("Filter by genre (optional)", GENRES)
search = st.button("Find Music", type="primary", use_container_width=True)

# ── Results ───────────────────────────────────────────────────────────────────
if search and query.strip():
    import numpy as np
    if genre_filter != "Any":
        indices = [i for i, s in enumerate(songs) if s["genre"].lower() == genre_filter.lower()]
        pool_songs = [songs[i] for i in indices]
        pool_embeddings = embeddings[indices] if indices else embeddings
    else:
        pool_songs = songs
        pool_embeddings = embeddings

    if not pool_songs:
        st.warning(f"No songs found in the **{genre_filter}** genre. Try a different genre or select Any.")
        st.stop()

    k = min(5, len(pool_songs))
    candidates = retrieve(query.strip(), pool_songs, pool_embeddings, k=k)

    # — Candidate cards ——————————————————————————————————————————————————————
    st.divider()
    st.subheader("Here's Your Top 5 Matches")
    # st.caption("Songs selected by semantic similarity to your request.")

    for i, (song, score) in enumerate(candidates):
        mood_icon = MOOD_EMOJI.get(song["mood"], "🎵")
        with st.container(border=True):
            rank_col, info_col, score_col = st.columns([0.5, 4, 1.5])
            with rank_col:
                st.markdown(f"## {i + 1}")
            with info_col:
                st.markdown(f"**{song['title']}** — *{song['artist']}*")
                st.caption(
                    f"{mood_icon} {song['mood'].title()}  ·  "
                    f"{song['genre'].title()}  ·  "
                    f"Energy {song['energy']:.0%}"
                )
            with score_col:
                st.metric("Match", f"{score:.0%}")


elif search and not query.strip():
    st.warning("Please enter a search query first.")
