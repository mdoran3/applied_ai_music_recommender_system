"""
RAG-based music recommender entry point.

Usage:
    python -m src.rag_main
    python -m src.rag_main "focus music for late-night coding"

Requires:
    GEMINI_API_KEY environment variable set (or in .env file).
"""

import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from src.rag_recommender import load_songs, build_index, retrieve, generate

DATA_DIR    = Path(__file__).parent.parent / "data"
CSV_PATH    = DATA_DIR / "songs.csv"
CACHE_PATH  = DATA_DIR / "embeddings_cache.json"


def main() -> None:
    # ── 1. Load songs ────────────────────────────────────────────────────────
    songs = load_songs(str(CSV_PATH))

    # ── 2. Build / load embedding index ─────────────────────────────────────
    first_run = not CACHE_PATH.exists()
    if first_run:
        print("First run: downloading embedding model (~80 MB) and indexing songs…")
    else:
        print("Loading embedding index from cache…")

    embeddings = build_index(songs, cache_path=str(CACHE_PATH))
    print(f"Ready — {len(songs)} songs indexed.\n")

    # ── 3. Get query ─────────────────────────────────────────────────────────
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("What kind of music are you looking for? > ").strip()

    if not query:
        print("No query provided.")
        return

    # ── 4. Semantic retrieval ─────────────────────────────────────────────────
    print(f'\nSearching for: "{query}"\n')
    candidates = retrieve(query, songs, embeddings, k=7)

    print("Top candidates by semantic similarity:")
    for i, (song, score) in enumerate(candidates):
        print(f"  {i + 1}. {song['title']} — {song['artist']}  (score: {score:.3f})")

    # ── 5. LLM generation ────────────────────────────────────────────────────
    print("\n─── Claude's recommendations ───────────────────────────────────\n")
    generate(query, candidates)


if __name__ == "__main__":
    main()
