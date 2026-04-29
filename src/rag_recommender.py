import csv
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional

_embed_model = None


def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embed_model


def load_songs(csv_path: str) -> List[Dict]:
    songs = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            songs.append({
                "id":           int(row["id"]),
                "title":        row["title"],
                "artist":       row["artist"],
                "genre":        row["genre"],
                "mood":         row["mood"],
                "energy":       float(row["energy"]),
                "tempo_bpm":    float(row["tempo_bpm"]),
                "valence":      float(row["valence"]),
                "danceability": float(row["danceability"]),
                "acousticness": float(row["acousticness"]),
                "description":  row.get("description", ""),
            })
    return songs


def build_index(songs: List[Dict], cache_path: Optional[str] = None) -> np.ndarray:
    """Embed song descriptions and return a (num_songs, dim) float32 matrix.

    If cache_path is given, saves/loads from disk so the model only runs once.
    """
    cache = Path(cache_path) if cache_path else None

    if cache and cache.exists():
        data = json.loads(cache.read_text())
        return np.array(data["embeddings"], dtype=np.float32)

    model = _get_embed_model()
    descriptions = [s["description"] for s in songs]
    embeddings = model.encode(
        descriptions,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32,
    ).astype(np.float32)

    if cache:
        cache.write_text(json.dumps({"embeddings": embeddings.tolist()}))

    return embeddings


def retrieve(
    query: str,
    songs: List[Dict],
    embeddings: np.ndarray,
    k: int = 7,
) -> List[Tuple[Dict, float]]:
    """Return the top-k songs whose descriptions are most similar to the query."""
    model = _get_embed_model()
    q_emb = model.encode(
        [query],
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0].astype(np.float32)

    # Cosine similarity is just a dot product because both sides are L2-normalised.
    scores = embeddings @ q_emb
    top_idx = np.argsort(scores)[::-1][:k]
    return [(songs[i], float(scores[i])) for i in top_idx]


def _build_prompt(query: str, candidates: List[Tuple[Dict, float]]) -> tuple:
    system = (
        "You are a music recommendation assistant. "
        "Given a listener's request and a shortlist of 5 candidate songs, "
        "rank them from best to worst fit, give one sentence of reasoning per song, "
        "then finish with a clearly labelled Top 3 Picks section."
    )
    candidate_block = "\n\n".join(
        f"{i + 1}. \"{s['title']}\" by {s['artist']}\n"
        f"   Genre: {s['genre']} | Mood: {s['mood']} | Energy: {s['energy']:.2f}\n"
        f"   Description: {s['description']}"
        for i, (s, _score) in enumerate(candidates)
    )
    prompt = (
        f"The listener is looking for: \"{query}\"\n\n"
        f"Candidate songs:\n{candidate_block}\n\n"
        "Rank these from best to worst fit for the request, "
        "with a one-sentence explanation for each. "
        "Then give a **Top 3 Picks** summary at the end."
    )
    return system, prompt


def generate_stream(query: str, candidates: List[Tuple[Dict, float]]):
    """Yield text chunks from Gemini — usable by both CLI and Streamlit."""
    import os
    import google.generativeai as genai

    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    system, prompt = _build_prompt(query, candidates)

    model = genai.GenerativeModel(
        model_name="gemini-2.0-flash-lite",
        system_instruction=system,
    )
    for chunk in model.generate_content(prompt, stream=True):
        yield chunk.text


def generate(query: str, candidates: List[Tuple[Dict, float]]) -> None:
    """Print streaming recommendations to stdout (CLI entry point)."""
    for text in generate_stream(query, candidates):
        print(text, end="", flush=True)
    print()
