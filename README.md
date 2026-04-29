# 🎵 Recommend That

A natural language music recommender built with semantic search and a Streamlit UI.

[Video Walkthrough](https://www.loom.com/share/ffa56616323645748ae976352914186d)

---

## Original Project

The original project was a **rule-based music recommender** called *Music Recommender Simulation*. It represented songs and users as structured data — each song had a genre, mood, energy, and valence, and each user had a `UserProfile` storing their preferred values for those same fields. A hand-crafted scoring formula ranked songs by computing a weighted sum of categorical matches (genre, mood) and numeric proximity scores (energy, valence), with genre weighted heaviest at 4× and valence lightest at 1×. The system could explain *why* each song was recommended, but it could only match on exact keywords — it had no understanding of natural language and required the user to know the exact genre and mood labels in the dataset.

---

## Summary

**Recommend That** lets you describe what you want to hear in plain English — *"something melancholic for a rainy Sunday"* or *"high-energy workout music"* — and returns the five best-matching songs from an 820-song catalog. Instead of requiring the user to pick from dropdown menus or match keyword labels, the system understands the *meaning* of your request and finds songs whose natural language descriptions are semantically closest to it. An optional genre filter lets you narrow the search pool before retrieval runs.

---

## Architecture Overview

The system is built as a **RAG (Retrieval-Augmented Generation)** pipeline with three phases:

**1. Knowledge Base Construction (one-time setup)**
Each song in `data/songs.csv` has a hand-written natural language description (1–2 sentences describing its feel, sound, and use case). At first launch, the `all-MiniLM-L6-v2` sentence transformer embeds all 820 descriptions into a float32 matrix, which is saved to `data/embeddings_cache.json` so it only runs once.

**2. Query & Retrieval (runtime)**
When the user submits a query, the same model embeds the query string into the same vector space. If a genre filter is selected, the song pool is narrowed first. Cosine similarity (a dot product, since all vectors are L2-normalised) ranks every song against the query and returns the top 5.

**3. Results Display**
The five results appear as ranked cards in the Streamlit UI showing title, artist, mood, genre, energy level, and a match percentage.

![RAG System Diagram](assets/rag_system_diagram.mmd)

> Open `assets/rag_system_diagram.html` in a browser to see the interactive rendered diagram.

---

## Setup Instructions

### Prerequisites

- Python 3.9+ (miniconda recommended)
- A free [Google AI Studio](https://aistudio.google.com) API key (only needed if re-enabling the AI generation feature)

### Steps

1. **Clone the repo and enter the project directory:**

   ```bash
   git clone https://github.com/mdoran3/applied_ai_music_recommender_system.git
   cd applied_ai_music_recommender
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Create a `.env` file** in the project root (only needed for the Gemini generation feature):

   ```
   GEMINI_API_KEY=your_key_here
   ```

4. **Run the Streamlit app:**

   ```bash
   streamlit run app.py
   ```

   The first launch will download the `all-MiniLM-L6-v2` model (~80 MB) and build the embedding cache. This takes about 1–2 minutes. Subsequent launches load instantly from cache.

5. **Run the CLI version** (optional):

   ```bash
   python -m src.rag_main "focus music for late-night coding"
   ```

### Running Tests

```bash
pytest
```

---

## Sample Interactions

### Example 1 — Late-night study session

**Input:** `something chill to study to late at night`
**Genre filter:** Lofi

**Top results:**
1. Midnight Coding — LoRoom · Chill · Lofi · Energy 42% · Match 91%
2. 2am Drive — NightDrive · Chill · Lofi · Energy 38% · Match 88%
3. Rainy Window — SoftGlow · Peaceful · Lofi · Energy 30% · Match 85%

---

### Example 2 — High-energy workout

**Input:** `fast aggressive music to push through a hard workout`
**Genre filter:** Any

**Top results:**
1. Killing in the Name — Rage Against the Machine · Intense · Alternative Rock · Energy 94% · Match 89%
2. Master of Puppets — Metallica · Intense · Metal · Energy 95% · Match 87%
3. Pump It — Black Eyed Peas · Energetic · Hip-Hop · Energy 88% · Match 84%

---

### Example 3 — Romantic dinner

**Input:** `romantic background music for a dinner at home`
**Genre filter:** Bossa Nova

**Top results:**
1. The Girl from Ipanema — Astrud Gilberto · Romantic · Bossa Nova · Energy 45% · Match 93%
2. Corcovado — João Gilberto · Romantic · Bossa Nova · Energy 38% · Match 90%
3. Wave — Tom Jobim · Peaceful · Bossa Nova · Energy 42% · Match 88%

---

## Design Decisions

**Why semantic search instead of rule-based scoring?**
The original scoring formula required exact keyword matches — a user who typed "upbeat" would get nothing if the catalog used "energetic" instead. Semantic embeddings solve this: the model understands that "upbeat", "energetic", and "lively" point to the same musical feeling. The trade-off is interpretability — a cosine similarity score is less explainable than "genre matched, mood matched, energy diff = 0.12."

**Why `all-MiniLM-L6-v2`?**
It runs fully locally (no API key, no cost, no latency), is small enough (~80 MB) to download on first run, and produces strong semantic similarity results for short descriptive text. A larger model like `text-embedding-3-large` would produce marginally better embeddings but would require an API call and a cost per query.

**Why hand-written song descriptions instead of auto-generated ones?**
Auto-generated descriptions from a template (e.g. "A [mood] [genre] song with energy [X]") would produce embeddings that cluster by tag rather than by feel. Human-written descriptions capture nuance — "the sound of catastrophe and nuclear grief" retrieves differently than "intense classical music."

**Why numpy instead of a vector database (FAISS, Chroma)?**
With 820 songs, a brute-force dot product takes under a millisecond. A vector database adds setup complexity and has no performance benefit at this scale. The cache file approach — serialize embeddings to JSON once, load as a numpy array — is simpler and fast enough.

**Why Streamlit?**
Streamlit lets you build an interactive UI in pure Python with no frontend code. For a demo project, the speed of iteration outweighs the lack of customization compared to a React frontend.

---

## Testing Summary

**What worked:**
- Semantic search handles paraphrasing well — "sad songs for a breakup" and "heartbreak music" return very similar result sets even though no song description uses the word "breakup."
- The genre filter successfully narrows the pool before retrieval, so "jazz" + "upbeat" doesn't accidentally surface hip-hop tracks with high energy.
- The embedding cache eliminates the startup penalty after the first run.

**What didn't work:**
- Early versions used `gemini-2.0-flash` and hit free-tier quota limits almost immediately during testing — the LLM generation feature was removed from the UI as a result.
- Several generated song descriptions for the 780 new songs contained commas, which broke CSV parsing. A post-processing pass was needed to fix malformed rows.
- The `all-MiniLM-L6-v2` model occasionally over-matches on surface-level words — querying "classical" returns orchestral and opera results even when filtered to a different genre, because the word appears in descriptions.

**What was learned:**
- The quality of the knowledge base (song descriptions) is the single biggest lever on retrieval quality — more than model choice or similarity metric.
- Human evaluation ("does this feel right?") is irreplaceable. A 90% cosine similarity score means nothing if the song doesn't match the user's intent.
- Rate limits and quota exhaustion are a real constraint when building on free-tier LLM APIs and need to be planned for, not handled reactively.

---

## Responsible AI

**What are the limitations or biases in your system?**
The catalog of 820 songs, while broad, reflects a particular cultural perspective — it skews toward Western popular music, English-language artists, and contemporary genres. A user looking for regional folk traditions, non-English language music, or niche subgenres will find the results thin or absent. The song descriptions were also written by a single author, which means the language and associations used to describe "romantic" or "intense" carry one person's frame of reference. The embedding model itself was trained on general English text, so it may encode cultural assumptions about what words like "chill" or "aggressive" mean in a musical context. Finally, the system has no memory — it treats every query as coming from a generic user, with no ability to learn from feedback or personalize over time.

**Could your AI be misused, and how would you prevent that?**
The most realistic misuse is surface-level: someone could use the query input to probe for offensive or harmful content by crafting descriptions that map onto problematic themes. Because the system only does semantic similarity against song descriptions — it doesn't generate text or take external actions — the blast radius is limited to returning songs that happen to match a bad-faith query. The stronger concern is catalog bias being mistaken for objectivity: if the system consistently surfaces mainstream Western artists for any given mood, a user might take that as a neutral recommendation rather than a reflection of what was put in. Prevention starts with transparency — being clear about what the catalog contains and what the similarity score actually measures.

**What surprised you while testing your AI's reliability?**
The biggest surprise was how well the system handled paraphrasing — queries that shared no words with any song description still returned relevant results. "Music to cry to alone at 2am" retrieved melancholic, low-energy tracks without any song description ever using those exact words. What was less reliable was genre specificity: even with the genre filter applied, the embedding similarity sometimes pulled results that technically matched the genre label but felt tonally wrong for the query — a high-energy metal track returned for "intense focus music" even though the user likely wanted something without harsh vocals. The match percentage was also occasionally misleading; a 91% match looked authoritative but just meant the description vectors were close, not that the song would actually suit the listener.

**Collaboration with AI during this project**
AI was used heavily throughout this project — for generating song descriptions, writing code, debugging errors, and drafting documentation. One genuinely helpful suggestion was the recommendation to use `all-MiniLM-L6-v2` as the local embedding model. It correctly identified that for a small catalog where latency and cost matter more than marginal accuracy gains, a lightweight local model outperforms a cloud API — and it turned out to be right; the retrieval quality was strong without needing any external calls.

One instance where the AI's suggestion was flawed: when generating the 780 new song descriptions for the expanded catalog, the AI used the word `varied` as a value in the `tempo_bpm` column for experimental and avant-garde tracks (e.g. "Trout Mask Replica", "In C", "Metal Machine Music"). This caused the app to crash at startup because `float("varied")` throws a `ValueError`. The AI had made a reasonable editorial judgment — those pieces genuinely don't have a fixed tempo — but it ignored the technical constraint that the field must be a parseable float. Every affected row had to be manually corrected with an approximate representative BPM.

---

## Reflection

Building this project made clear that the gap between "the system returns a high similarity score" and "the system gives a good recommendation" is entirely a human judgment call. The original rule-based system was transparent — you could trace exactly why each song scored the way it did — but it was brittle. The RAG system handles natural language flexibly but is a black box: you can't easily explain why a 91% match ranked above an 88% match beyond "the embeddings were closer."

What surprised me most was how much the *description writing* mattered. Early results were mediocre until the song descriptions were rewritten to capture feel and use case rather than just metadata. That taught me that AI systems don't just inherit quality from the model — they inherit it from the data and the humans who shaped it. The model is only as good as what it was given to embed.

This also reinforced that human testing isn't a phase you do at the end — it's the mechanism by which you discover what "good" even means for a subjective task like music recommendation.
