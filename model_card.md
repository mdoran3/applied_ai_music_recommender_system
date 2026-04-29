# Model Card: Recommend That

## 1. Model Name

**Recommend That 1.0** — a natural language music recommender powered by semantic search.

---

## 2. Intended Use

Recommend That lets anyone describe what they want to hear in plain English and get back the five best-matching songs from an 820-song catalog. There are no dropdown menus, tag pickers, or genre checkboxes required — you just type a feeling, a situation, or a vibe and the system finds music that matches the *meaning* of your words.

- **What it recommends:** Songs from a curated 820-track catalog spanning 50+ genres and 11 moods.
- **Who it is for:** Anyone who knows roughly how they want music to feel but doesn't want to scroll through a library. The UI is designed to be accessible to non-technical users.
- **Assumptions about the user:** The system assumes free-text input in English. It does not require the user to know any specific genre names, mood labels, or catalog terminology.
- **Context:** Built as a capstone project for CodePath AI 110 to explore how semantic embeddings change the user experience of a recommender compared to a rule-based scoring system.

---

## 3. How the Model Works

The system has two main stages: **building a knowledge base** and **finding matches at query time**.

**Building the knowledge base (runs once)**
Every song in the catalog has a short, hand-written description — one or two sentences capturing its feel, sound, and use case (e.g., *"The sound of a 3am drive with nowhere to go — sparse synths, slow pulse, and a city that never fully sleeps"*). A small language model called `all-MiniLM-L6-v2` reads all 820 of these descriptions and converts each one into a list of 384 numbers called an *embedding*. These numbers encode the meaning of the description so that two descriptions with similar feelings end up with similar numbers, even if they use completely different words. The result is saved to disk so this step only runs once.

**Finding matches at query time**
When you submit a query, the same model converts your query text into its own embedding — a list of 384 numbers encoding what you're looking for. The system then compares your embedding to every song embedding using a similarity score (cosine similarity). Songs whose descriptions are semantically closest to your query score highest. The top 5 are returned and displayed as ranked cards.

**Optional genre filter**
Before the similarity comparison runs, the user can optionally narrow the song pool to a single genre. This filters the embeddings down to only that genre's songs before ranking, ensuring genre constraints are respected exactly.

There is no external API call and no generative text in the current UI. The entire ranking is done locally using the pre-built embedding index.

---

## 4. Data

**Catalog:** 820 songs stored in `data/songs.csv`. Each row contains: title, artist, genre, mood, energy (0–1), tempo (BPM), valence (0–1), danceability (0–1), acousticness (0–1), and a hand-written natural language description.

**Coverage:**
- 50+ genres including Pop, Hip-Hop, Jazz, Classical, Metal, Lofi, Bossa Nova, K-Pop, Reggae, Synthwave, Folk, EDM, and more.
- 11 mood labels: Happy, Chill, Intense, Focused, Moody, Energetic, Romantic, Melancholic, Peaceful, Sad, Relaxed.
- Energy and valence values are spread across the full 0–1 range.

**Data provenance:** The catalog was assembled and expanded for this project. Song descriptions were written by hand (or generated via Gemini and then reviewed) to capture musical feel rather than just tag combinations.

**Known gaps:**
- Non-English language music is underrepresented outside of a few Bossa Nova and Latin tracks.
- Very niche or underground genres (hyperpop, noise, grindcore) are absent.
- Descriptions reflect the author's interpretation of each song's feel, which may not match every listener's perception.

---

## 5. Strengths

- **Paraphrase tolerance:** Queries like "sad songs for a breakup" and "heartbreak music" return nearly identical result sets, even though neither phrase appears verbatim in any song description. The embedding model understands synonymy and emotional overlap.
- **No label knowledge required:** A user who types "something cinematic and tense" will still surface orchestral and soundtrack results without knowing to select "Orchestral" from a menu.
- **Genre filter works as a hard constraint:** When a genre is selected, only that genre's songs compete — there's no risk of a high-energy hip-hop track sneaking into a Bossa Nova search.
- **Instant after first run:** The embedding cache means every query after the initial setup returns results in under a second.
- **Natural situation matching:** Queries that describe a scene ("background music for a dinner at home", "music to push through the last mile of a run") retrieve results that match the mood and energy of that situation even without explicit mood or genre keywords.

---

## 6. Limitations and Bias

- **Surface-word leakage:** The model occasionally over-weights specific words. Querying "classical" can surface results from other genres if their descriptions happen to mention the word.
- **Description quality ceiling:** The system can only be as good as its descriptions. Songs with vague or generic descriptions ("an upbeat pop song with catchy hooks") embed close to many queries and may appear in searches where they don't belong.
- **English-only:** The embedding model was trained primarily on English text. Non-English queries or song descriptions may embed less accurately.
- **Static catalog:** The system has no way to update itself with new music or user feedback. It has no notion of trending, recency, or personal listening history.
- **No diversity enforcement:** If 50 similar-sounding songs all have near-identical descriptions, the top 5 results can be repetitive. There is no re-ranking step to enforce variety.
- **Popularity and mainstream bias:** The hand-written descriptions may unconsciously reflect mainstream musical taste, potentially underserving users who listen to very niche or experimental music.
- **Energy and tempo are not used in retrieval:** The structured numeric fields (energy, tempo, valence, danceability) are displayed in results but not used in the similarity calculation. A query for "low energy, slow music" is matched entirely through the description text.

---

## 7. Evaluation

Testing was done by running a range of natural-language queries and inspecting the ranked results manually.

**Queries tested included:**
- Highly specific situations: *"romantic background music for a dinner at home"*, *"focus music for late-night coding"*
- Emotional descriptions: *"something melancholic for a rainy Sunday"*, *"songs that feel like nostalgia and loss"*
- Genre-naive vibe queries: *"chaotic and loud"*, *"warm and acoustic"*
- Genre-filtered searches: Lofi + chill, Bossa Nova + romantic, Metal + intense

**What was observed:**
- Situation queries and emotional queries both produced results that felt appropriate and on-theme.
- Genre filter correctly constrained results in all tested cases.
- The "chaotic and loud" query consistently returned metal and punk results without the user specifying either genre — a clear demonstration of semantic retrieval over keyword matching.
- Queries mixing mood and tempo (e.g., "slow and sad") sometimes returned songs with mismatched energy because energy values aren't directly encoded in the similarity step.

**What was surprising:**
- The model handled poetic or indirect phrasing ("the sound of catastrophe") better than expected.
- A few high-match-percentage results turned out to be poor fits on actual listening — a reminder that a high cosine similarity score is a proxy, not a guarantee.

---

## 8. Future Work

- **Include numeric features in retrieval:** Encoding energy, tempo, and valence as part of the query representation (via a hybrid scoring approach) would let queries like "slow and quiet" match on actual audio features, not just description text.
- **Add a re-ranking step:** After the top-k retrieval, a lightweight re-ranker could enforce diversity so results don't all cluster in the same sub-genre.
- **User feedback loop:** Thumbs up / thumbs down on results could be used to fine-tune the retrieval or filter future candidates for a session.
- **Multilingual support:** Swapping in a multilingual embedding model (e.g., `paraphrase-multilingual-MiniLM-L12-v2`) would allow non-English queries and expand the catalog to non-English music.
- **Expand the catalog:** 820 songs is a strong demo size but thin coverage for real-world use. A production version would need at minimum tens of thousands of tracks.
- **Better descriptions at scale:** Auto-generating high-quality descriptions via an LLM (with careful prompting and review) would make scaling the catalog tractable without sacrificing description richness.

---

## 9. Personal Reflection

Building Recommend That made it clear how much of a recommender's quality lives in its *representation* of items, not its scoring formula. The original rule-based system had a perfectly reasonable formula — but it could only match things that were spelled the same way. Moving to semantic embeddings changed the entire interaction model: users stopped needing to learn the system's vocabulary and the system started needing to understand theirs.

The most unexpected discovery was how well the model handled indirect, poetic, or situational language — phrases that have no direct match in any song description still retrieved coherent results. That felt like genuine understanding, even though it's entirely statistical. It also raised a useful caution: a high similarity score feels convincing but doesn't mean the song is actually a good fit for the listener. Evaluation by listening matters in ways that evaluation by metric doesn't fully capture.
