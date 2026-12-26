"""Retrieval over uploaded PDFs: split pages into chunks, rank them with TF-IDF."""
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SIZE, OVERLAP = 800, 150


def load_papers(files):
    """files: uploaded PDF objects. Returns a list of chunks with page numbers."""
    chunks = []
    for file in files:
        for page_number, page in enumerate(PdfReader(file).pages, start=1):
            text = " ".join((page.extract_text() or "").split())
            for start in range(0, len(text), SIZE - OVERLAP):
                chunks.append({"title": f"{file.name}, page {page_number}",
                               "url": "", "text": text[start:start + SIZE]})
    return chunks


def search_chunks(chunks, query, top=4):
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    except ValueError:  # no searchable words
        return []
    scores = cosine_similarity(vectorizer.transform([query]), matrix)[0]
    best = scores.argsort()[::-1][:top]
    return [chunks[i] for i in best if scores[i] > 0]
