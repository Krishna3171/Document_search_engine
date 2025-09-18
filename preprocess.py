import re
import os
import math
import nltk
import fuzzy
import pickle
import unicodedata
from collections import defaultdict, Counter
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from spellchecker import SpellChecker
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox

# ----------------------------
# Setup
# ----------------------------

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Cache expensive operations
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))
alpha_pattern = re.compile(r'^[a-zA-Z]+$')
soundex = fuzzy.Soundex(4)
spell = SpellChecker()

# ----------------------------
# Helpers
# ----------------------------
def normalize_ascii(text):
    """Convert to plain ASCII (remove accents/diacritics)."""
    return ''.join(
        c for c in unicodedata.normalize('NFKD', text)
        if ord(c) < 128
    )

# ----------------------------
# Preprocessing
# ----------------------------
def preprocess_text(text):
    """Tokenize, clean, spell-correct, stem, and soundex encode a text."""
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if alpha_pattern.match(t) and len(t) > 1]
    tokens = [t for t in tokens if t not in stop_words]

    # Spell correction with caching + unknown words only
    corrected_tokens = []
    cache = {}
    misspelled = spell.unknown(tokens)

    for t in tokens:
        if t in cache:
            corrected_tokens.append(cache[t])
        elif t in misspelled:
            corrected = spell.correction(t)
            corrected = corrected if corrected else t
            cache[t] = corrected
            corrected_tokens.append(corrected)
        else:
            cache[t] = t
            corrected_tokens.append(t)

    stems = [stemmer.stem(t) for t in corrected_tokens]

    soundex_codes = []
    for token in stems:
        try:
            clean_token = re.sub(r'[^a-zA-Z]', '', token)
            if clean_token:
                ascii_token = normalize_ascii(clean_token)
                soundex_codes.append(soundex(ascii_token))
            else:
                soundex_codes.append('')
        except Exception:
            soundex_codes.append('')

    return stems, soundex_codes

# ----------------------------
# Build Index
# ----------------------------
def build_index(results):
    """Build dictionary and document lengths for VSM."""
    dictionary = {}
    doc_lengths = {}
    N = len(results)

    for docID, data in enumerate(results.values(), start=1):
        tokens = data["tokens"]
        tf_counts = Counter(tokens)

        weights = {}
        for term, tf in tf_counts.items():
            w = 1 + math.log10(tf)  # lnc
            weights[term] = w

            if term not in dictionary:
                dictionary[term] = {"df": 0, "postings": []}

            dictionary[term]["df"] += 1
            dictionary[term]["postings"].append((docID, tf))

        length = math.sqrt(sum(w**2 for w in weights.values()))
        doc_lengths[docID] = length

    return dictionary, doc_lengths, N

# ----------------------------
# Query Processing
# ----------------------------
def process_query(query, dictionary, doc_lengths, N):
    """Process query with ltc scheme and Soundex expansion (no query normalization for ltc)."""
    tokens, _ = preprocess_text(query)

    expanded_tokens = []
    for t in tokens:
        if t not in dictionary:
            code = soundex(normalize_ascii(t))
            soundex_matches = [
                term for term in dictionary if soundex(normalize_ascii(term)) == code
            ]
            expanded_tokens.extend(soundex_matches if soundex_matches else [t])
        else:
            expanded_tokens.append(t)

    tf_counts = Counter(expanded_tokens)
    query_weights = {}

    for term, tf in tf_counts.items():
        if term in dictionary:
            idf = math.log10(N / dictionary[term]["df"])
            w = (1 + math.log10(tf)) * idf
            query_weights[term] = w

    # No normalization for ltc (ltn) query weighting
    return query_weights

# ----------------------------
# Ranking
# ----------------------------
def rank_documents(query_weights, dictionary, doc_lengths, top_k=10):
    """Rank documents by cosine similarity (lnc.ltc)."""
    scores = defaultdict(float)

    for term, wq in query_weights.items():
        if term not in dictionary:
            continue
        postings = dictionary[term]["postings"]
        for docID, tf in postings:
            wd = 1 + math.log10(tf)
            scores[docID] += wq * (wd / doc_lengths[docID])

    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return ranked[:top_k]

# ----------------------------
# GUI
# ----------------------------
class SearchGUI:
    def __init__(self, master, dictionary, doc_lengths, N, filenames):
        self.master = master
        self.dictionary = dictionary
        self.doc_lengths = doc_lengths
        self.N = N
        self.filenames = filenames

        master.title("Document Search Engine")
        master.geometry("700x500")

        self.label = ttk.Label(master, text="Enter your query:")
        self.label.pack(pady=10)

        self.query_entry = ttk.Entry(master, width=80)
        self.query_entry.pack(pady=5)
        self.query_entry.bind('<Return>', self.search)

        self.search_button = ttk.Button(master, text="Search", command=self.search)
        self.search_button.pack(pady=5)

        self.results_box = scrolledtext.ScrolledText(master, width=85, height=20, state='disabled')
        self.results_box.pack(pady=10)

    def search(self, event=None):
        query = self.query_entry.get().strip()
        self.results_box.config(state='normal')
        self.results_box.delete('1.0', tk.END)

        if not query:
            self.results_box.insert(tk.END, "Please enter a query.\n")
            self.results_box.config(state='disabled')
            return

        query_weights = process_query(query, self.dictionary, self.doc_lengths, self.N)
        ranked_docs = rank_documents(query_weights, self.dictionary, self.doc_lengths)

        if ranked_docs:
            self.results_box.insert(tk.END, "Top results:\n\n")
            for docID, score in ranked_docs:
                fname = self.filenames[docID - 1]
                self.results_box.insert(tk.END, f"Doc {docID} ({fname}), Score: {score:.4f}\n")
        else:
            self.results_box.insert(tk.END, "No matching documents found.\n")

        self.results_box.config(state='disabled')

# ----------------------------
# Main
# ----------------------------
def main():
    index_file = "index.pkl"
    corpus_dir = "Corpus"  # set your directory here

    if os.path.exists(index_file):
        with open(index_file, "rb") as f:
            dictionary, doc_lengths, N, filenames = pickle.load(f)
    else:
        if not os.path.isdir(corpus_dir):
            messagebox.showerror("Error", "Corpus directory not found!")
            return

        files = [f for f in os.listdir(corpus_dir) if os.path.isfile(os.path.join(corpus_dir, f))]
        if not files:
            messagebox.showerror("Error", "No files in corpus directory!")
            return

        results = {}
        for filename in files:
            try:
                with open(os.path.join(corpus_dir, filename), "r", encoding="utf-8") as f:
                    text = f.read()
                tokens, soundex_codes = preprocess_text(text)
                results[filename] = {"tokens": tokens, "soundex": soundex_codes}
            except Exception:
                continue

        dictionary, doc_lengths, N = build_index(results)
        filenames = list(results.keys())

        # Save index for later runs
        with open(index_file, "wb") as f:
            pickle.dump((dictionary, doc_lengths, N, filenames), f)

    root = tk.Tk()
    app = SearchGUI(root, dictionary, doc_lengths, N, filenames)
    root.mainloop()

if __name__ == "__main__":
    main()
