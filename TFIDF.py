from math import log
from collections import Counter
import re
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import nltk

# ---------------------- NLTK Setup ----------------------
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()


# ---------------------- Text Processing ----------------------
def tokenize(text, use_bigrams=True, use_trigrams=True):
    """
    Tokenizes text into unigrams, optionally bigrams and trigrams,
    with stemming and stopword removal.
    """
    tokens = re.findall(r"\b\w+\b", text.lower())
    tokens = [stemmer.stem(t) for t in tokens if t not in stop_words and len(t) > 1]

    # Bigram support
    if use_bigrams:
        bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
        tokens.extend(bigrams)

    # Trigram support
    """if use_trigrams:
        trigrams = [f"{tokens[i]}_{tokens[i+1]}_{tokens[i+2]}" for i in range(len(tokens) - 2)]
        tokens.extend(trigrams)"""

    return tokens


def build_vocab(tokenized_corpus):
    vocab = sorted(set(token for tokens in tokenized_corpus for token in tokens))
    return vocab


def compute_idf(tokenized_corpus, vocab):
    N = len(tokenized_corpus)
    vocab_index = {term: i for i, term in enumerate(vocab)}
    df_counts = np.zeros(len(vocab), dtype=np.int32)

    for tokens in tokenized_corpus:
        for term in set(tokens):
            if term in vocab_index:
                df_counts[vocab_index[term]] += 1

    idf = np.log((N / (df_counts + 1))) + 1
    return idf


def _compute_single_tfidf(args):
    doc_i, tokens, vocab_index, idf, n_terms, normalize = args
    vec = np.zeros(n_terms, dtype=np.float32)
    if not tokens:
        return (doc_i, vec)

    counts = Counter(tokens)
    total_terms = len(tokens)
    for term, count in counts.items():
        if term in vocab_index:
            vec[vocab_index[term]] = (count / total_terms) * idf[vocab_index[term]]

    if normalize:
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
    return (doc_i, vec)


def compute_tfidf_parallel(
    tokenized_corpus, vocab, idf, normalize=True, workers=None, use_tqdm=True
):
    vocab_index = {term: i for i, term in enumerate(vocab)}
    n_docs = len(tokenized_corpus)
    n_terms = len(vocab)
    tfidf_vectors = np.zeros((n_docs, n_terms), dtype=np.float32)

    args_list = [
        (i, tokenized_corpus[i], vocab_index, idf, n_terms, normalize)
        for i in range(n_docs)
    ]

    print("\n[+] Computing TF-IDF vectors in parallel...")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(
            tqdm(
                executor.map(_compute_single_tfidf, args_list),
                total=n_docs,
                disable=not use_tqdm,
            )
        )

    for doc_i, vec in results:
        tfidf_vectors[doc_i] = vec

    print("[✓] TF-IDF computation completed.")
    return tfidf_vectors


def print_tfidf_vectors(tfidf_vectors, vocab, top_k=10):
    for i, vec in enumerate(tfidf_vectors):
        print(f"\nDocument {i+1} Top {top_k} Terms:")
        term_scores = sorted(zip(vocab, vec), key=lambda x: x[1], reverse=True)[:top_k]
        for term, score in term_scores:
            print(f"  {term:20s}: {score:.4f}")
