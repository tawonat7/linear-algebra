import numpy as np
import nltk 
import os

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


#some nltk downloads - you might need to run these once I am not completely sure which ones are necessary tho
"""
nltk.download('punkt_tab')
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
"""
Corpus_file = 'corpus.txt'
EMBEDDING_FILE = 'svd_embeddings.npz'

#training parameters
embedding_dim =500
windowsize = 5

import numpy as np

def load_corpus_from_file():
    """
    Reads the corpus file line by line and returns each line as an element in an array.
    Each line is stripped of whitespace and empty lines are filtered out.
    """
    try:
        with open(Corpus_file, 'r', encoding='utf-8') as file:
            lines = [line.strip() for line in file.readlines() if line.strip()]

        print(f"Successfully loaded {len(lines)} lines from corpus file: {Corpus_file}")
        return lines

    except FileNotFoundError:
        print(f"Error: The corpus file '{Corpus_file}' was not found in the directory.")
        print("Please make sure you have created the file and that the name is correct.")
        return []
    except Exception as e:
        print(f"An unexpected error occurred while reading the corpus file: {e}")
        return []


def build_co_occurrence_matrix(corpus):
    #window size for context of a word and the larger the window size the more context we have but eh
    vocabulary = sorted(list(set(word for sentence in corpus for word in word_tokenize(sentence))))
    word_to_idx = {word: i for i, word in enumerate(vocabulary)}
    idx_to_word = {i: word for i, word in enumerate(vocabulary)}
    vocab_size = len(vocabulary)

    # Initialize the co-occurrence matrix with zeros
    co_occurrence_matrix = np.zeros((vocab_size, vocab_size), dtype=np.float32)

    # Populate the matrix based on word co-occurrence within the window
    for sentence in corpus:
        tokenized_sentence = word_tokenize(sentence)
        for i, word in enumerate(tokenized_sentence):
            if word in word_to_idx:
                word_idx = word_to_idx[word]
                # Look at words in the context window
                start = max(0, i - windowsize)
                end = min(len(tokenized_sentence), i + windowsize + 1)
                for j in range(start, end):
                    if i != j and tokenized_sentence[j] in word_to_idx:
                        context_word_idx = word_to_idx[tokenized_sentence[j]]
                        co_occurrence_matrix[word_idx, context_word_idx] += 1
                        
    return co_occurrence_matrix, word_to_idx, idx_to_word, vocabulary

#disabled cleaning stop words for now as it was making some important words go missing
#i'll re-enable it later
def remove_stop_words(text):
    stop_words = set(stopwords.words('english'))

    tokens = word_tokenize(text)

    filtered_text = [word for word in tokens if word.lower() not in stop_words]

    return filtered_text


def main():
    print("training embeddings...")
    # A corpus of sentences relevant to software engineering and management cvs
    corpus_list = load_corpus_from_file()
    if not corpus_list:
        print("No corpus available for training. Exiting.")
        return

    print("building co-occurrence matrix...")
    co_occurrence_matrix, word_to_idx, idx_to_word, vocabulary = build_co_occurrence_matrix(corpus_list)

    print("performing SVD...")
    U, S, Vt = np.linalg.svd(co_occurrence_matrix)

    #let's reduce the dimensionality of our embeddings to embedding_dim
    U_reduced = U[:, :embedding_dim]

    print("saving embeddings...")
    np.savez(EMBEDDING_FILE, embeddings=U_reduced, word_to_idx=word_to_idx)

    print(f"Embeddings saved to {EMBEDDING_FILE}")


main()
#okay time to add some tweaks I want it to load the corpus from a text file

