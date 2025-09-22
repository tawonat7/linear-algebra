import os
import numpy as np
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

def load_embeddings(file_path):

    data = np.load(file_path, allow_pickle=True)
    word_embeddings = data['embeddings']
    word_to_idx = data['word_to_idx'].item()
    return word_embeddings, word_to_idx
    word_to_idx = datdja['word_to_idx'].item()
    return word_embeddings, word_to_idx

def cosine_similarity(vec1, vec2):

    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    
    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0
    return dot_product / (norm_vec1 * norm_vec2)

def get_document_vector(text, word_to_idx, word_embeddings, embedding_dim):
    #calculates the average word vector for a given document
    #out of vocab wordds are ignored
    tokens = word_tokenize(text)
    vectors = []
    oov_words = [] # Out-of-vocabulary words
    for token in tokens:
        if token in word_to_idx:
            vectors.append(word_embeddings[word_to_idx[token]])
        else:
            oov_words.append(token)
    
    if oov_words:
        print(f"  Warning: The following words were not found in the trained vocabulary and will be ignored: {', '.join(oov_words)}")

    if not vectors:
        print("  Warning: Document contains no words from the trained vocabulary. Returning a zero vector.")
        return np.zeros(embedding_dim)
    
    return np.mean(vectors, axis=0)


def match_cvs(job_description, cvs, word_to_idx, word_embeddings, embedding_dim):
    #matches cvs to job description based on cosine similarity of their document vectors
    #returns a list cvs sorted by score in descending order
    print("\nGetting vector for Job Description:")
    jd_vector = get_document_vector(job_description, word_to_idx, word_embeddings, embedding_dim)
    
    match_scores = []
    for i, cv in enumerate(cvs):
        print(f"\nGetting vector for CV {i+1}:")
        cv_vector = get_document_vector(cv, word_to_idx, word_embeddings, embedding_dim)
        score = cosine_similarity(jd_vector, cv_vector)
        match_scores.append({'cv_index': i, 'score': score})
    
    # Sort CVs by score in descending order
    match_scores.sort(key=lambda x: x['score'], reverse=True)
    return match_scores

def main():

    embedding_dim = 500
    job_description = "We are looking for a skilled developer with experience in python, java and machine learning. A background in data analysis is a plus."

    cvs = [
        "CV 1: I am a programmer with extensive experience in data science, including machine learning and data analysis.",
        "CV 2: Experienced javascript developer with strong front end skills.",
        "CV 3: I have skills in data analysis and business analysis.",
        "CV 4: I am a java programmer proficient in applications.",
        "CV 5: Python developer with experience in machine learning and data analysis.",
        "CV 6: I am a clueless beginner , i only know how to code in C ",
        "CV 7: Best in python, java and machine learning and also data analysis.",
    ]

    print("Loading embeddings...")
    EMBEDDING_FILE = 'svd_embeddings.npz'
    word_embeddings, word_to_idx = load_embeddings(EMBEDDING_FILE)
    

    matched_results = match_cvs(job_description, cvs, word_to_idx, word_embeddings, embedding_dim)
    print("\n--- Final Match Scores ---")
    for result in matched_results:
        cv_text = cvs[result['cv_index']]
        score = result['score']
        print(f"CV {result['cv_index'] + 1} (Score: {score:.4f}):")
        print(f"  {cv_text}\n")

print("testing cv matcher... wish me luck")
main()
