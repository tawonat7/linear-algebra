# CV Matcher Project - Complete Documentation

## Overview

This project implements a **CV Matching System** using **Singular Value Decomposition (SVD)** based word embeddings. The system learns semantic relationships between words from a training corpus and uses these embeddings to match job descriptions with candidate CVs based on their semantic similarity.

## Architecture

The system consists of two main components:

1. **Training Module** (`trainEmbeddings.py`) - Creates word embeddings from a text corpus
2. **Matching Module** (`cvmatcher.py`) - Uses trained embeddings to match CVs to job descriptions

## How It Works

### 1. Word Embeddings Creation Process

1. **Corpus Loading**: Reads training text from `corpus.txt` line by line
2. **Co-occurrence Matrix**: Builds a matrix showing which words appear together
3. **SVD Decomposition**: Reduces dimensionality to create dense word vectors
4. **Storage**: Saves embeddings to `svd_embeddings.npz` for later use

### 2. CV Matching Process

1. **Load Embeddings**: Loads pre-trained word vectors
2. **Document Vectors**: Converts text to vectors by averaging word embeddings
3. **Similarity Calculation**: Uses cosine similarity to compare documents
4. **Ranking**: Returns CVs sorted by relevance score

## File Structure

```
project/
├── corpus.txt              # Training data (text file)
├── trainEmbeddings.py      # Training module
├── cvmatcher.py           # Matching module
├── svd_embeddings.npz     # Generated embeddings (output)
└── COMPREHENSIVE_README.md # This documentation
```

## Dependencies

```bash
pip install numpy
pip install nltk
```

### NLTK Downloads (run once)
```python
import nltk
nltk.download('punkt_tab')
nltk.download('punkt')
nltk.download('stopwords')
```

## Detailed Function Documentation

### trainEmbeddings.py Functions

#### `load_corpus_from_file()`

**Purpose**: Reads the corpus file line by line and returns each line as an element in an array.

**How it works**:
- Opens `corpus.txt` with UTF-8 encoding
- Reads all lines from the file
- Strips whitespace from each line
- Filters out empty lines
- Returns a list of cleaned text lines

**Parameters**: None
**Returns**: `list` - Array of strings, one per line from the corpus file
**Error Handling**: Returns empty list if file not found or read error occurs

**Example**:
```python
corpus_list = load_corpus_from_file()
# Returns: ['Python developer needed', 'Machine learning experience', ...]
```

#### `build_co_occurrence_matrix(corpus)`

**Purpose**: Creates a co-occurrence matrix showing which words appear together within a context window.

**How it works**:
1. **Vocabulary Creation**: Extracts all unique words from the corpus
2. **Indexing**: Creates word-to-index and index-to-word mappings
3. **Matrix Initialization**: Creates a square matrix of zeros (vocab_size x vocab_size)
4. **Co-occurrence Counting**: For each word in each sentence, counts co-occurrences with nearby words within the window size

**Parameters**:
- `corpus` (list): List of text strings (sentences)

**Returns**:
- `co_occurrence_matrix` (numpy.ndarray): Square matrix of word co-occurrences
- `word_to_idx` (dict): Word to index mapping
- `idx_to_word` (dict): Index to word mapping
- `vocabulary` (list): Sorted list of unique words

**Technical Details**:
- Uses sliding window approach with configurable window size (default: 5)
- Matrix entry M[i,j] represents how many times word i appears near word j
- Time complexity: O(n × window_size) where n is total words in corpus

#### `remove_stop_words(text)`

**Purpose**: Removes common English stop words from text to focus on meaningful content words.

**How it works**:
- Tokenizes input text into individual words
- Filters out words that appear in NLTK's English stop words list
- Preserves word case in the output

**Parameters**:
- `text` (str): Input text to filter

**Returns**: `list` - List of words with stop words removed

**Example**:
```python
text = "The quick brown fox jumps over the lazy dog"
filtered = remove_stop_words(text)
# Returns: ['quick', 'brown', 'fox', 'jumps', 'lazy', 'dog']
```

#### `main()`

**Purpose**: Orchestrates the entire training process.

**How it works**:
1. Loads corpus from file
2. Builds co-occurrence matrix
3. Performs SVD decomposition
4. Reduces dimensionality to specified embedding size
5. Saves embeddings to compressed NumPy file

**Configuration**:
- `embedding_dim = 20`: Final dimension of word vectors
- `windowsize = 5`: Context window size for co-occurrence
- `Corpus_file = 'corpus.txt'`: Training data file
- `EMBEDDING_FILE = 'svd_embeddings.npz'`: Output file

### cvmatcher.py Functions

#### `load_embeddings(file_path)`

**Purpose**: Loads pre-trained word embeddings and vocabulary from disk.

**How it works**:
- Loads compressed NumPy file containing embeddings
- Extracts word embeddings matrix and word-to-index mapping
- Returns both for use in matching

**Parameters**:
- `file_path` (str): Path to the embeddings file (typically 'svd_embeddings.npz')

**Returns**:
- `word_embeddings` (numpy.ndarray): Matrix of word vectors
- `word_to_idx` (dict): Mapping from words to their indices in the matrix

#### `cosine_similarity(vec1, vec2)`

**Purpose**: Calculates the cosine similarity between two vectors.

**How it works**:
- Computes dot product of the two vectors
- Calculates the L2 norm (magnitude) of each vector
- Returns dot product divided by the product of magnitudes
- Handles zero vectors by returning 0

**Formula**:
```
cosine_similarity = (vec1 • vec2) / (||vec1|| × ||vec2||)
```

**Parameters**:
- `vec1` (numpy.ndarray): First vector
- `vec2` (numpy.ndarray): Second vector

**Returns**: `float` - Similarity score between 0 and 1

#### `get_document_vector(text, word_to_idx, word_embeddings, embedding_dim)`

**Purpose**: Converts a document (text) into a single vector representation.

**How it works**:
1. **Tokenization**: Breaks text into individual words
2. **Vector Lookup**: Finds embedding vector for each known word
3. **Out-of-Vocabulary Handling**: Tracks and reports unknown words
4. **Averaging**: Computes mean of all word vectors in the document
5. **Zero Vector Fallback**: Returns zero vector if no known words found

**Parameters**:
- `text` (str): Input document text
- `word_to_idx` (dict): Word to index mapping
- `word_embeddings` (numpy.ndarray): Word embedding matrix
- `embedding_dim` (int): Dimension of embeddings

**Returns**: `numpy.ndarray` - Single vector representing the entire document

#### `match_cvs(job_description, cvs, word_to_idx, word_embeddings, embedding_dim)`

**Purpose**: Matches a job description to a list of CVs using cosine similarity.

**How it works**:
1. **Job Description Vector**: Converts job description to vector
2. **CV Vectors**: Converts each CV to vector representation
3. **Similarity Calculation**: Computes cosine similarity between job and each CV
4. **Ranking**: Sorts CVs by similarity score in descending order

**Parameters**:
- `job_description` (str): Job description text
- `cvs` (list): List of CV text strings
- `word_to_idx` (dict): Word to index mapping
- `word_embeddings` (numpy.ndarray): Word embedding matrix
- `embedding_dim` (int): Dimension of embeddings

**Returns**: `list` - Sorted list of dictionaries with 'cv_index' and 'score' keys

**Example Output**:
```python
[
    {'cv_index': 0, 'score': 0.9876},
    {'cv_index': 2, 'score': 0.8765},
    {'cv_index': 3, 'score': 0.7654},
    {'cv_index': 1, 'score': 0.6543}
]
```

#### `main()`

**Purpose**: Demonstrates the CV matching system with sample data.

**How it works**:
1. Sets up sample job description and CVs
2. Loads pre-trained embeddings
3. Performs matching
4. Displays results sorted by relevance

**Sample Data**:
- **Job Description**: "We are looking for a skilled developer with experience in python and machine learning. A background in data analysis is a plus."
- **CVs**: Four sample CVs with different skill sets

## Usage Guide

### Step 1: Prepare Training Data

Create a `corpus.txt` file with your training text:

```
Python developer needed for machine learning project
Data scientist with experience in natural language processing
Software engineer proficient in Java and Python
Machine learning engineer builds predictive models
Data analyst works with large datasets
```

### Step 2: Train Embeddings

```bash
python trainEmbeddings.py
```

This will:
- Load corpus from `corpus.txt`
- Build co-occurrence matrix
- Perform SVD decomposition
- Save embeddings to `svd_embeddings.npz`

### Step 3: Match CVs

```bash
python cvmatcher.py
```

This will:
- Load the trained embeddings
- Match sample CVs to job description
- Display ranked results

### Custom Usage Example

```python
from cvmatcher import load_embeddings, match_cvs

# Load embeddings
word_embeddings, word_to_idx = load_embeddings('svd_embeddings.npz')
embedding_dim = 500

# Define job and CVs
job_description = "Senior Python developer with AI experience"
cvs = [
    "CV 1: Python expert with 5 years experience",
    "CV 2: Java developer with web experience",
    "CV 3: Data scientist with Python and ML skills"
]

# Get matches
matches = match_cvs(job_description, cvs, word_to_idx, word_embeddings, embedding_dim)

# Display results
for match in matches:
    print(f"CV {match['cv_index'] + 1}: Score {match['score']:.4f}")
```

## Algorithm Details

### Co-occurrence Matrix

The system builds a co-occurrence matrix where:
- Rows and columns represent words in the vocabulary
- Matrix entry M[i,j] = count of times word i appears near word j
- "Near" is defined by a sliding window (default size 5)
- Larger windows capture more context but increase computational cost

### SVD for Embeddings

**Singular Value Decomposition** is applied to the co-occurrence matrix:

```
M = U × Σ × V^T
```

Where:
- `U`: Left singular vectors (word embeddings)
- `Σ`: Singular values (importance weights)
- `V^T`: Right singular vectors

The first k columns of U become the word embeddings, where k is the embedding dimension.

### Document Vector Creation

Documents are represented as the **average** of their word embeddings:

```
doc_vector = (1/n) × Σ(word_embeddings[word] for word in document)
```

This creates a fixed-size representation regardless of document length.

### Cosine Similarity

Similarity between two document vectors is calculated as:

```
similarity = cosθ = (A • B) / (||A|| × ||B||)
```

Where:
- Higher scores (closer to 1.0) indicate more similar documents
- Lower scores (closer to 0.0) indicate dissimilar documents

## Performance Considerations

### Training Time
- **Depends on**: Corpus size, vocabulary size, window size
- **Typical time**: Seconds to minutes for small corpora
- **Bottleneck**: SVD computation on large co-occurrence matrices

### Memory Usage
- **Co-occurrence matrix**: vocab_size² × 4 bytes (float32)
- **Embeddings**: vocab_size × embedding_dim × 4 bytes
- **Recommendation**: Keep vocabulary under 10,000 words

### Matching Speed
- **Very fast**: Once embeddings are trained
- **Linear time**: O(n) where n is number of CVs
- **Real-time capable**: Suitable for interactive applications

## Limitations and Improvements

### Current Limitations

1. **Simple Tokenization**: No stemming, lemmatization, or advanced preprocessing
2. **Fixed Context Window**: No attention mechanism or variable context
3. **Out-of-Vocabulary**: Unknown words during matching are ignored
4. **No Fine-tuning**: Embeddings are static after training

### Potential Improvements

1. **Better Preprocessing**:
   - Add stemming/lemmatization
   - Remove stop words during training
   - Handle punctuation more intelligently

2. **Advanced Embeddings**:
   - Use word2vec or GloVe instead of SVD
   - Implement attention mechanisms
   - Add subword information

3. **Better Matching**:
   - Weight different sections of CVs differently
   - Consider skills hierarchy
   - Add confidence scores

4. **Scalability**:
   - Incremental vocabulary updates
   - Distributed training
   - Optimized storage formats

## Troubleshooting

### Common Issues

1. **"File not found" errors**:
   - Ensure `corpus.txt` exists in the project directory
   - Check file permissions

2. **"No corpus available" warnings**:
   - Verify `corpus.txt` contains non-empty lines
   - Check for encoding issues

3. **Poor matching results**:
   - Ensure training corpus is relevant to your domain
   - Try larger embedding dimensions (increase `embedding_dim`)
   - Use larger context windows (increase `windowsize`)

4. **Memory errors**:
   - Reduce vocabulary size by filtering rare words
   - Use smaller embedding dimensions
   - Process corpus in batches

### Debug Mode

Add debug prints to understand what's happening:

```python
# In trainEmbeddings.py
print(f"Vocabulary size: {len(vocabulary)}")
print(f"Sample vocabulary: {vocabulary[:10]}")

# In cvmatcher.py
print(f"Job description vector shape: {jd_vector.shape}")
print(f"CV vector shape: {cv_vector.shape}")
```

## Contributing

To extend this system:

1. **Add new features**: Create functions in the appropriate modules
2. **Improve algorithms**: Modify the embedding or matching algorithms
3. **Add preprocessing**: Enhance text cleaning and normalization
4. **Create tests**: Add unit tests for new functionality

## License

This project is provided as educational material. Feel free to use and modify as needed.

---

**Author**: Tawona Tsikira
**Version**: 1.0
**Last Updated**: September 2025

This documentation provides everything needed to understand, use, and extend the CV matching system. Each function is explained in detail with examples and technical implementation details.
