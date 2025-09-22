# Mathematical Foundations of the CV Matcher System

## Introduction

This document provides a comprehensive mathematical explanation of the CV matching system, focusing on the linear algebra and mathematical concepts underlying the implementation. The system uses **Singular Value Decomposition (SVD)** to create word embeddings from a co-occurrence matrix, then uses these embeddings to compute semantic similarity between documents.

## 1. Co-occurrence Matrix Construction

### 1.1 Mathematical Foundation

Given a corpus of text, we construct a **co-occurrence matrix** $M \in \mathbb{R}^{V \times V}$ where $V$ is the vocabulary size. Each entry $M_{ij}$ represents the number of times word $w_i$ appears in the context window of word $w_j$.

### 1.2 Formal Definition

Let $C = \{s_1, s_2, \dots, s_N\}$ be the corpus, where each $s_k$ is a sentence. Let $W = \{w_1, w_2, \dots, w_V\}$ be the vocabulary.

For a context window size $2d + 1$ (where $d$ is the window radius), the co-occurrence matrix is defined as:

$$M_{ij} = \sum_{k=1}^N \sum_{p=1}^{|s_k|} \sum_{q=\max(1, p-d)}^{\min(|s_k|, p+d)} \mathbb{1}(s_k[p] = w_i) \cdot \mathbb{1}(s_k[q] = w_j)$$

where $\mathbb{1}(\cdot)$ is the indicator function.

### 1.3 Implementation Details

In the code, the window size is set to 5, meaning $d = 2$ (2 words before and 2 words after, plus the center word).

```python
windowsize = 5  # This corresponds to 2d + 1 = 5
```

### 1.4 Matrix Properties

The co-occurrence matrix $M$ has several important properties:

1. **Symmetry**: $M_{ij} \approx M_{ji}$ (approximately symmetric due to window-based counting)
2. **Sparsity**: Most entries are zero (words don't co-occur with most other words)
3. **Scale**: Values represent co-occurrence frequency

## 2. Singular Value Decomposition (SVD)

### 2.1 Mathematical Foundation

The core of the word embedding creation is the **Singular Value Decomposition** of the co-occurrence matrix:

$$M = U \Sigma V^T$$

where:
- $U \in \mathbb{R}^{V \times V}$ is the left singular vectors matrix
- $\Sigma \in \mathbb{R}^{V \times V}$ is the diagonal matrix of singular values
- $V \in \mathbb{R}^{V \times V}$ is the right singular vectors matrix

### 2.2 Dimensionality Reduction

To create $k$-dimensional word embeddings, we take the first $k$ columns of $U$:

$$W = U_k = U[:, :k] \in \mathbb{R}^{V \times k}$$

where $k = 20$ in the implementation.

### 2.3 Mathematical Interpretation

The SVD can be interpreted as:

$$M = \sum_{i=1}^r \sigma_i u_i v_i^T$$

where $r$ is the rank of $M$, $\sigma_i$ are the singular values, and $u_i, v_i$ are the corresponding singular vectors.

The truncated SVD approximation is:

$$M \approx \sum_{i=1}^k \sigma_i u_i v_i^T = U_k \Sigma_k V_k^T$$

### 2.4 Why SVD for Word Embeddings?

SVD finds the optimal low-rank approximation of the co-occurrence matrix in the Frobenius norm:

$$\min_{\tilde{M}} \|M - \tilde{M}\|_F \quad \text{subject to} \quad \text{rank}(\tilde{M}) = k$$

This low-rank approximation captures the most important co-occurrence patterns while reducing noise.

## 3. Word Embeddings and Vector Space Model

### 3.1 Word Vector Representation

Each word $w_i$ is represented by its corresponding row in the embedding matrix $W$:

$$\vec{w_i} = W[i, :] \in \mathbb{R}^k$$

### 3.2 Vector Space Properties

The embedding space has several important properties:

1. **Linearity**: Vector operations preserve semantic relationships
2. **Distance**: Euclidean distance between vectors relates to semantic distance
3. **Orthogonality**: Independent semantic dimensions are orthogonal

### 3.3 Geometric Interpretation

Words with similar co-occurrence patterns will have similar embedding vectors. The angle between word vectors relates to their semantic similarity.

## 4. Document Vector Construction

### 4.1 Mathematical Formulation

Given a document $D$ consisting of words $\{w_1, w_2, \dots, w_n\}$, the document vector is the **centroid** (mean) of its word vectors:

$$\vec{d} = \frac{1}{n} \sum_{i=1}^n \vec{w_i} \quad \text{where} \quad w_i \in D$$

### 4.2 Out-of-Vocabulary Handling

Words not in the vocabulary are ignored:

$$\vec{d} = \frac{1}{|D \cap V|} \sum_{w_i \in D \cap V} \vec{w_i}$$

where $V$ is the vocabulary set.

### 4.3 Zero Vector Case

If no words in the document are in the vocabulary:

$$\vec{d} = \vec{0} \in \mathbb{R}^k$$

## 5. Cosine Similarity

### 5.1 Mathematical Definition

The cosine similarity between two vectors $\vec{a}, \vec{b} \in \mathbb{R}^k$ is:

$$\cos \theta = \frac{\vec{a} \cdot \vec{b}}{\|\vec{a}\| \|\vec{b}\|} = \frac{\sum_{i=1}^k a_i b_i}{\sqrt{\sum_{i=1}^k a_i^2} \sqrt{\sum_{i=1}^k b_i^2}}$$

### 5.2 Geometric Interpretation

Cosine similarity measures the angle between two vectors:

- $\cos \theta = 1$: Vectors are identical (angle = 0°)
- $\cos \theta = 0$: Vectors are orthogonal (angle = 90°)
- $\cos \theta = -1$: Vectors are opposite (angle = 180°)

### 5.3 Properties

1. **Scale-invariant**: Independent of vector magnitudes
2. **Range**: $[-1, 1]$
3. **Metric**: Not a proper distance metric (doesn't satisfy triangle inequality)

### 5.4 Implementation Details

In the code, zero vectors are handled as a special case:

```python
if norm_vec1 == 0 or norm_vec2 == 0:
    return 0
```

This prevents division by zero and returns 0 similarity for empty documents.

## 6. Linear Algebra Derivations

### 6.1 SVD Existence and Uniqueness

**Theorem**: Every real matrix $M \in \mathbb{R}^{m \times n}$ has a singular value decomposition $M = U \Sigma V^T$ where:

1. $U \in \mathbb{R}^{m \times m}$ is orthogonal: $U^T U = I$
2. $V \in \mathbb{R}^{n \times n}$ is orthogonal: $V^T V = I$
3. $\Sigma \in \mathbb{R}^{m \times n}$ is diagonal with non-negative entries: $\sigma_1 \geq \sigma_2 \geq \dots \geq \sigma_r \geq 0$

**Proof Sketch**:
- The SVD can be constructed from the eigendecomposition of $M^T M$ and $M M^T$
- The singular values are the square roots of the eigenvalues of $M^T M$
- The right singular vectors are eigenvectors of $M^T M$
- The left singular vectors are obtained from $M V = U \Sigma$

### 6.2 Optimality of Low-Rank Approximation

**Eckart-Young Theorem**: The truncated SVD provides the optimal rank-$k$ approximation:

$$\min_{\text{rank}(B)=k} \|M - B\|_F = \|M - M_k\|_F = \sqrt{\sum_{i=k+1}^r \sigma_i^2}$$

where $M_k = U_k \Sigma_k V_k^T$ is the rank-$k$ approximation.

### 6.3 Cosine Similarity in High Dimensions

In high-dimensional spaces, cosine similarity has several interesting properties:

1. **Concentration**: In high dimensions, most vectors are nearly orthogonal
2. **Discrimination**: Small angle differences become more significant
3. **Normalization**: The cosine measure is equivalent to normalized correlation

## 7. Algorithm Complexity Analysis

### 7.1 Co-occurrence Matrix Construction

**Time Complexity**: $O(N \cdot L \cdot w)$ where:
- $N$ = number of sentences
- $L$ = average sentence length
- $w$ = window size

**Space Complexity**: $O(V^2)$ for the matrix, where $V$ is vocabulary size.

### 7.2 SVD Computation

**Time Complexity**: $O(V^3)$ for full SVD, but can be reduced to $O(V^2 k)$ for truncated SVD.

**Space Complexity**: $O(V^2)$ for the co-occurrence matrix.

### 7.3 Document Matching

**Time Complexity**: $O(D \cdot L \cdot k)$ where:
- $D$ = number of documents
- $L$ = average document length
- $k$ = embedding dimension

**Space Complexity**: $O(V \cdot k)$ for storing embeddings.

## 8. Mathematical Limitations and Considerations

### 8.1 Rank Deficiency

The co-occurrence matrix may be rank-deficient due to:
- Insufficient context diversity
- Rare words with limited co-occurrences
- Linear dependencies in word usage patterns

### 8.2 Sparsity Issues

The co-occurrence matrix is typically very sparse:
- Sparsity ratio: $1 - \frac{\text{nonzeros}}{V^2} \approx 1 - \frac{V \cdot w}{V^2} = 1 - \frac{w}{V}$
- This affects the conditioning of the matrix for SVD

### 8.3 Embedding Quality Metrics

The quality of embeddings can be assessed mathematically:

1. **Condition Number**: $\kappa(M) = \frac{\sigma_1}{\sigma_r}$ measures numerical stability
2. **Explained Variance**: $\frac{\sum_{i=1}^k \sigma_i^2}{\sum_{i=1}^r \sigma_i^2}$ measures information preservation
3. **Reconstruction Error**: $\|M - M_k\|_F^2 = \sum_{i=k+1}^r \sigma_i^2$

## 9. Advanced Mathematical Extensions

### 9.1 Weighted Co-occurrence

Instead of simple counting, we could use weighted co-occurrence:

$$M_{ij} = \sum_{k=1}^N \sum_{p,q \in \text{window}} f(|p-q|) \cdot \mathbb{1}(s_k[p]=w_i) \cdot \mathbb{1}(s_k[q]=w_j)$$

where $f(d)$ is a distance weighting function (e.g., $f(d) = \frac{1}{d}$).

### 9.2 Positive Pointwise Mutual Information (PPMI)

A common transformation of the co-occurrence matrix:

$$\text{PPMI}_{ij} = \max\left(0, \log \frac{M_{ij} \cdot |C|}{\sum_i M_{ij} \cdot \sum_j M_{ij}}\right)$$

This can improve embedding quality by reducing the impact of frequent words.

### 9.3 GloVe Objective Function

The system could be extended to minimize the GloVe objective:

$$\sum_{i,j} f(M_{ij}) (w_i^T \tilde{w}_j + b_i + \tilde{b}_j - \log M_{ij})^2$$

where $f(x)$ is a weighting function.

## 10. Conclusion

The mathematical foundation of this CV matching system rests on several key concepts:

1. **Co-occurrence statistics** capture word relationships
2. **SVD** provides optimal low-dimensional representations
3. **Vector averaging** creates document representations
4. **Cosine similarity** measures semantic similarity

The system elegantly combines linear algebra, statistics, and geometry to solve the semantic matching problem. While simple, this approach provides a solid foundation for understanding more complex embedding methods used in modern NLP systems.

## References

1. **Eckart-Young Theorem**: Eckart, C., & Young, G. (1936). The approximation of one matrix by another of lower rank. Psychometrika, 1(3), 211-218.

2. **Singular Value Decomposition**: Golub, G. H., & Van Loan, C. F. (2013). Matrix computations (4th ed.). Johns Hopkins University Press.

3. **Word Embeddings**: Mikolov, T., et al. (2013). Distributed representations of words and phrases and their compositionality. In Advances in neural information processing systems (pp. 3111-3119).

4. **Cosine Similarity**: Singhal, A. (2001). Modern information retrieval: A brief overview. IEEE Data Engineering Bulletin, 24(4), 35-43.
