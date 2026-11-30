
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


MODEL_NAME = "intfloat/multilingual-e5-base"

# Reuse the model throughout the application session
_loaded_model = None


def get_model():
    global _loaded_model

    if _loaded_model is None:
        _loaded_model = SentenceTransformer(MODEL_NAME)

    return _loaded_model


class HybridSearchEngine:

    def __init__(self, documents, database=None):
        self.documents = documents
        self.database = database

        self.vectorizer = None
        self.tfidf_matrix = None
        self.model = None
        self.embeddings = None

    def build_index(self):

        if not self.documents:
            return False

        texts = [doc["text"] for doc in self.documents]

        # Build keyword search index
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=50000
        )

        self.tfidf_matrix = self.vectorizer.fit_transform(texts)

        # Reuse multilingual embedding model
        self.model = get_model()

        document_embeddings = [None] * len(self.documents)
        missing_indices = []

        # Check SQLite for previously saved embeddings
        for index, document in enumerate(self.documents):

            cached_embedding = None

            if self.database is not None:
                cached_embedding = self.database.get_embedding(
                    document["path"],
                    MODEL_NAME
                )

            if cached_embedding is not None:
                document_embeddings[index] = cached_embedding
            else:
                missing_indices.append(index)

        # Generate embeddings only for documents without cached vectors
        if missing_indices:

            passages = [
                f"passage: {self.documents[index]['text'][:12000]}"
                for index in missing_indices
            ]

            new_embeddings = self.model.encode(
                passages,
                normalize_embeddings=True,
                show_progress_bar=True
            )

            for position, index in enumerate(missing_indices):

                embedding = new_embeddings[position]
                document_embeddings[index] = embedding

                if self.database is not None:
                    self.database.save_embedding(
                        self.documents[index]["path"],
                        embedding,
                        MODEL_NAME
                    )

        print("Cached embeddings reused:", len(self.documents) - len(missing_indices))
        print("New embeddings generated:", len(missing_indices))

        self.embeddings = np.vstack(document_embeddings)

        return True

    def search(self, query, alpha=0.7, top_k=10):

        if self.embeddings is None or self.tfidf_matrix is None:
            raise RuntimeError("Build the index before searching.")

        if not query.strip():
            return []

        # Keyword similarity
        query_vector = self.vectorizer.transform([query])

        lexical_scores = cosine_similarity(
            query_vector,
            self.tfidf_matrix
        )[0]

        # Semantic similarity
        query_embedding = self.model.encode(
            [f"query: {query}"],
            normalize_embeddings=True
        )

        semantic_scores = self.embeddings @ query_embedding[0]

        # Combine scores
        final_scores = (
            alpha * semantic_scores
            + (1 - alpha) * lexical_scores
        )

        ranked_indices = np.argsort(final_scores)[::-1][:top_k]

        results = []

        for index in ranked_indices:

            document = self.documents[index]

            results.append({
                "name": document["name"],
                "path": document["path"],
                "preview": document["text"][:300],
                "semantic_score": float(semantic_scores[index]),
                "keyword_score": float(lexical_scores[index]),
                "final_score": float(final_scores[index])
            })

        return results
