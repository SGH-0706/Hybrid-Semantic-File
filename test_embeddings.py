
import numpy as np
from database import DocumentDatabase

database = DocumentDatabase()

# Get an existing document from the database
documents = database.get_all_documents()

if not documents:
    print("No documents found. Run test_database.py first.")
    raise SystemExit

document = documents[0]

# Create a sample embedding for testing
sample_embedding = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)

# Save the embedding
database.save_embedding(
    document["path"],
    sample_embedding,
    "test-model"
)

# Retrieve the embedding
loaded_embedding = database.get_embedding(
    document["path"],
    "test-model"
)

print("EMBEDDING TEST")
print("----------------")
print("Saved:", sample_embedding)
print("Retrieved:", loaded_embedding)

if loaded_embedding is not None and np.allclose(
    sample_embedding, loaded_embedding
):
    print("SUCCESS: Embedding saved and retrieved correctly!")
else:
    print("FAILED: Embedding test unsuccessful.")
