
import sqlite3
from pathlib import Path
import numpy as np


class DocumentDatabase:

    def __init__(self, database_path="file_index.db"):
        self.database_path = Path(database_path)
        self.create_table()

    def connect(self):
        return sqlite3.connect(self.database_path)

    def create_table(self):
        with self.connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    path TEXT UNIQUE NOT NULL,
                    text TEXT NOT NULL,
                    modified_time REAL NOT NULL
                )
            """)

            columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(documents)"
                ).fetchall()
            }

            if "embedding" not in columns:
                connection.execute(
                    "ALTER TABLE documents ADD COLUMN embedding BLOB"
                )

            if "embedding_model" not in columns:
                connection.execute(
                    "ALTER TABLE documents ADD COLUMN embedding_model TEXT"
                )

    def save_document(self, document):
        path = Path(document["path"])
        modified_time = path.stat().st_mtime

        with self.connect() as connection:
            connection.execute("""
                INSERT INTO documents (name, path, text, modified_time)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(path)
                DO UPDATE SET
    name = excluded.name,
    text = excluded.text,
    modified_time = excluded.modified_time,
    embedding = NULL,
    embedding_model = NULL
            """, (
                document["name"],
                str(path.resolve()),
                document["text"],
                modified_time
            ))

    def get_document(self, file_path):
        with self.connect() as connection:
            row = connection.execute("""
                SELECT name, path, text, modified_time
                FROM documents
                WHERE path = ?
            """, (str(Path(file_path).resolve()),)).fetchone()

        if row is None:
            return None

        return {
            "name": row[0],
            "path": row[1],
            "text": row[2],
            "modified_time": row[3]
        }

    def get_all_documents(self):
        with self.connect() as connection:
            rows = connection.execute("""
                SELECT name, path, text, modified_time
                FROM documents
            """).fetchall()

        return [
            {
                "name": row[0],
                "path": row[1],
                "text": row[2],
                "modified_time": row[3]
            }
            for row in rows
        ]

    def save_embedding(self, file_path, embedding, model_name):
        vector = np.asarray(embedding, dtype=np.float32)
        embedding_bytes = vector.tobytes()

        with self.connect() as connection:
            connection.execute("""
                UPDATE documents
                SET embedding = ?, embedding_model = ?
                WHERE path = ?
            """, (
                embedding_bytes,
                model_name,
                str(Path(file_path).resolve())
            ))

    def get_embedding(self, file_path, model_name):
        with self.connect() as connection:
            row = connection.execute("""
                SELECT embedding
                FROM documents
                WHERE path = ? AND embedding_model = ?
            """, (
                str(Path(file_path).resolve()),
                model_name
            )).fetchone()

        if row is None or row[0] is None:
            return None

        return np.frombuffer(row[0], dtype=np.float32).copy()

    def delete_document(self, file_path):
        with self.connect() as connection:
            connection.execute("""
                DELETE FROM documents
                WHERE path = ?
            """, (str(Path(file_path).resolve()),))

    def count_documents(self):
        with self.connect() as connection:
            result = connection.execute(
                "SELECT COUNT(*) FROM documents"
            ).fetchone()

        return result[0]

    def delete_missing_documents(self, folder_path, existing_paths):

        folder = Path(folder_path).resolve()

        existing_paths = {
            str(Path(path).resolve()).casefold()
            for path in existing_paths
        }

        documents = self.get_all_documents()
        deleted_count = 0

        for document in documents:

            document_path = Path(document["path"]).resolve()

            try:
                document_path.relative_to(folder)
            except ValueError:
                continue

            if str(document_path).casefold() not in existing_paths:
                self.delete_document(document_path)
                deleted_count += 1

        return deleted_count
