
# SmartVault

### Hybrid Semantic File Retrieval and Intelligent Content Organization System Using Multilingual Embeddings

SmartVault is a Python-based desktop application designed to simplify document retrieval and organization. It combines semantic search and keyword-based retrieval to help users find relevant documents based on the meaning of their queries, even when exact keywords do not match.

The application also provides intelligent category suggestions to support efficient document organization.

---

## Features

- **Hybrid Semantic Search:** Combines semantic similarity and keyword matching to retrieve relevant documents.
- **Multilingual Search:** Uses multilingual embeddings to support semantic document retrieval across multiple languages.
- **Intelligent Content Organization:** Suggests suitable categories based on document content.
- **Multiple File Format Support:** Supports PDF, DOCX, and TXT files.
- **Document Indexing:** Extracts and stores document content for efficient retrieval.
- **SQLite Database:** Stores document information, extracted text, and embeddings.
- **User-Friendly Interface:** Provides a desktop interface developed using PySide6.
- **File Organization:** Organizes approved files into appropriate folders.

---

## Technologies Used

| Technology | Purpose |
| :--- | :--- |
| Python | Core programming language |
| PySide6 | Desktop graphical user interface |
| Multilingual-E5-Base | Multilingual semantic embeddings |
| TF-IDF | Keyword-based retrieval |
| SQLite | Document and embedding storage |
| PDF, DOCX, TXT | Supported document formats |

---

## System Architecture

SmartVault consists of the following major components:

1. **File Extraction:** Extracts text from supported document formats.
2. **Document Database:** Stores document metadata, extracted text, and embeddings.
3. **Hybrid Search Engine:** Combines semantic similarity and keyword-based retrieval.
4. **Dynamic Organizer:** Suggests document categories based on content.
5. **File Organizer:** Organizes approved files into corresponding folders.
6. **User Interface:** Provides access to search, organization, and settings functionalities.

---

## Hybrid Search Methodology

SmartVault uses a hybrid retrieval approach that combines semantic similarity and keyword relevance.

The ranking mechanism uses the following weights:

- Semantic Similarity: **70%**
- Keyword Relevance: **30%**

### Hybrid Score Formula

```text
Hybrid Score = (0.7 × Semantic Score) + (0.3 × Keyword Score)
```

This approach helps retrieve relevant documents using both contextual meaning and keyword matching.

---

## Application Modules

| Module | Description |
| :--- | :--- |
| Search Files | Searches indexed documents using hybrid retrieval. |
| Organize Files | Provides category suggestions and file organization functionality. |
| Settings | Provides application settings. |
| Evaluation | Contains evaluation-related scripts for the retrieval and organization system. |

---

## Project Structure

```text
Hybrid-Semantic-File/
│
├── main.py
├── search_engine.py
├── database.py
├── file_extractor.py
├── dynamic_organizer.py
├── organizer.py
│
├── evaluation.py
├── multilingual_evaluation.py
│
├── test_database.py
├── test_dynamic_organizer.py
├── test_embeddings.py
├── test_organisation_plan.py
├── test_organizer.py
├── test_reader.py
├── test_search.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/praveena258/Hybrid-Semantic-File.git
```

### 2. Navigate to the Project Directory

```bash
cd Hybrid-Semantic-File
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
python main.py
```

---

## Supported File Formats

- PDF (`.pdf`)
- Microsoft Word (`.docx`)
- Text Files (`.txt`)

---

## Future Enhancements

- Image-based file retrieval.
- Advanced content-based file classification.
- Improved multilingual retrieval capabilities.
- Enhanced document organization and retrieval features.

---

## Project Information

| Detail | Description |
| :--- | :--- |
| Project Name | SmartVault |
| Project Domain | Information Retrieval and Document Management |
| Programming Language | Python |
| Application Type | Desktop Application |
| Repository | [Hybrid-Semantic-File](https://github.com/praveena258/Hybrid-Semantic-File) |

---

**Developed as an academic project focused on improving document retrieval and content organization through multilingual semantic embeddings.**

**Developed by**
- Praveena D
- Jude Tarun
- Srinithi Muthukumar
