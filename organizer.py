from pathlib import Path
import shutil

import numpy as np


CATEGORIES = {
    "Education": (
        "School and college learning materials, student assignments, "
        "lecture notes, textbooks, exam preparation, academic exercises, "
        "tutorials, online courses and study materials."
    ),
    "Finance": (
        "Bank statements, invoices, bills, budgets, receipts, taxes, "
        "expenses, income, loans, investments and financial records."
    ),
    "Work": (
        "Professional workplace documents, meeting minutes, client reports, "
        "business presentations, office communication, employee records "
        "and corporate activities."
    ),
    "Personal": (
        "Personal letters, identity documents, travel itineraries, holiday "
        "plans, cooking recipes, food preparation, hobbies, art, crafts, "
        "personal goals and individual records."
    ),
    "Projects": (
        "Software development projects, programming project documentation, "
        "source code documentation, project implementation reports, "
        "technical architecture, database design and software specifications."
    )
}


def suggest_category(text, model):
    if not text or not text.strip():
        return None, 0.0

    category_descriptions = [
        f"passage: {description}" for description in CATEGORIES.values()
    ]
    document_embedding = model.encode(
        [f"query: {text[:3000]}"],
        normalize_embeddings=True
    )[0]
    category_embeddings = model.encode(
        category_descriptions,
        normalize_embeddings=True
    )
    scores = category_embeddings @ document_embedding
    best_index = int(np.argmax(scores))
    category_name = list(CATEGORIES.keys())[best_index]
    return category_name, float(scores[best_index])


def create_category_folders(parent_folder):
    parent = Path(parent_folder)
    for category in CATEGORIES:
        (parent / category).mkdir(parents=True, exist_ok=True)


def generate_organization_plan(documents, model, parent_folder):
    """Legacy classifier-based plan builder; it does not move files."""
    plan = []
    parent = Path(parent_folder).resolve()

    for document in documents:
        category, score = suggest_category(document["text"], model)
        if category is None:
            continue

        source = Path(document["path"]).resolve()
        destination_folder = parent / category
        destination = _unique_destination(destination_folder, source.name)

        if source.parent == destination_folder.resolve():
            continue

        plan.append({
            "name": source.name,
            "source": str(source),
            "category": category,
            "destination": str(destination),
            "similarity": score
        })
    return plan


def _unique_destination(destination_folder, filename):
    destination_folder = Path(destination_folder)
    destination = destination_folder / filename
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 1

    while destination.exists():
        destination = destination_folder / f"{stem}_organized_{counter}{suffix}"
        counter += 1

    return destination


def build_plan_from_categories(categories):
    """Create a movement plan using the categories the user already reviewed."""
    plan = []
    seen_sources = set()

    for category in categories:
        if not category.get("selected", True):
            continue

        category_name = category.get("category_name", "Uncategorized")
        for document in category.get("files", []):
            source = Path(document["path"]).resolve()
            source_key = str(source)

            if source_key in seen_sources or not source.is_file():
                continue
            seen_sources.add(source_key)

            root_value = document.get("root_folder")
            if not root_value:
                # Safe fallback: use the selected source file's parent folder.
                root = source.parent
            else:
                root = Path(root_value).resolve()

            destination_folder = root / category_name
            try:
                if source.parent == destination_folder.resolve():
                    continue
                source.relative_to(root)
            except ValueError:
                # Do not move a file outside its recorded selected root.
                continue

            destination = _unique_destination(destination_folder, source.name)
            plan.append({
                "name": source.name,
                "source": str(source),
                "category": category_name,
                "destination": str(destination)
            })

    return plan


def organize_approved_files(approved_items):
    """Move approved plan entries and return exact records for safe reverting."""
    moved_records = []

    for item in approved_items:
        source = Path(item["source"])
        destination = Path(item["destination"])

        if not source.is_file() or destination.exists():
            continue

        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
            moved_records.append({
                "source": str(source),
                "destination": str(destination)
            })
        except (OSError, shutil.Error):
            # Leave failed items alone and continue with the remaining files.
            continue

    return moved_records


def revert_organized_files(moved_records):
    """Restore moved files without overwriting anything at the original path."""
    restored = 0
    skipped = 0

    for record in reversed(moved_records):
        original = Path(record["source"])
        moved = Path(record["destination"])

        if not moved.is_file() or original.exists():
            skipped += 1
            continue

        try:
            original.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(moved), str(original))
            restored += 1
        except (OSError, shutil.Error):
            skipped += 1

    return restored, skipped
