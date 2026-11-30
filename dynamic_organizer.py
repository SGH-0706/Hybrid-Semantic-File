from pathlib import Path
import numpy as np

from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


MODEL_NAME = "intfloat/multilingual-e5-base"

CATEGORY_REFERENCES = {
    "Education": "Academic studies, class notes, exams, assignments, learning materials, courses, workshops and employee training.",
    "Finance": "Bank statements, budgets, taxes, loans, payments, receipts, income, expenses and financial records.",
    "Technology": "Programming, software development, coding, databases, bug tracking, technical documentation and web development.",
    "Travel": "Travel plans, holiday itineraries, destinations, bookings and trip information.",
    "Work": "Business documents, meetings, clients, proposals, deadlines, reports and professional tasks.",
    "Personal": "Personal goals, recipes, hobbies, household information and individual records.",
    "Health": "Personal health records, medical appointments, fitness activities, health reports, exercise routines and wellness information."
}

# These are experimental starting values, not universal accuracy guarantees.
CATEGORY_THRESHOLD = 0.65
MIN_CATEGORY_MARGIN = 0.02
CLUSTER_CONSENSUS_MARGIN = 0.005
INDIVIDUAL_FALLBACK_MARGIN = 0.005
PAIR_THRESHOLD = 0.75
MIN_CATEGORY_SIZE = 2


def generate_embeddings(documents, model):
    """Generate normalized multilingual E5 passage embeddings."""
    texts = [
        f"passage: {(doc.get('text') or doc.get('name', ''))[:3000]}"
        for doc in documents
    ]
    return model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )


def choose_cluster_count(embeddings):
    """Choose a cluster count using silhouette scores; prefer fewer on ties."""
    document_count = len(embeddings)
    if document_count < 3:
        return 1, None

    scores = []
    max_k = min(10, document_count - 1)
    print("\nCLUSTER COUNT ANALYSIS")

    for k in range(2, max_k + 1):
        try:
            clustering = AgglomerativeClustering(
                n_clusters=k,
                metric="cosine",
                linkage="average"
            )
            labels = clustering.fit_predict(embeddings)
            if len(set(labels)) < 2 or len(set(labels)) >= document_count:
                continue
            score = float(silhouette_score(embeddings, labels, metric="cosine"))
            scores.append((k, score))
            print(f"Clusters: {k} | Silhouette Score: {score:.4f}")
        except (ValueError, TypeError) as error:
            print(f"Skipping {k} clusters: {error}")

    if not scores:
        return 1, None

    best_score = max(score for _, score in scores)
    eligible = [(k, score) for k, score in scores if score >= best_score - 0.01]
    best_k, selected_score = min(eligible, key=lambda item: item[0])

    print("\nSelected cluster count:", best_k)
    print("Selected silhouette score:", round(selected_score, 4))
    return best_k, selected_score


def generate_category_name(files):
    """Generate a short label from the content of a discovered group."""
    texts = []
    for document in files:
        content = (document.get("text") or "").strip()
        filename = Path(document.get("name", "Uncategorized")).stem.replace("_", " ")
        texts.append(content[:3000] if content else filename)

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=1000,
            ngram_range=(1, 2)
        )
        matrix = vectorizer.fit_transform(texts)
        terms = vectorizer.get_feature_names_out()
        importance = np.asarray(matrix.sum(axis=0)).ravel()
        ranked_indices = importance.argsort()[::-1]
        selected_terms = []

        for index in ranked_indices:
            words = terms[index].strip().lower().split()
            if not words or any(word in selected_terms for word in words):
                continue
            selected_terms.extend(words)
            if len(selected_terms) >= 2:
                break

        if selected_terms:
            return " ".join(selected_terms[:2]).title()
    except ValueError:
        pass

    filenames = [
        Path(document.get("name", "Uncategorized")).stem.replace("_", " ")
        for document in files
    ]
    return filenames[0].title() if filenames else "Uncategorized"


def identify_review_documents(files, embeddings):
    """Flag unusually dissimilar members of a cluster for manual review."""
    if len(files) < 3:
        return [], {}

    similarity_matrix = cosine_similarity(embeddings)
    scores = []
    for i in range(len(files)):
        other_scores = np.delete(similarity_matrix[i], i)
        scores.append(float(np.mean(other_scores)))

    scores = np.asarray(scores)
    median_score = float(np.median(scores))
    mad = float(np.median(np.abs(scores - median_score)))

    # If all similarities are almost identical, do not manufacture outliers.
    if mad < 1e-8:
        threshold = median_score - 0.05
    else:
        threshold = median_score - (2.0 * 1.4826 * mad)

    review_files = [files[i] for i, score in enumerate(scores) if score < threshold]
    score_details = {
        files[i].get("name", f"document_{i}"): round(float(score), 3)
        for i, score in enumerate(scores)
    }
    return review_files, score_details


def _category_scores(embedding, reference_embeddings, reference_names):
    """Return the best and second-best reference category for one embedding."""
    similarities = reference_embeddings @ embedding
    order = np.argsort(similarities)[::-1]
    best_index = int(order[0])
    second_index = int(order[1])
    best_score = float(similarities[best_index])
    second_score = float(similarities[second_index])
    return {
        "name": reference_names[best_index],
        "score": best_score,
        "second_name": reference_names[second_index],
        "second_score": second_score,
        "margin": best_score - second_score
    }


def _make_category_result(name, files, document_count, naming_method,
                          similarity=None, silhouette=None, category_id=None):
    """Build the result dictionary expected by the existing GUI/test code."""
    return {
        "category_id": category_id or name.lower().replace(" ", "_"),
        "category_name": name,
        "file_count": len(files),
        "percentage": round(len(files) / document_count * 100, 2),
        "files": files,
        "status": "Suggested",
        "naming_method": naming_method,
        "category_similarity": round(float(similarity), 4) if similarity is not None else None,
        "silhouette_score": silhouette
    }


def discover_categories(documents, model=None):
    """Suggest categories using reference matching and cautious clustering.

    This function only returns suggestions. It never creates, moves, renames,
    or deletes files.
    """
    if not documents:
        return []

    if model is None:
        model = SentenceTransformer(MODEL_NAME)

    print("Generating document embeddings...")
    embeddings = generate_embeddings(documents, model)
    document_count = len(documents)

    reference_names = list(CATEGORY_REFERENCES.keys())
    reference_texts = [
        f"passage: {CATEGORY_REFERENCES[name]}"
        for name in reference_names
    ]
    reference_embeddings = model.encode(
        reference_texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    # Step 1: Assign documents with a sufficiently clear individual match.
    results = []
    known_groups = {}
    unassigned_indices = []

    for index, embedding in enumerate(embeddings):
        match = _category_scores(embedding, reference_embeddings, reference_names)
        if match["score"] >= CATEGORY_THRESHOLD and match["margin"] >= MIN_CATEGORY_MARGIN:
            known_groups.setdefault(match["name"], []).append((index, match["score"]))
        else:
            unassigned_indices.append(index)
            print(
                f"Needs further checking: {documents[index].get('name', 'Unknown')} "
                f"(best={match['score']:.3f} {match['name']}, "
                f"second={match['second_score']:.3f} {match['second_name']}, "
                f"margin={match['margin']:.3f})"
            )

    # Step 2: Add confidently matched standard categories.
    for category_name, matched_documents in known_groups.items():
        matched_files = [documents[index] for index, _ in matched_documents]
        average_score = float(np.mean([score for _, score in matched_documents]))
        results.append(_make_category_result(
            category_name,
            matched_files,
            document_count,
            "Individual reference matching",
            similarity=average_score
        ))
        print(
            f"{category_name}: {len(matched_files)} documents "
            f"(average similarity={average_score:.3f})"
        )

    # Step 3: Cluster uncertain documents, then validate each member.
    review_files = []
    if len(unassigned_indices) == 1:
        review_files.append(documents[unassigned_indices[0]])

    elif len(unassigned_indices) >= 2:
        remaining_embeddings = embeddings[unassigned_indices]
        remaining_files = [documents[index] for index in unassigned_indices]

        if len(remaining_files) == 2:
            pair_similarity = float(cosine_similarity(remaining_embeddings)[0, 1])
            if pair_similarity >= PAIR_THRESHOLD:
                labels = np.array([0, 0])
                silhouette = None
            else:
                labels = np.array([0, 1])
                silhouette = None
        else:
            number_of_clusters, silhouette = choose_cluster_count(remaining_embeddings)
            if number_of_clusters <= 1:
                labels = np.zeros(len(remaining_files), dtype=int)
            else:
                clustering = AgglomerativeClustering(
                    n_clusters=number_of_clusters,
                    metric="cosine",
                    linkage="average"
                )
                labels = clustering.fit_predict(remaining_embeddings)

        discovered_groups = {}
        for local_index, label in enumerate(labels):
            discovered_groups.setdefault(int(label), []).append(local_index)

        for cluster_id, local_indices in discovered_groups.items():
            cluster_files = [remaining_files[i] for i in local_indices]
            cluster_embeddings = remaining_embeddings[local_indices]

            if len(cluster_files) == 1:
                review_files.extend(cluster_files)
                continue

            if len(cluster_files) == 2:
                pair_similarity = float(cosine_similarity(cluster_embeddings)[0, 1])
                if pair_similarity < PAIR_THRESHOLD:
                    review_files.extend(cluster_files)
                    continue

            unusual_files, _ = identify_review_documents(cluster_files, cluster_embeddings)
            unusual_ids = {id(file) for file in unusual_files}
            review_files.extend(unusual_files)
            suggested_positions = [
                pos for pos, file in enumerate(cluster_files)
                if id(file) not in unusual_ids
            ]
            suggested_files = [cluster_files[pos] for pos in suggested_positions]
            if not suggested_files:
                continue

            # Check individual reference matches for every remaining member.
            member_matches = [
                _category_scores(
                    cluster_embeddings[pos],
                    reference_embeddings,
                    reference_names
                )
                for pos in suggested_positions
            ]

            # A cluster can be assigned wholesale only when its members agree
            # on the same best category and its centroid supports that category.
            centroid = np.mean(
                cluster_embeddings[suggested_positions],
                axis=0
            )
            centroid = centroid / (np.linalg.norm(centroid) + 1e-10)
            centroid_match = _category_scores(centroid, reference_embeddings, reference_names)
            member_best_names = {match["name"] for match in member_matches}
            all_members_have_reference_signal = all(
                match["score"] >= CATEGORY_THRESHOLD for match in member_matches
            )

            if (
                len(member_best_names) == 1
                and all_members_have_reference_signal
                and centroid_match["score"] >= CATEGORY_THRESHOLD
                and centroid_match["margin"] >= CLUSTER_CONSENSUS_MARGIN
                and centroid_match["name"] in member_best_names
            ):
                category_name = centroid_match["name"]
                results.append(_make_category_result(
                    category_name,
                    suggested_files,
                    document_count,
                    "Cluster consensus reference matching",
                    similarity=centroid_match["score"],
                    silhouette=silhouette
                ))
                print(
                    f"Cluster assigned to {category_name}: {len(suggested_files)} files "
                    f"(centroid={centroid_match['score']:.3f}, "
                    f"margin={centroid_match['margin']:.3f})"
                )
                continue

            # If members point to different standard categories, split them
            # instead of assigning the mixed cluster as one category.
            grouped_members = {}
            unresolved_members = []
            for file, match in zip(suggested_files, member_matches):
                if (
                    match["score"] >= CATEGORY_THRESHOLD
                    and match["margin"] >= INDIVIDUAL_FALLBACK_MARGIN
                ):
                    grouped_members.setdefault(match["name"], []).append((file, match["score"]))
                else:
                    unresolved_members.append(file)

            for category_name, entries in grouped_members.items():
                files_for_category = [file for file, _ in entries]
                average_score = float(np.mean([score for _, score in entries]))
                results.append(_make_category_result(
                    category_name,
                    files_for_category,
                    document_count,
                    "Individual fallback matching after cluster validation",
                    similarity=average_score,
                    silhouette=silhouette
                ))
                print(
                    f"Cluster member(s) assigned individually to {category_name}: "
                    f"{len(files_for_category)} file(s)"
                )

            if unresolved_members:
                # Do not invent a category for documents that resemble known
                # categories but do not have a reliable winning category.
                unresolved_ids = {id(file) for file in unresolved_members}
                known_signal = any(
                    match["score"] >= CATEGORY_THRESHOLD
                    for file, match in zip(suggested_files, member_matches)
                    if id(file) in unresolved_ids
                )
                if known_signal:
                    review_files.extend(unresolved_members)
                elif len(unresolved_members) >= MIN_CATEGORY_SIZE:
                    new_name = generate_category_name(unresolved_members)
                    results.append(_make_category_result(
                        new_name,
                        unresolved_members,
                        document_count,
                        "Discovered category",
                        silhouette=silhouette,
                        category_id=f"discovered_{cluster_id}"
                    ))
                    print(f"{new_name}: {len(unresolved_members)} documents (Discovered category)")
                else:
                    review_files.extend(unresolved_members)

    # Step 4: Combine review documents without losing their original records.
    if review_files:
        # Deduplicate by object identity while preserving order.
        unique_review_files = []
        seen = set()
        for file in review_files:
            if id(file) not in seen:
                seen.add(id(file))
                unique_review_files.append(file)
        results.append({
            "category_id": "needs_review",
            "category_name": "Needs Review",
            "file_count": len(unique_review_files),
            "percentage": round(len(unique_review_files) / document_count * 100, 2),
            "files": unique_review_files,
            "status": "Needs Review",
            "naming_method": "Manual review required",
            "category_similarity": None,
            "silhouette_score": None
        })

    # Step 5: Merge same-named categories and prevent duplicate file entries.
    merged_results = {}
    for item in results:
        name = item["category_name"]
        if name not in merged_results:
            merged_results[name] = item.copy()
            merged_results[name]["files"] = list(item["files"])
        else:
            existing_ids = {id(file) for file in merged_results[name]["files"]}
            merged_results[name]["files"].extend(
                file for file in item["files"] if id(file) not in existing_ids
            )
            merged_results[name]["file_count"] = len(merged_results[name]["files"])
            merged_results[name]["percentage"] = round(
                merged_results[name]["file_count"] / document_count * 100, 2
            )

    final_results = list(merged_results.values())
    final_results.sort(key=lambda item: item["file_count"], reverse=True)
    return final_results


def evaluate_cluster_similarity(categories, model):
    """Print average and lowest pairwise similarity within each category."""
    for category in categories:
        files = category["files"]
        print(f"\n{category['category_name']}")
        if len(files) < 2:
            print("Only one document — comparison unavailable.")
            continue
        category_embeddings = generate_embeddings(files, model)
        similarity_matrix = cosine_similarity(category_embeddings)
        upper_values = similarity_matrix[np.triu_indices(len(files), k=1)]
        print("Average similarity:", round(float(np.mean(upper_values)), 3))
        print("Lowest similarity:", round(float(np.min(upper_values)), 3))


def compare_cluster_counts(documents, model):
    """Compare silhouette scores for different cluster counts."""
    if len(documents) < 3:
        print("Not enough documents to compare clusters.")
        return
    embeddings = generate_embeddings(documents, model)
    choose_cluster_count(embeddings)
