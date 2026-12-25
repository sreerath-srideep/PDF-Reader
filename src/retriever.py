import re


def retrieve_documents(question, chunks, vector_db, k=5):

    # Step 1: Perform semantic similarity search
    semantic_docs = vector_db.similarity_search(
        question,
        k=k
    )

    definition_docs = []

    # Step 2: Detect abbreviation questions
    match = re.search(
        r"what does\s+(\w+)\s+stands?\s+for",
        question,
        re.IGNORECASE
    )

    if match:

        abbreviation = match.group(1)

        # Format 1: SFT (Supervised Fine-Tuning)
        pattern1 = rf"\b{re.escape(abbreviation)}\s*\([^)]+\)"

        # Format 2: Supervised Fine-Tuning (SFT)
        pattern2 = rf"[A-Za-z][A-Za-z -]{{2,100}}\(\s*{re.escape(abbreviation)}\s*\)"

        for chunk in chunks:

            text = chunk.page_content

            if (
                re.search(pattern1, text, re.IGNORECASE)
                or re.search(pattern2, text, re.IGNORECASE)
            ):
                definition_docs.append(chunk)

    # Step 3: Combine definition and semantic results
    combined_docs = definition_docs + semantic_docs

    # Step 4: Remove duplicate chunks
    unique_docs = []
    seen = set()

    for doc in combined_docs:

        key = (
            doc.metadata.get("source"),
            doc.metadata.get("page"),
            doc.page_content
        )

        if key not in seen:

            unique_docs.append(doc)
            seen.add(key)

        if len(unique_docs) >= k:
            break

    return unique_docs