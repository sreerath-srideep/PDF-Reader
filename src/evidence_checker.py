from transformers import pipeline


def load_evidence_checker():

    checker = pipeline(
        "text-classification",
        model="cross-encoder/nli-deberta-v3-small"
    )

    return checker


def verify_answer(answer, retrieved_docs, checker):

    if not retrieved_docs:
        return False

    for doc in retrieved_docs:

        result = checker({
            "text": doc.page_content,
            "text_pair": answer
        })

        if result["label"].lower() == "entailment":
            return True

    return False