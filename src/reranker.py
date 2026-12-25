from sentence_transformers import CrossEncoder
 
 
def load_reranker():
 
    model = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
 
    return model
 
 
def rerank_documents(question, documents, model, top_k=3):
 
    if not documents:
        return []
 
    pairs = [
        (question, doc.page_content)
        for doc in documents
    ]
 
    scores = model.predict(pairs)
 
    ranked_results = sorted(
        zip(documents, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )
 
    return ranked_results[:top_k]
