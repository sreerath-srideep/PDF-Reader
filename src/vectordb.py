from langchain_community.vectorstores import FAISS


def create_vector_db(chunks, embedding_model):

    vector_db = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )

    return vector_db