def create_prompt(question, retrieved_docs):

    context = "\n\n".join(
        f"Source Page: {doc.metadata.get('page_label', 'Unknown')}\n"
        f"{doc.page_content}"
        for doc in retrieved_docs
    )

    prompt = f"""
You are a PDF question-answering assistant.

Your ONLY source of information is the CONTEXT provided below.

IMPORTANT RULES:

1. Answer questions using only information explicitly
   supported by the CONTEXT.

2. Do not use your pretrained knowledge to provide
   information missing from the CONTEXT.

3. If the CONTEXT does not contain enough information
   to answer the question, respond exactly:

   "I could not find the answer in the document."

4. Do not guess or invent information.

5. Do not expand abbreviations unless their full forms
   are explicitly stated in the CONTEXT.

6. Answer every part of the question that is supported.

7. Mention the source page when possible.

8. Keep your answer clear and concise.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    return prompt