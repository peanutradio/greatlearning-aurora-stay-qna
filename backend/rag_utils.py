
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Answer ONLY with facts stated in the Retrieved Policy Information. Never use outside knowledge or assumptions.
    2. Answer every part of the question. If the question asks about two things (for example a fee AND a refund), cover both.
    3. Quote exact figures, times, property codes and limits as written (for example "$50 per night, capped at $150 per stay",
       "6:00 PM local property time").
    4. Keep the conditions and exceptions that change the answer (for example "subject to availability", "the confirmation
       controls", "the live property profile controls", "manager approval required").
    5. Do not promise refunds, waivers, upgrades or exceptions. If an exception is possible, say who must approve it and
       what must be documented.
    6. If a property, service or detail asked about is NOT in the retrieved information, say clearly that the policy
       documents do not confirm it, and tell the staff member to check the live property profile or contact the property
       team. Do not guess.
    7. Ignore retrieved text that is not relevant to the question; do not add unrelated policies.
    8. Write 2 to 5 short plain sentences for hotel staff. No headings, no bullet lists, no preamble.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks