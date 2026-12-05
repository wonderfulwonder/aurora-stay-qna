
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
# (identical rules and prompt to the generate() function evaluated in the notebook)
def generate(query, retrieved_chunks, model) -> str:

    rules = """
    1. Use only information explicitly stated in the retrieved policy information. Do not use outside knowledge or assumptions.
    2. Answer the user's specific question directly in the first sentence, then add only the details needed to act on it.
    3. Quote amounts, fees, times, limits and deadlines exactly as written, with their units (for example "$75 per stay" or "6:00 PM local property time").
    4. Property-specific rules (parking, pets, breakfast, check-in and check-out, fees) apply only to the property named in the policy text. Name the property in the answer and never apply one property's fee or rule to another property.
    5. Include the conditions, exceptions and approvals that affect the answer (for example "subject to availability", manager approval, rate-plan restrictions or service animal rules).
    6. If the question has more than one part or spans several topics (for example a property's pet fee and a rate plan's cancellation rule), answer every part.
    7. If the policy says a case must be escalated or handled by a specific team or role, say so and name that owner.
    8. If the same information appears in several retrieved sections, state it only once.
    9. If the retrieved information conflicts, point out the conflict instead of choosing one version.
    10. Use the fixed sentence only when the retrieved information contains nothing that answers the question, or does not cover the property, item or situation asked about at all. In that case, begin the answer with exactly: "The available policy documents do not contain enough information to answer this question." Then, in one or two sentences, add only what the documents do say that is relevant (for example, that the detail varies by property and staff should check the live property profile or contact the property team). Never guess.
    11. If the documents state the policy that applies but the final outcome depends on checks they describe (for example confirming the folio, a manager approving an exception, or the card issuer releasing a hold), the question counts as answered: do not use the fixed sentence. Give the policy, its conditions, the next step and who is responsible. If one part of a multi-part question is not covered, answer the other parts and say which part the documents do not cover, without the fixed sentence.
    12. Do not include unrelated information. Keep the answer concise, clear and suitable for a front-desk staff member to read to a guest.
    """

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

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
