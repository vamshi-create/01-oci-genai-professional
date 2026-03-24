"""
Prompt Template Library — Reusable Prompting Patterns
Oracle Cloud Infrastructure Generative AI Professional Portfolio
Author: Vamshi Bhongiri

Covers:
  - Zero-shot prompting
  - Few-shot prompting
  - Chain-of-thought (CoT)
  - Self-consistency
  - System prompt design patterns
"""

from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain.prompts.few_shot import FewShotPromptTemplate


# ---------------------------------------------------------------------------
# Zero-Shot Prompts
# ---------------------------------------------------------------------------

ZERO_SHOT_CLASSIFICATION = PromptTemplate(
    input_variables=["text"],
    template="""Classify the sentiment of the following text as POSITIVE, NEGATIVE, or NEUTRAL.
Return only the label, nothing else.

Text: {text}
Sentiment:""",
)

ZERO_SHOT_SUMMARIZATION = PromptTemplate(
    input_variables=["text", "max_words"],
    template="""Summarize the following text in no more than {max_words} words.
Focus on the key facts and main argument.

Text:
{text}

Summary:""",
)

ZERO_SHOT_EXTRACTION = PromptTemplate(
    input_variables=["text", "entity_type"],
    template="""Extract all {entity_type} mentioned in the text below.
Return them as a comma-separated list. If none are found, return "None".

Text: {text}
{entity_type}:""",
)


# ---------------------------------------------------------------------------
# Few-Shot Prompts
# ---------------------------------------------------------------------------

# Example bank for SQL generation
SQL_EXAMPLES = [
    {
        "question": "Find all customers who placed more than 5 orders.",
        "query": "SELECT customer_id, COUNT(*) AS order_count FROM orders GROUP BY customer_id HAVING COUNT(*) > 5;",
    },
    {
        "question": "Get the top 3 products by total revenue.",
        "query": "SELECT product_id, SUM(quantity * unit_price) AS revenue FROM order_items GROUP BY product_id ORDER BY revenue DESC LIMIT 3;",
    },
    {
        "question": "List employees hired in 2023.",
        "query": "SELECT * FROM employees WHERE YEAR(hire_date) = 2023;",
    },
]

SQL_EXAMPLE_TEMPLATE = PromptTemplate(
    input_variables=["question", "query"],
    template="Question: {question}\nSQL: {query}",
)

FEW_SHOT_SQL_GENERATOR = FewShotPromptTemplate(
    examples=SQL_EXAMPLES,
    example_prompt=SQL_EXAMPLE_TEMPLATE,
    prefix="Convert the following natural language question to a SQL query.\n",
    suffix="Question: {question}\nSQL:",
    input_variables=["question"],
)


# ---------------------------------------------------------------------------
# Chain-of-Thought (CoT) Prompts
# ---------------------------------------------------------------------------

CHAIN_OF_THOUGHT = PromptTemplate(
    input_variables=["problem"],
    template="""Solve the following problem step by step.
Show your reasoning for each step before giving the final answer.

Problem: {problem}

Let's think step by step:
Step 1:""",
)

CHAIN_OF_THOUGHT_MATH = PromptTemplate(
    input_variables=["question"],
    template="""Answer the following math problem.
Think through it carefully step by step.

Question: {question}

Reasoning:
""",
)


# ---------------------------------------------------------------------------
# System Prompt Design Patterns (for Chat Models)
# ---------------------------------------------------------------------------

def build_analyst_prompt(domain: str, output_format: str = "markdown") -> ChatPromptTemplate:
    """
    Build a system prompt for a domain-specific analyst assistant.

    Args:
        domain: The expertise domain (e.g. "financial", "medical", "legal").
        output_format: Desired output format ("markdown", "json", "plain").

    Returns:
        ChatPromptTemplate ready for use with a chat model.
    """
    system_msg = f"""You are an expert {domain} analyst with 15+ years of experience.
Your role is to provide accurate, concise, and actionable analysis.

Guidelines:
- Base your answers strictly on the provided data or context.
- Acknowledge uncertainty when data is insufficient.
- Format your response in {output_format}.
- Never fabricate data, statistics, or citations.
- If asked outside your domain, politely redirect."""

    return ChatPromptTemplate.from_messages([
        ("system", system_msg),
        ("human", "{user_message}"),
    ])


# ---------------------------------------------------------------------------
# Self-Consistency Helper
# ---------------------------------------------------------------------------

def self_consistency_prompt(question: str, n_samples: int = 3) -> list[str]:
    """
    Generate n variations of a CoT prompt for the same question.
    Majority vote across answers improves reliability.

    Args:
        question: The reasoning question.
        n_samples: Number of prompt variations to generate.

    Returns:
        List of prompt strings.
    """
    base = CHAIN_OF_THOUGHT.format(problem=question)
    # Each sample uses the same prompt; the model's stochasticity creates diversity
    return [base] * n_samples


def majority_vote(answers: list[str]) -> str:
    """
    Select the most common answer from a list of LLM responses.

    Args:
        answers: List of answer strings from multiple LLM calls.

    Returns:
        The most frequently occurring answer.
    """
    from collections import Counter
    # Normalize: strip, lowercase
    normalized = [a.strip().lower() for a in answers]
    most_common = Counter(normalized).most_common(1)[0][0]
    return most_common


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Zero-Shot Classification Prompt ===")
    print(ZERO_SHOT_CLASSIFICATION.format(text="The product exceeded all my expectations!"))

    print("\n=== Few-Shot SQL Generator Prompt ===")
    print(FEW_SHOT_SQL_GENERATOR.format(question="Find all products with stock less than 10 units."))

    print("\n=== Chain-of-Thought Prompt ===")
    print(CHAIN_OF_THOUGHT.format(
        problem="A store sells apples for $1.20 each. If a customer buys 7 apples and pays with a $10 bill, how much change do they receive?"
    ))
