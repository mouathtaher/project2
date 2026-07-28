"""
Day 1 - Task 1: Single Chain Text Summarizer
----------------------------------------------
Takes a block of text and returns a short summary using a single
PromptTemplate -> ChatOpenAI -> LLMChain pipeline.
"""

import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain
from langchain_openai import ChatOpenAI

# 1. Load the OpenAI API key from a .env file (create a .env with:
#    OPENAI_API_KEY=sk-...)
load_dotenv()
assert os.getenv("OPENAI_API_KEY"), "Set OPENAI_API_KEY in your .env file"

# 2. Set up the model
llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.7)

# 3. Build a reusable PromptTemplate
summarize_prompt = PromptTemplate(
    input_variables=["text"],
    template=(
        "Summarize the following text in 2-3 concise sentences.\n\n"
        "Text:\n{text}\n\n"
        "Summary:"
    ),
)

# 4. Wrap the prompt + model into a chain
summarize_chain = LLMChain(llm=llm, prompt=summarize_prompt)

if __name__ == "__main__":
    sample_text = """
    Today I need to finish the quarterly report, reply to five client
    emails, prepare slides for tomorrow's team meeting, pick up groceries
    on the way home, and call the dentist to reschedule my appointment.
    I also promised my manager I'd review the new hire's onboarding
    document before end of day.
    """

    result = summarize_chain.invoke({"text": sample_text})
    print("=== SUMMARY ===")
    print(result["text"].strip())