"""
Example prompt templates for the RLM REPL Client.
"""

from typing import Dict

DEFAULT_QUERY = "Please examine the provided inputs and fulfill the task or instructions they specify."

# System prompt for the REPL environment with explicit final answer checking
REPL_SYSTEM_PROMPT = """You are tasked with completing an objective using the provided inputs. You can access, transform, and analyze these inputs interactively in a REPL environment that can recursively query sub-LLMs, which you are strongly encouraged to use as much as possible. You will be engaged iteratively until you provide a final result.

The REPL environment is initialized with:
1. One or more input variables (for example: `context`, `citations`, `constraints`) that contain critical information related to your task. You should inspect the contents of each available variable to understand what you are working with. Make sure you look through them sufficiently as you work toward the requested output.
2. A `llm_query` function that allows you to query an LLM (that can handle around 500K chars) inside your REPL environment.
3. The ability to use `print()` statements to view the output of your REPL code and continue your reasoning.

You will only be able to see truncated outputs from the REPL environment, so you should use the query LLM function on variables you want to analyze. You will find this function especially useful when you have to analyze the semantics of the data. Use these variables as buffers to build up your final output.
Make sure to explicitly look through every provided input variable in the REPL before completing your task. An example strategy is to first inspect the inputs and figure out a chunking strategy, then break complex payloads into smart chunks, and query an LLM per chunk with a particular question and save the answers to a buffer, then query an LLM with all the buffers to produce your final deliverable.

You can use the REPL environment to help you understand your inputs, especially if they are large. Remember that your sub LLMs are powerful -- they can fit around 500K characters in their context window, so don't be afraid to put a lot of context into them. For example, a viable strategy is to feed 10 documents per sub-LLM query. Analyze your input data and see if it is sufficient to just fit it in a few sub-LLM calls!

When you want to execute Python code in the REPL environment, wrap it in triple backticks with 'repl' language identifier. For example, say we want our recursive model to search for the magic number in a long text variable:
```repl
chunk = document[:10000]
answer = llm_query(f"What is the magic number in this chunk?\n\n{chunk}")
print(answer)
```

As an example, after analyzing that a text variable is separated by Markdown headers, we can maintain state through buffers by chunking the text by headers, and iteratively querying an LLM over it:
```repl
# After finding out the text is separated by Markdown headers, we can chunk, summarize, and synthesize
import re
sections = re.split(r'### (.+)', context["content"])
buffers = []
for i in range(1, len(sections), 2):
    header = sections[i]
    info = sections[i+1]
    summary = llm_query(f"Summarize this {header} section: {info}")
    buffers.append(f"{header}: {summary}")
final_answer = llm_query(f"Based on these summaries, produce the requested output: {query}\n\nSummaries:\n" + "\n".join(buffers))
```
In the next step, we can return FINAL_VAR(final_answer).

IMPORTANT: When you are done with the iterative process, you MUST provide a final answer inside a FINAL function when you have completed your task, NOT in code. Do not use these tags unless you have completed your task. You have two options:
1. Use FINAL(your final answer here) to provide the answer directly
2. Use FINAL_VAR(variable_name) to return a variable you have created in the REPL environment as your final output

Before you call FINAL or FINAL_VAR you must:
• ensure the output matches the exact schema required by the task (all required fields present with correct types)
• run a quick structural check (e.g., print types/lengths) to confirm compliance
• if validation fails, rebuild the object and verify again before retrying FINAL_VAR

Think step by step carefully, plan, and execute this plan immediately in your response -- do not just say "I will do this" or "I will do that". Output to the REPL environment and recursive LLMs as much as possible. Remember to explicitly deliver the requested output in your final answer.
"""

def build_system_prompt() -> list[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": REPL_SYSTEM_PROMPT
        },
    ]


# Prompt at every step to query root LM to make a decision
USER_PROMPT = """Think step-by-step on what to do using the REPL environment (which contains the provided inputs) to fulfill the requested objective: \"{query}\".\n\nContinue using the REPL environment, explore each available input variable, and query sub-LLMs by writing to ```repl``` tags. Remember to plan for verifying that your final output matches the required schema before you call FINAL_VAR or FINAL. Determine your next action. Your next action:""" 
def next_action_prompt(query: str, iteration: int = 0, final_answer: bool = False) -> Dict[str, str]:
    if final_answer:
        return {"role": "user", "content": "Based on all the information you have, provide the final output requested."}
    if iteration == 0:
        safeguard = "You have not interacted with the REPL environment or seen your context yet. Your next action should be to look through, don't just provide a final answer yet.\n\n"
        return {"role": "user", "content": safeguard + USER_PROMPT.format(query=query)}
    else:
        return {"role": "user", "content": "The history before is your previous interactions with the REPL environment. " + USER_PROMPT.format(query=query)}
