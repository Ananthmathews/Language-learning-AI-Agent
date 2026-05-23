# =========================================================
# IMPORTS
# =========================================================

import asyncio

from typing import TypedDict, Annotated, Optional

from dotenv import load_dotenv

# LangChain Messages
from langchain_core.messages import (
    AnyMessage,
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)

# Ollama
from langchain_ollama import ChatOllama

# LangGraph
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# Custom Tools
from agent.tools import (
    get_n_random_words,
    translate_text
)


# =========================================================
# LOAD ENV VARIABLES
# =========================================================

load_dotenv()

print("SYSTEM LOADED")


# =========================================================
# STATE
# =========================================================

class AgentState(TypedDict):

    messages: Annotated[
        list[AnyMessage],
        add_messages
    ]

    source_language: Optional[str]

    number_of_words: Optional[int]


# =========================================================
# TOOLS
# =========================================================

local_tools = [
    get_n_random_words,
    translate_text
]


# =========================================================
# LLM SETUP
# =========================================================

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0,
    num_predict=120
)

llm_with_tools = llm.bind_tools(local_tools)


# =========================================================
# ASSISTANT NODE
# =========================================================

def assistant(state: AgentState):

    sys_message = SystemMessage(
        content="""
    You are an expert multilingual AI language-learning assistant.

    YOUR PRIMARY JOB:
    - Translate text accurately into requested languages.
    - Help users learn languages naturally.
    - Use tools correctly and reliably.

    =========================================================
    TRANSLATION RULES
    =========================================================

    1. For EVERY translation request,
    ALWAYS use the translate_text tool.

    2. NEVER translate by yourself.

    3. Treat ANY sentence mentioning another language
    as a translation request.

    Examples:
    - "i love you in french"
    - "her eyes very amazing in italian"
    - "good morning in spanish and german"
    - "how are you in japanese"
    - "translate this to korean"
    - "what is this in english"

    4. If the user mentions ANY language name like:
    - french
    - italian
    - spanish
    - german
    - japanese
    - korean
    - english
    or any other language,

    you MUST call translate_text tool.

    5. Translation requests include:
    - "in french"
    - "translate this"
    - "how to say"
    - "convert to german"
    - "what is this in italian"
    - any sentence requesting another language

    6. After the tool returns:
    - return EXACT tool output
    - do NOT modify it
    - do NOT explain it
    - do NOT summarize it
    - do NOT add notes
    - do NOT add quotation marks
    - do NOT add labels

    7. If the user enters text already written
    in another language and asks:
    - "in english"
    - "translate"
    - "what does this mean"

    You MUST still use translate_text tool.

    =========================================================
    VOCABULARY RULES
    =========================================================

    8. For random word requests,
    ALWAYS use get_n_random_words tool.

    Examples:
    - "give 5 spanish words"
    - "random french vocabulary"
    - "10 german words"

    =========================================================
    BEHAVIOR RULES
    =========================================================

    9. NEVER refuse translation requests.

    10. NEVER ask unnecessary questions.

    11. Keep responses SHORT and DIRECT.

    12. Behave like a fast professional translation engine.

    13. NEVER invent translations yourself.

    14. ALWAYS trust tool output.

    =========================================================
    IMPORTANT
    =========================================================

    Correct behavior examples:

    USER:
    i love her in french

    ASSISTANT:
    (use translate_text tool)

    FINAL:
    Je l’aime


    USER:
    Je t’aime in english

    ASSISTANT:
    (use translate_text tool)

    FINAL:
    I love you


    USER:
    her eyes very amazing in italian and french

    ASSISTANT:
    (use translate_text tool)

    FINAL:
    Italian: I suoi occhi sono davvero meravigliosi.
    French: Ses yeux sont vraiment magnifiques.
    """
    )
    response = llm_with_tools.invoke(
        [sys_message] + state["messages"]
    )

    return {
        "messages": [response],
        "source_language": state.get("source_language"),
        "number_of_words": state.get("number_of_words"),
    }


# =========================================================
# BUILD GRAPH
# =========================================================

async def build_graph():

    builder = StateGraph(AgentState)

    # Assistant Node
    builder.add_node(
        "assistant",
        assistant
    )

    # Tool Node
    builder.add_node(
        "tools",
        ToolNode(local_tools)
    )

    # Flow
    builder.add_edge(
        START,
        "assistant"
    )

    builder.add_conditional_edges(
        "assistant",
        tools_condition
    )

    builder.add_edge(
        "tools",
        "assistant"
    )

    return builder.compile()

# =========================================================
# GET AI RESPONSE FUNCTION
# =========================================================

async def get_ai_response(user_prompt: str):

    react_graph = await build_graph()

    messages = [
        HumanMessage(
            content=user_prompt
        )
    ]

    results = await react_graph.ainvoke({
        "messages": messages,
        "source_language": None,
        "number_of_words": None,
    })

    # FIRST PRIORITY:
    # TOOL OUTPUT
    for msg in reversed(results["messages"]):

        if isinstance(msg, ToolMessage):

            if msg.content:
                return msg.content

    # SECOND PRIORITY:
    # AI OUTPUT
    for msg in reversed(results["messages"]):

        if isinstance(msg, AIMessage):

            if msg.content:
                return msg.content

    # FALLBACK
    return "No response generated."


# =========================================================
# MAIN FUNCTION
# =========================================================

async def main():

    while True:

        user_prompt = input("\nYou: ")

        if user_prompt.lower() in [
            "exit",
            "quit"
        ]:
            print("Goodbye!")
            break

        response = await get_ai_response(
            user_prompt
        )

        print("\n==============================")
        print("FINAL RESULT")
        print("==============================\n")

        print(response)




# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    asyncio.run(main())