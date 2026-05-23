# =========================================================
# IMPORTS
# =========================================================

import os
import json
import random

from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


# =========================================================
# LOAD ENV VARIABLES
# =========================================================

load_dotenv()


# =========================================================
# OPENAI TRANSLATION MODEL
# =========================================================

translation_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


# =========================================================
# RANDOM WORDS TOOL
# =========================================================

@tool
def get_n_random_words(
    language: str,
    number_of_words: int,
) -> list:
    """
    Returns random vocabulary words
    from a selected language.
    """

    try:

        path = os.path.join(
            "data",
            language,
            "word-list-cleaned.json"
        )

        with open(path, "r", encoding="utf-8") as f:
            words_list = json.load(f)

        number_of_words = min(
            number_of_words,
            len(words_list)
        )

        random_words_dict = {
            k: words_list[k]
            for k in random.sample(
                list(words_list.keys()),
                number_of_words
            )
        }

        random_words = [
            item["word"]
            for item in random_words_dict.values()
        ]

        return random_words

    except FileNotFoundError:

        return [
            f"Language '{language}' data not found."
        ]

    except Exception as e:

        return [
            f"Error: {str(e)}"
        ]


# =========================================================
# TRANSLATION TOOL
# =========================================================

@tool
def translate_text(
    text: str,
    target_language: str,
) -> str:
    """
    Translates text into target language.
    """

    try:

        prompt = f"""
You are a professional multilingual translator.

TASK:
Translate the user text into {target_language}.

USER TEXT:
{text}

STRICT OUTPUT RULES:
- Return ONLY translated text
- Preserve original meaning accurately
- Preserve emotional tone naturally
- Use native-level phrasing
- No explanations
- No notes
- No labels
- No quotation marks
- No extra text
- Do not say:
  "Translation:"
  "Here is the translation:"
- Output only final translated text
"""

        response = translation_llm.invoke(prompt)

        return response.content.strip()

    except Exception as e:

        return f"Translation Error: {str(e)}"

import csv

# =========================================================
# EXPORT TO ANKI CSV
# =========================================================

def export_to_anki_csv(front: str, back:str):
    folder = "export"
    os.makedirs(folder, exist_ok=True)

    file_path = os.path.join(folder,"anki_cards.csv")
    file_exists = os.path.isfile(file_path)

    with open(file_path, mode= "a", newline ="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Write header only once
        if not file_exists:
            writer.writerow(["Front", "Back"])

        writer.writerow([front, back])

    return file_path
