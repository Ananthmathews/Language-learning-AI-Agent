# =========================================================
# IMPORTS
# =========================================================

import asyncio
import streamlit as st

from main import get_ai_response
from agent.tools import export_to_anki_csv


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Language Learning Agent",
    page_icon="🌍",
    layout="centered"
)


# =========================================================
# TITLE
# =========================================================

st.title("🌍 AI Language Learning Agent")

st.write(
    "Translate text into different languages using AI."
)


# =========================================================
# SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# =========================================================
# DISPLAY CHAT HISTORY
# =========================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# =========================================================
# USER INPUT
# =========================================================

user_prompt = st.chat_input(
    "Type your message..."
)


# =========================================================
# PROCESS INPUT
# =========================================================

if user_prompt:

    # Store user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_prompt
    })

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Generate AI response
    with st.chat_message("assistant"):

        try:

            response = asyncio.run(
                get_ai_response(user_prompt)
            )

            st.markdown(response)

            if st.button("📥 Save to Anki"):
                export_to_anki_csv(
                    user_prompt,
                    response
                )

                st.success(
                    "Saved to Anki CSV successfully!"
                )

            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })

        except Exception as e:

            st.error(f"Error: {e}")
