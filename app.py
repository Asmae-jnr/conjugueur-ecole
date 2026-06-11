import streamlit as st
from chatbot import predire

st.set_page_config(page_title="Conjugueur École", page_icon="📚", layout="centered")

st.title("📚 Assistant de conjugaison – Niveau 5ème")
st.markdown("Identifie le **groupe** et le **temps** du verbe principal. Signale si le temps dépasse le niveau scolaire.")

# Initialiser l'historique des messages
if "messages" not in st.session_state:
    st.session_state.messages = []

# Afficher les messages précédents
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Zone de saisie (comme ChatGPT)
if user_input := st.chat_input("Tapez votre phrase..."):
    # Afficher le message utilisateur
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Obtenir la réponse
    with st.spinner("Analyse en cours..."):
        response = predire(user_input)

    # Afficher la réponse assistant
    with st.chat_message("assistant"):
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})