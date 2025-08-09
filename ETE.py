import spacy
import numpy as np
import streamlit as st

# Carga el modelo de español
nlp = spacy.load("es_core_news_md")

st.title("Tokenización y Embeddings con spaCy")

frase = st.text_input("Escribe aquí una frase:")

if frase:
    doc = nlp(frase)
    st.write("### Tokens e identificadores:")
    for i, token in enumerate(doc):
        st.write(f"Índice: {i} | Token: '{token.text}' - Identificador: {token.lemma_} | ID numérico: {token.orth}")

    st.write("### Visualización de tokens:")
    st.write(" | ".join([token.text for token in doc]))

    indices = list(range(len(doc)))
    if indices:
        indice = st.selectbox("Elige el índice del token para ver su embedding:", indices)
        token = doc[indice]
        st.write(f"**Embedding del token '{token.text}':**")
        st.write(token.vector)
        st.write(f"**Dimensiones del embedding:** {token.vector.shape[0]}")

        # Buscar las 5 palabras más próximas en el vocabulario (excepto el propio token)
        N = 5
        similitudes = []
        token_vector = token.vector
        for lex in nlp.vocab:
            if lex.has_vector and lex.is_lower and lex.is_alpha and lex.text != token.text:
                sim = np.dot(token_vector, lex.vector) / (np.linalg.norm(token_vector) * np.linalg.norm(lex.vector))
                similitudes.append((lex.text, sim))

        # Ordenar por similitud descendente y mostrar los N primeros
        similitudes = sorted(similitudes, key=lambda x: x[1], reverse=True)[:N]
        if similitudes:
            st.write(f"**{N} palabras más próximas según el embedding:**")
            for palabra, sim in similitudes:
                st.write(f"{palabra} (similitud: {sim:.3f})")
        else:
            st.write("No se encontraron palabras próximas en el vocabulario.")