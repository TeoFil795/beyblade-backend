from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import os
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict

# --- CONFIGURAZIONE INIZIALE ---
app = FastAPI()

# Configura CORS (Permette al tuo frontend di parlare con questo backend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In produzione metti l'URL del tuo sito invece di "*"
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Leggi la chiave dalle variabili d'ambiente (per Render)
# Se testi in locale, assicurati di settare questa variabile o incolla la chiave (SCONSIGLIATO)
api_key = os.environ.get("OPENAI_API_KEY") 
client = OpenAI(api_key=api_key)

# Variabili globali per i dati
GLOBAL_DF = None

# --- MODELLI DATI (Input/Output) ---
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message] # Riceviamo tutta la cronologia dal frontend
    question: str

# --- FUNZIONI DI SUPPORTO (Il tuo vecchio codice pulito) ---
def load_data():
    global GLOBAL_DF
    print("⏳ Caricamento dati all'avvio...")
    
    # In produzione su Render, è meglio se committi direttamente il file .pkl
    # così non deve ricalcolare tutto ogni volta che il server si riavvia.
    CACHE_FILE = "beyblade_embeddings_cache.pkl"
    
    if os.path.exists(CACHE_FILE):
        GLOBAL_DF = pd.read_pickle(CACHE_FILE)
        print("✅ Dati caricati dalla cache.")
    else:
        # Qui dovresti gestire il caso in cui manca la cache
        # Per ora assumiamo che tu carichi il .pkl insieme al codice su GitHub
        print("❌ ERRORE: Cache .pkl non trovata. Esegui lo script locale per generarla e caricala su Git.")
        GLOBAL_DF = None

def search_combo_smart(query, top_k_candidates=100):
    if GLOBAL_DF is None: return []
    
    # Ricerca Semantica
    query_embedding = client.embeddings.create(input=[query], model="text-embedding-3-small").data[0].embedding
    matrix = np.vstack(GLOBAL_DF['embedding'].values)
    query_vec = np.array(query_embedding).reshape(1, -1)
    similarities = cosine_similarity(query_vec, matrix)
    
    top_indices = similarities[0].argsort()[-top_k_candidates:][::-1]
    candidates_df = GLOBAL_DF.iloc[top_indices].copy()

    # Riordino per Rank Ufficiale
    candidates_df = candidates_df.sort_values(by='Rank', ascending=True)
    best_results = candidates_df.head(30)
    
    return best_results['rag_content'].tolist()

# --- EVENTI SERVER ---
@app.on_event("startup")
async def startup_event():
    # Carica i dati appena il server parte
    load_data()

# --- ENDPOINT API (La "Porta" per il tuo frontend) ---
@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    if not api_key:
        raise HTTPException(status_code=500, detail="API Key mancante sul server")
    
    if GLOBAL_DF is None:
         raise HTTPException(status_code=500, detail="Database dati non caricato")

    question = request.question
    
    # 1. RAG: Cerca contesto
    context_list = search_combo_smart(question)
    context_str = "\n\n".join(context_list) if context_list else "Nessun dato specifico trovato."

    # 2. System Prompt
    system_message = {
        "role": "system",
        "content": f"""Sei un Blader esperto.
        DATI TROVATI: {context_str}
        ISTRUZIONI: Rispondi basandoti sul RANK UFFICIALE. Usa Markdown."""
    }

    # 3. Costruisci messaggi (System + Cronologia passata dal frontend + Nuova domanda)
    # Convertiamo i messaggi Pydantic in dizionari
    history = [{"role": m.role, "content": m.content} for m in request.messages]
    
    # Limitiamo la history agli ultimi 6 messaggi
    final_messages = [system_message] + history[-6:] + [{"role": "user", "content": question}]

    # 4. Chiama OpenAI
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=final_messages
        )
        answer = response.choices[0].message.content
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Endpoint di test
@app.get("/")
def home():
    return {"status": "BeyBlade Brain is active ⚔️"}