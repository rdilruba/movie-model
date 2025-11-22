from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from collections import deque
from typing import Dict

MODEL_PATH = "./movie_recommender_tinyllama"
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)
device = 0 if torch.cuda.is_available() else -1

generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    device=device
)

app = FastAPI(title="Movie Recommender Chat API")

chat_histories: Dict[str, deque] = {}

class ChatRequest(BaseModel):
    user_id: str
    seen_movies: list[str]
    wishlist: list[str]
    prompt: str


@app.post("/recommend")
def recommend_movie(req: ChatRequest):
    seen_movies = ", ".join(req.seen_movies) or "None"
    wishlist = ", ".join(req.wishlist) or "None"

    if req.user_id not in chat_histories:
        chat_histories[req.user_id] = deque(maxlen=5)

    history = chat_histories[req.user_id]

    dialogue_history = "\n".join(history)
    if dialogue_history:
        dialogue_history += "\n"

    full_prompt = f"""You are a friendly movie recommender chatbot.

Movies already watched:
{seen_movies}

Movies wishlist:
{wishlist}

Here is the ongoing conversation:
{dialogue_history}

Latest user message:
{req.prompt}

Recommender:"""
    print(dialogue_history)
    result = generator(
        full_prompt,
        max_new_tokens=150,
        temperature=0.8,
        top_p=0.8,
        do_sample=True
    )[0]["generated_text"]

    reply = result.split("Recommender:")[-1].strip()

    history.append(req.prompt)
    history.append(reply)
    return {"response": reply}
