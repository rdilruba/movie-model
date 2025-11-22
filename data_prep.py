import json
from transformers import AutoTokenizer

from pathlib import Path

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def parse_persona(persona_str):
    likes, dislikes = [], []
    for section in persona_str.split("["):
        if section.startswith("Like]"):
            likes.extend([s.strip("- ").strip() for s in section.split("\n") if s.strip() and not s.startswith("Like]")])
        elif section.startswith("Dislike]"):
            dislikes.extend([s.strip("- ").strip() for s in section.split("\n") if s.strip() and not s.startswith("Dislike]")])
    return {"likes": likes, "dislikes": dislikes}


def build_prompt(row):
    persona = parse_persona(row["user_persona"])
    likes = ", ".join(persona["likes"]) or "None"
    dislikes = ", ".join(persona["dislikes"]) or "None"
    seen = ", ".join(row["seen_movie_titles"])

    dialogue_history = "\n".join(row["dialogue"][:-2])
    target_response = row["dialogue"][-2]

    prompt = f"""You are a friendly movie recommender chatbot.
Here is the user information:

Likes: {likes}
Dislikes: {dislikes}
Watched movies: {seen}

Here is the ongoing conversation:
{dialogue_history}

Recommender:"""

    return {"prompt": prompt, "response": f" {target_response.split('Recommender:')[-1].strip()}{tokenizer.eos_token}"}


with open("train.json") as f:
    data = json.load(f)

processed = [build_prompt(d) for d in data]

Path("processed_data.jsonl").write_text("\n".join(json.dumps(p) for p in processed))
