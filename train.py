from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
import inspect
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from peft import LoraConfig, get_peft_model
import torch

device = "mps" if torch.backends.mps.is_available() else "cpu"

dataset = load_dataset("json", data_files="processed_data.jsonl")

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16 if device=="mps" else torch.float32)

model.to(device)
model.config.use_cache = False

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

MAX_LENGTH = 512

def tokenize_function(example: Dict[str, Any]) -> Dict[str, Any]:
    prompt: str = example["prompt"]
    response: str = example["response"]

    prompt_tokens = tokenizer(prompt, add_special_tokens=False)
    response_tokens = tokenizer(response + tokenizer.eos_token, add_special_tokens=False)

    prompt_ids: List[int] = prompt_tokens["input_ids"]
    prompt_attn: List[int] = prompt_tokens["attention_mask"]
    response_ids: List[int] = response_tokens["input_ids"]
    response_attn: List[int] = response_tokens["attention_mask"]

    total_len = len(prompt_ids) + len(response_ids)
    if total_len > MAX_LENGTH:
        overflow = total_len - MAX_LENGTH
        if overflow < len(prompt_ids):
            prompt_ids = prompt_ids[overflow:]
            prompt_attn = prompt_attn[overflow:]
        else:
            prompt_ids = []
            prompt_attn = []

    input_ids: List[int] = prompt_ids + response_ids
    attention_mask: List[int] = prompt_attn + response_attn
    labels: List[int] = ([-100] * len(prompt_ids)) + response_ids

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


raw_train = dataset["train"]
split_datasets = raw_train.train_test_split(test_size=0.1, seed=42)
tokenized_train = split_datasets["train"].map(
    tokenize_function,
    batched=False,
    remove_columns=raw_train.column_names,
)
tokenized_eval = split_datasets["test"].map(
    tokenize_function,
    batched=False,
    remove_columns=raw_train.column_names,
)

def create_training_args():
    desired_kwargs = dict(
        output_dir="./movie_recommender_tinyllama",
        learning_rate=2e-4,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=200,
        save_total_limit=2,
        lr_scheduler_type="cosine",
        warmup_steps=50,
        fp16=False,
        bf16=False,
    )

    init_params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    init_params.discard("self")
    filtered_kwargs = {k: v for k, v in desired_kwargs.items() if k in init_params}
    return TrainingArguments(**filtered_kwargs)

training_args = create_training_args()


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
)

trainer.train()

output_dir = "./movie_recommender_tinyllama"
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)
