# Movie Recommender Chatbot

A conversational movie recommendation system fine-tuned on the PEARL dataset using TinyLlama-1.1B-Chat-v1.0. This project implements a chatbot that provides personalized movie recommendations based on user preferences and conversation history.

Disclaimer: This README is AI generated, so take it with a grain of salt.

## Overview

This project fine-tunes the [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) model on the [PEARL dataset](https://huggingface.co/datasets/LangAGI-Lab/pearl) using LoRA (Low-Rank Adaptation) for efficient fine-tuning. The model learns to provide movie recommendations through conversational interactions, taking into account user preferences, watched movies, and dialogue history.

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd movie-model
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Data Preparation

**Note**: Before running the data preparation script, you need to download the PEARL dataset and save it as `train.json` in the project directory. You can download it from [HuggingFace](https://huggingface.co/datasets/LangAGI-Lab/pearl) or use the datasets library to export it.

The data preparation script processes the PEARL dataset into the required format:

```bash
python data_prep.py
```

This will:
- Read data from `train.json` (you need to provide this file)
- Parse user personas (likes/dislikes)
- Extract dialogue history and responses
- Create `processed_data.jsonl` file for training

**To get the data:**
```python
from datasets import load_dataset
import json

dataset = load_dataset("LangAGI-Lab/pearl", split="train")
data = [row for row in dataset]
with open("train.json", "w") as f:
    json.dump(data, f)
```

### 2. Training

Train the model using LoRA fine-tuning:

```bash
python train.py
```

The trained model (with LoRA adapters) will be saved in `./movie_recommender_tinyllama/`.

### 3. Inference Server

Start the FastAPI server:

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
```

Or with auto-reload for development:

```bash
uvicorn server:app --reload
```

The API will be available at `http://localhost:8000`.

#### API Endpoints

**POST `/recommend`**
- Generate movie recommendations based on user input
- Maintains conversation history per user (last 5 exchanges)
- Request body:
```json
{
  "user_id": "user123",
  "seen_movies": ["Inception", "The Matrix"],
  "wishlist": ["Sci-fi movies", "Action movies"],
  "prompt": "I'm looking for something thrilling"
}
```
- Response:
```json
{
  "response": "Based on your preferences, I recommend..."
}
```

**Note**: The server automatically manages conversation history per `user_id`. Each user's history is limited to the last 5 message exchanges.

#### Example API Usage

```bash
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user123",
    "seen_movies": ["Inception", "The Matrix"],
    "wishlist": ["Sci-fi", "Action"],
    "prompt": "I want something with great visuals"
  }'
```

## Model Details

### Base Model
- **TinyLlama-1.1B-Chat-v1.0**: A compact 1.1B parameter model based on Llama 2 architecture
- Optimized for chat applications
- Supports efficient inference on consumer hardware

### Fine-tuning Approach
- **LoRA (Low-Rank Adaptation)**: Parameter-efficient fine-tuning
- **Target Modules**: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- **LoRA Rank**: 8
- **LoRA Alpha**: 16
- **Dropout**: 0.05

### Dataset
- **PEARL**: A review-driven persona-knowledge grounded conversational recommendation dataset
- Contains 57K+ dialogue examples with user personas and movie recommendations
- Includes user preferences, watched movies, and multi-turn conversations

## Technical Details

### Tokenization
- Maximum sequence length: 512 tokens
- EOS token is appended to responses during data preparation
- Only response tokens contribute to loss (prompt tokens masked with -100)
- Sequences are truncated from the beginning of the prompt if they exceed MAX_LENGTH

### Hardware Requirements

**Training:**
- Minimum: 8GB GPU memory (or CPU with sufficient RAM)
- Recommended: 16GB+ GPU memory for faster training
- Supports MPS (Apple Silicon) and CPU (automatically detected)
- Uses float16 on MPS, float32 on CPU

**Inference:**
- Minimum: 4GB RAM
- Recommended: 8GB+ RAM for better performance
- Supports CUDA (device=0) and CPU (device=-1)
- Automatically detects CUDA availability

## Troubleshooting

### Common Issues

1. **Out of Memory during Training**
   - Reduce `per_device_train_batch_size` to 1
   - Increase `gradient_accumulation_steps`
   - Reduce `MAX_LENGTH` in train.py

2. **Model Loading Errors**
   - Ensure the model was saved correctly after training
   - Check that `movie_recommender_tinyllama/` directory exists
   - The server loads the model directly from the saved directory (PEFT adapters are merged during save)

3. **Data Preparation Issues**
   - Make sure `train.json` exists in the project directory
   - The file should contain a JSON array of PEARL dataset examples
   - You can download it from HuggingFace using the datasets library

4. **CUDA/MPS Issues**
   - Training: Automatically uses MPS on Apple Silicon, CPU otherwise
   - Inference: Automatically uses CUDA if available (device=0), otherwise CPU (device=-1)
   - For Apple Silicon inference, you may need to modify server.py to use MPS

## References

- [TinyLlama Model](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
- [PEARL Dataset](https://huggingface.co/datasets/LangAGI-Lab/pearl)
- [PEARL Paper](https://arxiv.org/abs/2403.04460)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)

## License

This project uses models and datasets with the following licenses:
- TinyLlama: Apache 2.0
- PEARL Dataset: CC-BY-4.0

## Citation

If you use this code or the PEARL dataset, please cite:

```bibtex
@article{kim2024pearl,
  title={Pearl: A Review-driven Persona-Knowledge Grounded Conversational Recommendation Dataset},
  author={Kim, Minjin and Kim, Minju and Kim, Hana and Kwak, Beong-woo and Chun, Soyeon and Kim, Hyunseo and Kang, SeongKu and Yu, Youngjae and Yeo, Jinyoung and Lee, Dongha},
  journal={arXiv preprint arXiv:2403.04460},
  year={2024}
}
```

