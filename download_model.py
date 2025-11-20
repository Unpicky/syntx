from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "mistralai/Mistral-7B-Instruct-v0.2"
local_dir = "models/llama-base"

print("Downloading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=local_dir)

print("Downloading model...")
model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=local_dir, torch_dtype="auto")

print("Done: model and tokenizer saved to", local_dir)
