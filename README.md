# QLoRA on Windows (RTX 3080 8 GB)

Набор утилит для обучения, инференса, сервинга и мержа LoRA-адаптера 7B-модели в 4‑битном режиме на одной RTX 3080 8 ГБ. Проверено с `mistralai/Mistral-7B-Instruct-v0.2`, сохранённой локально в `models/llama-base`, но можно использовать любую совместимую LLaMA/Mistral‑совместимую модель.

## Среда
- Python 3.10+
- Сначала ставим CUDA PyTorch (пример для CUDA 11.8):  
  `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`
- Затем зависимости проекта: `pip install -r requirements.txt` (включает transformers>=4.44, peft>=0.12, bitsandbytes>=0.43, fastapi+uvicorn).
- Проверка GPU/bitsandbytes: `python -m tests.test_gpu`

## Загрузка базовой модели
Скрипт кладёт Mistral-7B-Instruct в `models/llama-base` (кеш HF):
```bash
python download_model.py
```
Или используйте любое другое имя/путь через `--model_name_or_path` в командах ниже (учтите лицензию модели).

## Формат данных
`train.json` может содержать либо готовое поле `text`, либо раздельные поля, которые скрипт объединяет по шаблону с заголовками `### Инструкция / ### Контекст / ### Ответ`:
```json
{"text": "<готовый промпт + ответ>"}
```
```json
{
  "instruction": "Объясни QLoRA.",
  "input": "Контекст (опционально).",
  "output": "Ответ модели."
}
```
Можно переопределить названия полей (`--text_field`, `--prompt_field`, `--response_field`, …) и заголовки (`--instruction_header`, `--input_header`, `--response_header`).

## Обучение адаптера (QLoRA)
```bash
python train_qlora.py \
  --model_name_or_path models/llama-base \
  --dataset_path train.json \
  --output_dir models/cybermentor-lora-v3 \
  --num_train_epochs 3 \
  --per_device_train_batch_size 1 \
  --learning_rate 2e-4 \
  --max_length 512 \
  --use_bf16
```
- Загружает базу в 4-бит NF4 через bitsandbytes.
- Вешает LoRA только на `q_proj,v_proj`, включает gradient checkpointing по умолчанию.
- Оптимизатор `adamw_bnb_8bit`; сохраняет только адаптер + токенизатор в `output_dir`.
- Для быстрой проверки возьмите подмножество: `--max_train_samples 50`.

## Инференс CLI
```bash
python inference.py \
  --base_model_name_or_path models/llama-base \
  --adapter_path models/cybermentor-lora-v3 \
  --prompt "Расскажи про QLoRA в двух предложениях." \
  --max_new_tokens 200 \
  --do_sample --temperature 0.7 --top_p 0.9
```
Шаблон `### Инструкция / ### Ответ` добавляется автоматически; можно указать `--prompt_file` и `--use_bf16`.

## API + веб-клиент
```bash
python server.py \
  --base_model_name_or_path models/llama-base \
  --adapter_path models/cybermentor-lora-v1 \
  --host 0.0.0.0 --port 8000 \
  --allow_origins "*"
```
Откройте `http://localhost:8000` для клиента из `web/index.html` или обменивайтесь напрямую с `POST /api/generate`. Модель грузится один раз при старте. При развёртывании на VPS скопируйте `models/` и папку адаптера, настроив CORS на свой домен.

## Слияние адаптера в полные веса / GGUF
```bash
python merge_adapter.py \
  --base_model_name_or_path models/llama-base \
  --adapter_path models/cybermentor-lora-v3 \
  --output_dir merged-model \
  --gguf_output merged-model/cybermentor-q4_k_m.gguf \
  --gguf_outtype q4_k_m
```
Без `--gguf_output` создаётся только FP16 размёрженная модель (подходит для загрузки через Transformers). GGUF экспорт требует `llama-cpp-python >= 0.2.20`.
