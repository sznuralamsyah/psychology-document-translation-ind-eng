from transformers import MarianMTModel, MarianTokenizer
import torch
from datasets import load_dataset

# =========== 1. SETUP ===========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

# =========== 2. LOAD DATASET ===========
dataset = load_dataset(
    "json",
    data_files={
        "train": "data_train.jsonl",
        "test": "data_test.jsonl"
    }
)
print(f"✅ Dataset loaded: {len(dataset['train'])} train, {len(dataset['test'])} test\n")

# =========== 3. LOAD MARIANMT MODEL ===========
# Model khusus Indonesian-English
model_name = "Helsinki-NLP/opus-mt-id-en"
print(f"Loading {model_name}...")

tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)
model = model.to(device)

print("✅ MarianMT model loaded!")
print(f"Model has {sum(p.numel() for p in model.parameters()):,} parameters\n")

# =========== 4. PREPROCESSING UNTUK MARIANMT ===========
def preprocess_marian_batch(batch):
    """Preprocessing untuk MarianMT"""
    inputs = batch["source"]
    targets = batch["target"]
    
    # Tokenize inputs (MarianMT tidak perlu prefix)
    model_inputs = tokenizer(
        inputs,
        max_length=128,
        truncation=True,
        padding="max_length",
        return_tensors="pt" if not isinstance(inputs, list) else None
    )
    
    # Tokenize targets
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets,
            max_length=128,
            truncation=True,
            padding="max_length",
            return_tensors="pt" if not isinstance(targets, list) else None
        )
    
    # Replace padding dengan -100
    if isinstance(labels, dict) and "input_ids" in labels:
        labels["input_ids"][labels["input_ids"] == tokenizer.pad_token_id] = -100
        model_inputs["labels"] = labels["input_ids"]
    else:
        # Handle batch processing
        labels_input_ids = labels["input_ids"]
        for i in range(len(labels_input_ids)):
            labels_input_ids[i] = [
                token if token != tokenizer.pad_token_id else -100 
                for token in labels_input_ids[i]
            ]
        model_inputs["labels"] = labels_input_ids
    
    return model_inputs

# =========== 5. TRAINING SETUP ===========
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer, DataCollatorForSeq2Seq

# Tokenize dataset
print("🔄 Tokenizing dataset...")
tokenized_dataset = dataset.map(
    preprocess_marian_batch,
    batched=True,
    remove_columns=dataset["train"].column_names
)
print("✅ Tokenization complete!\n")

# Data collator
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True
)

# Training arguments
training_args = Seq2SeqTrainingArguments(
    output_dir="./marianmt_psychology",
    eval_strategy="epoch",
    learning_rate=5e-5,  # Learning rate kecil untuk fine-tuning
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=1,
    num_train_epochs=10,  # Dataset kecil butuh lebih banyak epochs
    weight_decay=0.01,
    save_total_limit=2,
    predict_with_generate=True,
    logging_steps=10,
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    fp16=False,
    report_to="none",
    push_to_hub=False
)

# Trainer
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    tokenizer=tokenizer,
    data_collator=data_collator
)

# =========== 6. TRAIN ===========
print("🚀 Training MarianMT model...")
train_result = trainer.train()
print("✅ Training completed!\n")

# =========== 7. EVALUATE ===========
def evaluate_model():
    print("📊 Evaluating model...")
    model.eval()
    
    test_samples = dataset["test"]
    correct = 0
    
    print("\n" + "="*70)
    print("EVALUATION RESULTS:")
    print("="*70)
    
    for i in range(min(5, len(test_samples))):
        source = test_samples[i]["source"]
        target = test_samples[i]["target"]
        
        # Tokenize input
        inputs = tokenizer(source, return_tensors="pt", truncation=True, padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate translation
        with torch.no_grad():
            outputs = model.generate(**inputs, max_length=128)
        
        translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print(f"\nSample {i+1}:")
        print(f"  Source: {source}")
        print(f"  Target: {target}")
        print(f"  Output: {translation}")
        
        # Simple similarity check
        if translation.lower().strip() == target.lower().strip():
            correct += 1
            print(f"  ✓ Exact match!")
        else:
            print(f"  ✗ No exact match")
    
    print("\n" + "="*70)
    print(f"Exact matches: {correct}/{min(5, len(test_samples))}")
    print("="*70 + "\n")

evaluate_model()

# =========== 8. SAVE MODEL ===========
print("💾 Saving model...")
trainer.save_model("./marianmt_psychology_final")
tokenizer.save_pretrained("./marianmt_psychology_final")
print("✅ Model saved!\n")

# =========== 9. TEST NEW SENTENCES ===========
print("🧪 Testing on new psychology sentences:")
test_cases = [
    "Saya merasa cemas ketika berbicara di depan umum.",
    "Terapi perilaku kognitif efektif untuk depresi.",
    "Kesadaran diri meningkatkan kualitas hubungan interpersonal.",
    "Stres kronis dapat menyebabkan gangguan kecemasan.",
    "Mindfulness membantu mengurangi gejala insomnia."
]

print("\n" + "="*70)
for i, text in enumerate(test_cases):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=128)
    
    translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"\n{i+1}. ID: {text}")
    print(f"   EN: {translation}")

print("\n" + "="*70)
print("✨ Psychology Translation Model Ready! ✨")