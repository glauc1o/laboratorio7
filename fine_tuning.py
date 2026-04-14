import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, TaskType, get_peft_model
from trl import SFTTrainer

MODEL_NAME = "meta-llama/Llama-2-7b-hf"        
OUTPUT_DIR = "./llama2-art-storytelling-qlora"  
TRAIN_FILE = "data/train.jsonl"
TEST_FILE = "data/test.jsonl"
MAX_SEQ_LENGTH = 512

def build_bnb_config() -> BitsAndBytesConfig:
    """
    Carrega o modelo base em 4-bits usando NormalFloat4 (nf4) e
    compute dtype float16, evitando estouro de memória GPU.
    """
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",          
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,      
    )

def build_lora_config() -> LoraConfig:
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=64,           
        lora_alpha=16,  
        lora_dropout=0.1,  
        bias="none",
        target_modules=[
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

def build_training_arguments() -> TrainingArguments:
    return TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        optim="paged_adamw_32bit",
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        fp16=True,
        logging_dir="./logs",
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
        gradient_checkpointing=True,
        group_by_length=True,
    )


def format_prompt(example: dict) -> dict:
    text = (
        f"<s>[INST] {example['prompt']} [/INST] {example['response']} </s>"
    )
    return {"text": text}


def main():
    print("=" * 65)
    print("Laboratório 07 – Fine-Tuning com LoRA e QLoRA")
    print("Domínio: Arte e Criação de Histórias")
    print("=" * 65)

    print("\n[1/5] Carregando dataset...")
    raw_datasets = load_dataset(
        "json",
        data_files={"train": TRAIN_FILE, "test": TEST_FILE},
    )
    train_dataset = raw_datasets["train"].map(format_prompt)
    eval_dataset = raw_datasets["test"].map(format_prompt)
    print(f"  Treino: {len(train_dataset)} amostras | Teste: {len(eval_dataset)} amostras")

    print("\n[2/5] Configurando quantização 4-bit (nf4 + float16)...")
    bnb_config = build_bnb_config()

    print(f"\n[3/5] Carregando modelo base: {MODEL_NAME}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("\n[4/5] Aplicando LoRA (r=64, alpha=16, dropout=0.1)...")
    lora_config = build_lora_config()
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print("\n[5/5] Iniciando treinamento com SFTTrainer...")
    training_args = build_training_arguments()

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=lora_config,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        tokenizer=tokenizer,
        args=training_args,
    )

    trainer.train()

    print(f"\nSalvando modelo adaptador em: {OUTPUT_DIR}/final_adapter")
    trainer.model.save_pretrained(f"{OUTPUT_DIR}/final_adapter")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/final_adapter")

    print("\n✓ Fine-tuning concluído com sucesso!")
    print(f"  Adaptador salvo em: {OUTPUT_DIR}/final_adapter")


if __name__ == "__main__":
    main()