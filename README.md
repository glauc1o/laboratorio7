# Laboratório 07 – Especialização de LLMs com LoRA e QLoRA

> **Domínio do dataset:** Arte e Criação de Histórias

Pipeline completo de *fine-tuning* do **Llama 2 7B** utilizando técnicas de eficiência de parâmetros (**PEFT/LoRA**) e quantização (**QLoRA**), conforme roteiro do Lab 07 – iCEV Instituto de Ensino Superior.

---

## Estrutura do Repositório

```
lab07-qlora/
├── generate_dataset.py   # Passo 1 – Geração do dataset sintético via OpenAI API
├── finetune_qlora.py     # Passos 2-4 – Quantização, LoRA e treinamento
├── data/
│   ├── train.jsonl       # 90% dos pares gerados (≥ 45 amostras)
│   └── test.jsonl        # 10% dos pares gerados (≥ 5 amostras)
└── README.md
```

---

## Dependências

```bash
pip install openai datasets transformers peft trl bitsandbytes accelerate
```

> **Requisitos de hardware:** GPU com suporte a CUDA e pelo menos 16 GB de VRAM (com QLoRA 4-bit).  
> Testado com Python 3.10+.

---

## Como Executar

### Passo 1 – Geração do Dataset

```bash
export OPENAI_API_KEY="sua-chave-aqui"
python generate_dataset.py
```

O script gera **55 pares prompt/response** sobre arte e criação de histórias, divide em 90% treino / 10% teste e salva em `data/train.jsonl` e `data/test.jsonl`.

### Passos 2-4 – Fine-Tuning com QLoRA

```bash
# Autenticação no Hugging Face (necessário para Llama 2)
huggingface-cli login

python finetune_qlora.py
```

O modelo adaptador (pesos LoRA) será salvo em `./llama2-art-storytelling-qlora/final_adapter/`.

---

## Configurações Implementadas

### Quantização (Passo 2)

| Parâmetro | Valor |
|---|---|
| `load_in_4bit` | `True` |
| `bnb_4bit_quant_type` | `nf4` (NormalFloat 4-bit) |
| `bnb_4bit_compute_dtype` | `float16` |

### LoRA (Passo 3)

| Hiperparâmetro | Valor |
|---|---|
| Rank (`r`) | **64** |
| Alpha (`lora_alpha`) | **16** |
| Dropout (`lora_dropout`) | **0.1** |
| Task type | `CAUSAL_LM` |

### Otimizador (Passo 4)

| Parâmetro | Valor |
|---|---|
| Otimizador | `paged_adamw_32bit` |
| LR Scheduler | `cosine` |
| Warmup Ratio | `0.03` |
| Learning Rate | `2e-4` |

---

## Declaração de Uso de IA

> **Partes geradas/complementadas com IA, revisadas por Gláucio Monteiro.**

Ferramentas de IA generativa (Claude/ChatGPT) foram utilizadas como apoio para brainstorming de tópicos do dataset, estrutura inicial dos scripts e verificação de boas práticas de implementação. Todo o código foi revisado criticamente, adaptado às especificações do laboratório e validado conceitualmente.