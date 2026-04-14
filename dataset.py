import json
import random
import os
from openai import OpenAI

# ─── Configuração ────────────────────────────────────────────────────────────
def get_api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key:
        import getpass
        key = getpass.getpass("Digite sua OpenAI API Key: ").strip()
    if not key:
        raise ValueError("API Key não fornecida. Encerrando.")
    return key

client = OpenAI(api_key=get_api_key())

DOMAIN_SYSTEM_PROMPT = """Você é um especialista em arte e criação de histórias.
Sua tarefa é gerar um par de instrução e resposta de alta qualidade sobre o domínio
de arte e narrativa criativa. As instruções devem ser variadas e cobrir temas como:
- Técnicas de escrita criativa (desenvolvimento de personagens, worldbuilding, plot)
- Movimentos artísticos (impressionismo, surrealismo, cubismo, etc.)
- Estrutura narrativa (arco do herói, três atos, in media res, etc.)
- Criação de diálogos e descrições literárias
- Análise de obras de arte e literatura
- Dicas práticas para escritores e artistas iniciantes
- Gêneros literários (fantasia, ficção científica, terror, romance, etc.)

Responda APENAS com um objeto JSON válido no seguinte formato, sem nenhuma
explicação adicional, sem blocos de código markdown:
{
  "prompt": "<instrução ou pergunta sobre arte/criação de histórias>",
  "response": "<resposta detalhada, educativa e prática com pelo menos 3 parágrafos>"
}"""

GENERATION_TOPICS = [
    "desenvolvimento de personagens complexos e memoráveis",
    "técnicas de worldbuilding para fantasia e ficção científica",
    "estrutura de três atos na narrativa",
    "como escrever diálogos naturais e envolventes",
    "o movimento impressionista na pintura",
    "técnicas de point of view (POV) na escrita",
    "como criar suspense em uma história",
    "o uso de metáforas e símbolos na literatura",
    "diferenças entre show don't tell na escrita criativa",
    "como construir um sistema de magia coerente",
    "o movimento surrealista e suas influências",
    "criação de vilões com motivações críveis",
    "como escrever cenas de ação dinâmicas",
    "o uso de foreshadowing (presságio) em narrativas",
    "técnicas de descrição de cenários e ambientes",
    "o realismo mágico como gênero literário",
    "como desenvolver a voz narrativa do autor",
    "estrutura do arco do herói de Joseph Campbell",
    "técnicas de pintura em aquarela",
    "como criar conflitos internos e externos nos personagens",
    "o expressionismo abstrato como movimento artístico",
    "escrita de cenas de abertura impactantes",
    "como usar o flashback efetivamente na narrativa",
    "técnicas de composição visual nas artes plásticas",
    "desenvolvimento de temas e mensagens em histórias",
    "como escrever finais satisfatórios",
    "o papel do narrador não confiável na literatura",
    "técnicas de escultura e suas tradições históricas",
    "como criar tensão sexual em romances",
    "o gênero de terror psicológico na literatura",
    "uso da perspectiva na arte visual",
    "como estruturar um conto curto",
    "o movimento dadaísta e a arte conceitual",
    "técnicas de pacing (ritmo) na narrativa",
    "como escrever prólogos eficazes",
    "o papel da cor na comunicação emocional na arte",
    "criação de sistemas políticos e sociais em worldbuilding",
    "técnicas de escrita para roteiros cinematográficos",
    "o naturalismo e o realismo na literatura do século XIX",
    "como desenvolver subtramas que enriquecem a história principal",
    "técnicas de gravura e impressão artística",
    "o uso de cliffhangers em narrativas seriadas",
    "como escrever personagens de diferentes culturas com autenticidade",
    "o papel da música como inspiração para a escrita criativa",
    "técnicas de storyboarding para quadrinhos e animação",
    "como criar economias e sistemas de troca em mundos ficcionais",
    "o simbolismo na arte religiosa medieval",
    "técnicas de revisão e edição de manuscritos",
    "como escrever cenas de batalha épicas",
    "o gênero steampunk e suas características visuais e narrativas",
    "como equilibrar descrição e ação no ritmo da narrativa",
    "técnicas de colagem como forma de expressão artística",
    "o uso de arquétipos jungianos na criação de personagens",
    "como criar mistérios bem estruturados com pistas justas",
    "o papel do silêncio e do espaço negativo na arte e na escrita",
]


def generate_pair(topic: str) -> dict | None:
    """Gera um par prompt/response para um tópico específico."""
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": DOMAIN_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Gere um par instrução/resposta sobre o seguinte tópico: {topic}",
                },
            ],
            temperature=0.85,
            max_tokens=800,
        )
        raw = response.choices[0].message.content.strip()
        pair = json.loads(raw)
        # Garante as chaves corretas
        assert "prompt" in pair and "response" in pair
        return pair
    except Exception as e:
        print(f"  [ERRO] Tópico '{topic}': {e}")
        return None


def main():
    print("=" * 60)
    print("Gerando dataset sintético – Domínio: Arte e Criação de Histórias")
    print("=" * 60)

    dataset: list[dict] = []

    for i, topic in enumerate(GENERATION_TOPICS, start=1):
        print(f"[{i:02d}/{len(GENERATION_TOPICS)}] Gerando par para: {topic}")
        pair = generate_pair(topic)
        if pair:
            dataset.append(pair)
            print(f"  ✓ Par gerado com sucesso.")
        else:
            print(f"  ✗ Falha – par ignorado.")

    print(f"\nTotal de pares gerados: {len(dataset)}")
    assert len(dataset) >= 50, (
        f"Dataset insuficiente: apenas {len(dataset)} pares gerados. Mínimo: 50."
    )

    # ─── Divisão treino/teste (90/10) ────────────────────────────────────────
    random.seed(42)
    random.shuffle(dataset)
    split_idx = int(len(dataset) * 0.9)
    train_data = dataset[:split_idx]
    test_data = dataset[split_idx:]

    print(f"Divisão → Treino: {len(train_data)} | Teste: {len(test_data)}")

    # ─── Salvar em .jsonl ─────────────────────────────────────────────────────
    def save_jsonl(data: list[dict], path: str):
        with open(path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"  Salvo: {path} ({len(data)} registros)")

    os.makedirs("data", exist_ok=True)
    save_jsonl(train_data, "data/train.jsonl")
    save_jsonl(test_data, "data/test.jsonl")

    print("\nDataset gerado com sucesso!")


if __name__ == "__main__":
    main()