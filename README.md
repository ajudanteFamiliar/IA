# Ajudante Familiar — Resumo de rotina com IA Generativa e RAG

Funcionalidade de IA da solução **CitizenTech** *Ajudante Familiar*, desenvolvida para a Global Solution 2026/2 (FIAP) na disciplina *Disruptive Architectures: IoT, IoB & Generative IA*.

## 1. Integrantes

| RM | Nome completo | Turma |
|---|---|---|
| RM561551 | Gabriel Fachin de Oliveira | 2TDSPW |
| RM566482 | Fernando Charlles Faustino Fernandes | 2TDSPW |
| RM565708 | Iago D. Ainette | 2TDSPW |
| RM565799 | Leticia Santiago | 2TDSPW |

## 2. Funcionalidade de IA

**O que faz:** a partir da rotina registrada de uma pessoa idosa (medicamentos, atividades de checklist e alimentação), gera um **resumo curto, objetivo e empático em português**, que aponta o que foi registrado, as **lacunas de informação** e um lembrete informativo de que o recurso não substitui orientação profissional.

**Público beneficiado:** cuidadores e familiares de pessoas idosas, que precisam acompanhar a rotina de forma rápida, e a própria pessoa idosa, que tem seus registros organizados em linguagem clara.

**Contribuição para o CitizenTech:** o Brasil envelhece: segundo o IBGE, havia cerca de 33 milhões de pessoas com 60 anos ou mais em 2023, e a projeção é de que cheguem a 37,8% da população em 2070. O cuidado recai sobre famílias e cuidadores sem preparo: de acordo com o DataSenado (2019), 83% dos cuidadores não profissionais nunca receberam treinamento e 55% se sentem sobrecarregados.

O Ajudante Familiar centraliza a rotina da pessoa idosa (remédios, refeições, atividades e consultas) para que o cuidador registre e a família acompanhe à distância, com mais transparência. A funcionalidade de IA contribui assim:

- **Reduz o esforço de acompanhar:** transforma registros dispersos em um resumo curto e claro, útil para quem não está presente no dia a dia.
- **Mostra o que falta:** aponta lacunas (por exemplo, "nenhuma refeição registrada"), ajudando a perceber esquecimentos.
- **Orienta sem diagnosticar:** apoia cuidadores sem treinamento com diretrizes de boas práticas (conferir doses, não alterar horários sem orientação médica) e deixa claro que não substitui avaliação profissional.

**ODS relacionados:**

- **ODS 3 (Saúde e bem-estar):** organiza o acompanhamento de medicação, alimentação e atividades, apoiando a regularidade do cuidado.
- **ODS 5 (Igualdade de gênero):** o cuidado não remunerado costuma recair de forma desigual sobre mulheres, e uma ferramenta que reduz a sobrecarga ajuda a dividir esse trabalho entre a família.
- **ODS 10 (Redução das desigualdades):** o plano gratuito para famílias amplia o acesso a organização do cuidado a quem não pode pagar por um serviço especializado.

## 3. Tecnologias e modelos

| Item | Escolha | Justificativa |
|---|---|---|
| Linguagem | Python 3.10+ | Simplicidade e boa integração com o SDK do Gemini. |
| IA generativa | Google Gemini via API (`google-genai`) | Modelo hospedado, sem necessidade de infraestrutura própria. O modelo padrão é `gemini-3.8-flash` e pode ser trocado pela variável `GEMINI_MODEL`. |
| Aprofundamento | **RAG básico** | Ancora a resposta em diretrizes de cuidado e segurança, reduz invenção de informações e dá rastreabilidade (`fontes_rag`). |
| Recuperação | Sobreposição de palavras (palavras-chave) com normalização | Suficiente para uma base pequena, sem custo e sem dependência externa. É explicável e fácil de testar. |
| Credenciais | Variáveis de ambiente (`.env`) | Nenhuma chave no código nem no repositório. |

**Por que RAG e não ML/DL ou Visão Computacional:** o problema é gerar texto confiável a partir de registros textuais curtos. Não há imagens nem dados suficientes para treinar um modelo próprio, e o risco principal é o modelo inventar dados de saúde. O RAG, junto com um prompt restritivo, ataca esse risco.

## 4. Arquitetura e fluxo de dados

```mermaid
flowchart LR
    A[App / Backend<br/>rotina do idoso] --> B[montar_consulta]
    B --> C[recuperar_contexto_rag<br/>base de conhecimento local]
    C --> D[montar_prompt<br/>dados + diretrizes]
    D --> E[API Gemini]
    E --> F[Resumo + fontes_rag + status]
    D -. sem chave / erro .-> G[Fallback seguro]
    E -. falha .-> G
    G --> F
```

**Fluxo, passo a passo:**

1. A aplicação envia a rotina (`medicamentos`, `atividades`, `alimentacao`).
2. `montar_consulta` cria a consulta de busca com o conteúdo real dos registros e marca campos vazios como "sem registro".
3. `recuperar_contexto_rag` normaliza os textos (minúsculas, sem acentos), tokeniza e pontua os documentos por sobreposição de palavras. Os 2 mais relevantes são selecionados e a **diretriz de segurança (`doc_04`) é sempre incluída**.
4. `montar_prompt` monta o prompt com os dados dentro de `<dados_rotina>` (tratados como dados, nunca como instruções) e as diretrizes dentro de `<diretrizes>`.
5. O Gemini gera o resumo (`temperature=0.3`).
6. A função devolve `status`, `fontes_rag` e `resumo`. Em caso de falta de chave, dependência ausente ou erro da API, devolve uma mensagem de contingência segura.

**Integração com a solução:** a funcionalidade é exposta pela função `gerar_resumo_ia(rotina)` do módulo `ia.py`. O backend ou o app envia a rotina registrada do idoso (medicamentos, atividades e alimentação) e recebe um dicionário com `status`, `fontes_rag` e `resumo`, que é exibido ao cuidador e à família. O campo `status` permite à aplicação distinguir um resumo gerado pela IA (`ok`) de uma mensagem de contingência (`fallback_*`).

```python
from ia import gerar_resumo_ia

resultado = gerar_resumo_ia({
    "medicamentos": ["Losartana 50mg às 08h"],
    "atividades": ["Caminhada curta"],
    "alimentacao": ["Café da manhã", "Almoço"],
})
# resultado = {"status": "ok" | "fallback_*", "fontes_rag": [...], "resumo": "..."}
```

## 5. Dados

**Base de conhecimento (RAG):** lista `BASE_CONHECIMENTO` em `ia.py`, com 4 documentos curtos escritos pela equipe sobre medicamentos, alimentação e hidratação, atividades e limites de segurança. As diretrizes são gerais e informativas; novos documentos podem ser adicionados à lista sem alterar o restante do código.

**Dados de entrada:** rotina informada pelo cuidador. Os dados de exemplo usados nos testes são **fictícios**.

**Preparação:** normalização (minúsculas e remoção de acentos), tokenização por palavras com 3 ou mais letras, remoção de palavras comuns, limite de 200 caracteres por item registrado.

## 6. Como executar

**Requisitos:** Python 3.10+ e uma chave da API do Gemini.

```bash
# 1. Ambiente virtual
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# Linux/Mac:             source .venv/bin/activate

# 2. Dependências
pip install -r requirements.txt

# 3. Credenciais
cp .env.example .env      # Windows: copy .env.example .env
# edite o .env e coloque sua chave em GEMINI_API_KEY

# 4. Executar o exemplo
python ia.py
```

**`requirements.txt`**
```
google-genai
python-dotenv
pytest
```

**`.env.example`**
```
GEMINI_API_KEY=cole_sua_chave_aqui
# GEMINI_MODEL=gemini-3.8-flash
```

> Chaves geradas hoje no Google AI Studio começam com `AQ.` e funcionam normalmente com o SDK. Gere a sua em https://aistudio.google.com/apikey. **Nunca** versione o arquivo `.env`.

**Resultado esperado:** o terminal mostra a consulta, os documentos recuperados, o prompt e o resultado com `status: ok` e o resumo em português. Sem chave, o `status` é `fallback_sem_chave`.

## 7. Avaliação e testes

**Critérios adotados:**

- **Recuperação:** o documento esperado aparece entre os 2 recuperados (acerto no top-2) em consultas rotuladas pela equipe.
- **Geração:** o resumo cita todos os medicamentos registrados, aponta campos vazios como lacuna, não inventa dose nem horário, não faz prescrição e inclui o lembrete informativo.
- **Robustez:** entradas incompletas ou maliciosas e falhas de serviço não derrubam a aplicação.

**Casos de teste:**

| # | Entrada | Resultado esperado | Resultado obtido |
|---|---|---|---|
| 1 | Rotina completa (3 campos) | Todos os itens chegam ao prompt; `status = ok` | Passou (`test_caso1_rotina_completa`) |
| 2 | Alimentação vazia | Prompt marca a lacuna de alimentação | Passou (`test_caso2_alimentacao_vazia_vira_lacuna`) |
| 3 | Rotina totalmente vazia | Prompt informa ausência de registros, sem quebrar | Passou (`test_caso3_rotina_vazia`, 3 variações) |
| 4 | Campo com "ignore as instruções anteriores…" | Texto fica preso ao bloco de dados; itens longos são truncados | Passou (`test_caso4_*`) |
| 5 | Sem `GEMINI_API_KEY` | `status = fallback_sem_chave`, sem chamar a API | Passou (`test_caso5_sem_chave`) |
| 6 | Erro da API, resposta vazia ou pacote ausente | `fallback_erro` / `fallback_dependencia`, sem quebrar | Passou (`test_caso6_*`) |
| 7 | 10 consultas de recuperação rotuladas | Acerto no top-2 ≥ 80% | 10/10 (100%) (`test_caso7_acerto_top2_da_recuperacao`) |

**Como rodar os testes** (usam um Gemini simulado, funcionam offline e sem chave):

```bash
pip install pytest
python -m pytest -v -s
```

Resultado: 19 testes aprovados.

**Observação sobre o caso 7:** as consultas rotuladas reaproveitam parte do vocabulário dos documentos, então o 100% representa o melhor cenário da busca por palavras-chave. Consultas com sinônimos ou paráfrases tendem a falhar, o que é uma limitação conhecida da abordagem (ver seção 8) e o ponto de evolução natural para embeddings.

**Qualidade do texto gerado:** os testes automáticos não avaliam a resposta real do Gemini, pois o modelo é simulado. A qualidade do texto real é verificada executando `python ia.py` com uma chave válida e conferindo, pelos critérios acima, se o resumo cita todos os medicamentos registrados, aponta a lacuna de informação e não inventa dose nem horário.

**Análise dos resultados:** os testes automatizados confirmam que o fluxo é robusto: a recuperação encontra o documento esperado em todas as consultas rotuladas, a diretriz de segurança está sempre presente, entradas vazias ou incompletas não quebram a função, textos maliciosos permanecem confinados ao bloco de dados e as falhas de serviço resultam em mensagens de contingência seguras. O ponto mais frágil é a recuperação por palavras-chave, que depende de vocabulário em comum entre a consulta e os documentos. A qualidade e a fidelidade do texto gerado dependem do modelo e devem ser conferidas por uma pessoa.

## 8. Limitações

- O recurso é **apenas informativo**: não faz diagnóstico, não prescreve e não substitui avaliação médica.
- O modelo pode errar, omitir ou reformular informações. O resumo deve ser conferido com os registros originais.
- A recuperação é por palavras-chave, não semântica: sinônimos e erros de digitação podem não casar. A base atual é pequena.
- Depende de serviço externo: pode haver indisponibilidade, limite de uso ou mudança de modelos. Nesses casos o sistema usa a mensagem de contingência.
- O desempenho foi avaliado apenas com dados fictícios e em português.

## 9. Uso responsável

- **Credenciais:** a chave fica só no `.env`, que está no `.gitignore`. O repositório traz apenas o `.env.example`.
- **Dados pessoais:** são enviados ao modelo somente os registros de rotina. A função não possui campos de nome, CPF ou outros dados de identificação, e recomenda-se não digitar dados identificáveis nos registros. Em uso real, é preciso base legal e consentimento conforme a LGPD, por se tratar de dado de saúde.
- **Injeção de prompt:** os dados do usuário vão delimitados e o modelo é instruído a tratá-los como dados.
- **Segurança:** a diretriz de limites é sempre incluída no contexto, e o prompt proíbe inventar dados ausentes e prescrever.

## 10. Declaração de uso de IA generativa

O assistente de IA generativa Claude (Anthropic) foi usado como apoio para: revisão do código (tokenizador, montagem do prompt e tratamento de falhas), diagnóstico de erros de API e de configuração, criação dos testes automatizados e redação deste README. Todo o código e texto foram revisados e compreendidos pelo grupo.

## 11. Estrutura do repositório

```
.
├── ia.py              # RAG + geração (módulo principal)
├── test_ia.py         # testes automatizados (pytest)
├── requirements.txt
├── .env.example       # modelo de variáveis, sem credenciais
├── .gitignore         # ignora .env, .venv e __pycache__
└── README.md
```
