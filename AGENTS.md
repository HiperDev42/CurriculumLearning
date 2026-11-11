# Instrucoes para agentes

Este arquivo e a referencia compartilhada para agentes que trabalham neste
repositorio. Leia tambem o [README.md](README.md) antes de alterar o fluxo de
treinamento; ele documenta a preparacao do ambiente, os comandos, a
reprodutibilidade e os artefatos produzidos.

## Descricao e objetivo

O CurriculumLearning e um projeto experimental de aprendizado de maquina para
classificacao de pares de sentencas. Ele usa o dataset ASSIN2
(`nilc-nlp/assin2`) para classificar a relacao entre uma premissa e uma
hipotese em duas classes: `NONE` e `ENTAILMENT`.

O objetivo principal e comparar o aprendizado por curriculo com o aprendizado
comum (baseline) e identificar as vantagens e desvantagens de cada abordagem.
No curriculo, exemplos considerados mais simples sao apresentados primeiro e
exemplos progressivamente mais dificeis sao incorporados ao longo das epocas.
As conclusoes devem se basear nos resultados dos experimentos, sem presumir
que uma abordagem seja superior. A configuracao e os resumos de cada execucao
devem permitir entender e reproduzir essas comparacoes.

## Metodos e fluxo experimental

- O modelo e carregado com `AutoModelForSequenceClassification`; o modelo
  inicial e configuravel e, por padrao, e `bert-base-uncased`.
- A fonte de dados e o ASSIN2 carregado pelo pacote `datasets`. O pipeline
  tokeniza premissa e hipotese como um par, trunca sequencias em 256 tokens e
  renomeia `entailment_judgment` para `labels`.
- O baseline treina com a ordem aleatoria convencional do `Trainer`.
- O curriculo calcula um escore de dificuldade para cada exemplo. A heuristica
  inicial ordena os exemplos; em grupos de ate 250 exemplos, a metrica de
  complexidade configurada avalia o texto combinado de premissas e hipoteses.
  As heuristicas implementadas sao `random`, `word_count`, `char_count` e
  `lexical_diversity`; a metrica padrao e `pragmatic_deletion_bzip2`, fornecida
  por `lang-complexity`. A heuristica, a metrica e a direcao do escore sao
  configuraveis.
- Os escores sao ordenados de forma estavel e divididos em niveis balanceados,
  com o nivel 0 representando os exemplos mais faceis. As epocas sao
  distribuidas entre os niveis; cada etapa inclui os exemplos dos niveis ja
  alcancados. O sampler mantem a quantidade de amostras por epoca constante,
  usando amostragem com reposicao enquanto o conjunto visivel for menor que o
  conjunto de treino.
- Validacao e teste reportam acuracia e ROC AUC, alem de acuracia por nivel de
  dificuldade. Os niveis de validacao e teste sao calculados separadamente.
  A selecao do melhor checkpoint usa acuracia de validacao.
- Seeds, revisoes opcionais do modelo e dataset, fingerprints dos splits e
  informacoes do ambiente ajudam a identificar cada experimento. Dificuldades
  calculadas podem ser reutilizadas em `outputs/.cache/difficulty`.

Ao comparar metodos, mantenha iguais a seed, o modelo, as revisoes dos dados,
o orcamento de treino e os demais parametros relevantes; altere apenas o metodo
sob estudo, salvo quando a experiencia exigir outra coisa.

## Arquitetura

- `src/curriculum_learning/__init__.py`: entrada CLI, resolucao da
  configuracao Hydra e carregamento de variaveis de ambiente.
- `src/curriculum_learning/conf/config.yaml`: valores padrao do experimento e
  configuracao do diretorio de execucao Hydra.
- `src/curriculum_learning/config.py`: caminhos do projeto, nomes do projeto
  W&B e resolucao do grupo baseline/curriculo.
- `src/curriculum_learning/train.py`: configuracao, montagem e execucao do
  treinamento, metricas e resumo final.
- `src/curriculum_learning/data.py`: carregamento dos dados, calculo e cache
  dos escores de dificuldade e tokenizacao.
- `src/curriculum_learning/curriculum.py`: particionamento por dificuldade,
  sampler progressivo e integracao com o `Trainer`.
- `src/curriculum_learning/analysis.py`: carregamento de checkpoints,
  predicao e metricas para analise.
- `src/curriculum_learning/gradio_app.py`: interface para experimentar
  modelos treinados.
- `notebooks/`: exploracao e avaliacao interativas.
- `outputs/`: modelos, checkpoints, configuracoes, resumos e logs das
  execucoes. Trate seu conteudo como artefato gerado, nao como codigo-fonte.

## Ambiente, comandos e validacao

- Requer Python 3.13 ou superior e `uv`. Use `uv sync --frozen` para instalar
  as dependencias definidas pelo lockfile.
- Consulte o README para os comandos de treinamento, overrides Hydra,
  autenticacao opcional do W&B e smoke tests. Para somente validar a
  configuracao, use `uv run curriculum-learning --cfg job`; isso nao inicia
  treinamento.
- O treinamento pode baixar modelo e dataset, consumir GPU e criar arquivos
  grandes. Nao inicie uma execucao completa para validar uma alteracao pequena.
  Prefira testes focados ou os smoke tests documentados.
- Nao foram encontrados arquivos de teste Python no repositorio durante a
  preparacao destas instrucoes. Se adicionar testes, mantenha-os focados nas
  mudancas e documente ou use o comando de teste existente.
- O projeto inclui `ruff` e `ty` no grupo de dependencias de desenvolvimento;
  execute verificacoes relevantes quando alterar codigo Python.

## Orientacoes para alteracoes

- Leia os arquivos e a configuracao relacionados antes de editar. Preserve
  alteracoes locais existentes; nao sobrescreva nem reverta trabalho alheio.
- Prefira mudancas pequenas que mantenham o comportamento baseline e o
  comportamento de curriculo coerentes entre si.
- Ao alterar treino, amostragem, dificuldade, dados ou metricas, verifique os
  efeitos em treino, validacao, teste, cache e resumoes do experimento.
- Mantenha configuracao experimental em Hydra e preserve a possibilidade de
  sobrescrever valores pela linha de comando.
- Nao inclua credenciais, tokens ou valores de `.env` em codigo, logs,
  documentacao ou commits. Nao edite modelos, checkpoints, caches ou logs em
  `outputs/` salvo solicitacao explicita.
- Atualize o README quando mudarem requisitos, comandos, configuracoes
  publicas ou artefatos esperados. Mantenha estas instrucoes alinhadas com a
  arquitetura e os metodos reais do codigo.
