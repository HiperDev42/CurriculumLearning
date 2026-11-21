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
  inicial e configuravel e, por padrao, e
  `neuralmind/bert-base-portuguese-cased` (BERTimbau base). Execucoes antigas
  em `outputs/` usaram `bert-base-uncased`; nao as compare diretamente com as
  novas.
- A fonte de dados e o ASSIN2 carregado pelo pacote `datasets`. O pipeline
  tokeniza premissa e hipotese como um par, trunca sequencias em 256 tokens e
  renomeia `entailment_judgment` para `labels`.
- O baseline treina com a ordem aleatoria convencional do `Trainer`.
- O curriculo calcula um escore de dificuldade para cada exemplo. A heuristica
  inicial ordena os exemplos; em grupos de ate 250 exemplos, a metrica de
  complexidade configurada avalia o texto combinado de premissas e hipoteses.
  As metricas degradam o texto aleatoriamente com o `random` global: cada
  grupo e pontuado `metric_repeats` vezes (padrao 100) e o escore e a media,
  com o RNG semeado por grupo a partir de `difficulty_seed` (padrao 0, fixo
  entre seeds de treino) e restaurado depois. Com 1 repeticao, as metricas
  `pragmatic_*` eram praticamente ruido. A maioria das metricas se
  correlaciona com o comprimento das frases porque os grupos sao formados
  pela heuristica (veja o README).
  Todos os exemplos de um grupo recebem o mesmo escore, entao o numero de
  escores distintos e o numero de grupos: 26 no treino (6500 exemplos), 10 no
  teste (2448) e apenas 2 na validacao (500). Empates sao desfeitos pela ordem
  original, o que torna os niveis de validacao pouco informativos; leve isso
  em conta ao interpretar `eval_accuracy_level_*`.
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
  dificuldade. Os niveis de validacao e teste sao calculados separadamente,
  tambem no baseline, com a mesma heuristica e metrica configuradas.
  A selecao do melhor checkpoint usa acuracia de validacao.
- Ao fim do treino, `training_summary.json` registra a melhor epoca/step, as
  metricas de validacao desse checkpoint, as metricas de treino e de teste; e
  `test_predictions.csv` guarda, por exemplo de teste, rotulo, predicao,
  probabilidade de `ENTAILMENT` e nivel de dificuldade, permitindo reanalises
  sem retreinar.
- Vies de selecao: o melhor checkpoint e o maximo de varias avaliacoes em 500
  exemplos de validacao, entao sua acuracia de validacao e otimista e nunca e
  resultado. O teste nao participa da selecao. Cada execucao tambem avalia no
  teste o modelo da ultima epoca (`final_test_metrics`, `prediction_final`),
  referencia sem selecao; `curriculum-results` compara metodos pelos dois
  criterios, e conclusoes devem valer em ambos. Nunca use o teste para
  escolher checkpoints ou hiperparametros.
- O orcamento padrao e de 15 epocas (o baseline estabiliza em ~3; cada etapa
  do curriculo recebe ~15/num_levels). Ao final, `load_best_model_at_end`
  restaura o checkpoint de maior acuracia de validacao, que e salvo na raiz da
  pasta da execucao junto com tokenizer e `trainer_state.json`;
  `analysis.load_model` carrega essa pasta. A rotacao de checkpoints
  (`save_total_limit`) nunca remove o melhor checkpoint. Ao concluir com
  sucesso, os `checkpoint-*` (~1,3 GB cada, com estado do otimizador) sao
  apagados, restando ~420 MB por execucao; `keep_checkpoints=true` os mantem.
  Execucoes interrompidas mantem seus checkpoints para `resume=true`.
- `resume=true` com o `name`/`output_dir` de uma execucao interrompida retoma
  do ultimo checkpoint, recusando configuracoes diferentes da original
  (exceto `resume`/`report_wandb`), e continua a mesma run do W&B (id em
  `wandb_run_id.txt`). Sem `resume`, pastas com checkpoints sao recusadas.
- Seeds, revisoes opcionais do modelo e dataset, fingerprints dos splits e
  informacoes do ambiente ajudam a identificar cada experimento. Dificuldades
  calculadas podem ser reutilizadas em `outputs/.cache/difficulty`.

Ao comparar metodos, mantenha iguais a seed, o modelo, as revisoes dos dados,
o orcamento de treino e os demais parametros relevantes; altere apenas o metodo
sob estudo, salvo quando a experiencia exigir outra coisa. Conclusoes devem
usar varias seeds (o README mostra como rodar com `--multirun`); uma unica seed
nao basta para distinguir os metodos. Um curriculo com `heuristic_fn=random`
serve de controle para separar o efeito da ordenacao do efeito do
escalonamento em etapas (amostragem com reposicao nas primeiras etapas).

## Arquitetura

- `src/curriculum_learning/__init__.py`: entrada CLI, resolucao da
  configuracao Hydra e carregamento de variaveis de ambiente.
- `src/curriculum_learning/conf/config.yaml`: valores padrao do experimento e
  configuracao dos diretorios Hydra. Em execucoes simples e em `--multirun`,
  os logs Hydra ficam na mesma pasta do modelo (`outputs/<name>`); o
  `multirun.yaml` de cada sweep fica em `outputs/.multirun/<timestamp>/`. O
  nome padrao e `<grupo>-seed<seed>-<timestamp>`, e um `group` informado
  na linha de comando e respeitado.
- `src/curriculum_learning/config.py`: caminhos do projeto, nomes do projeto
  W&B e `training_group`, que nomeia o metodo (`baseline` ou
  `[anti-]curriculum-<heuristica>-<metrica>-<n>levels`). Esse nome e o grupo
  do W&B e o prefixo de `name`; runs que diferem so pela seed devem cair no
  mesmo grupo, e qualquer parametro variado entre metodos deve entrar no
  nome. O baseline e um grupo unico porque seu treino nao depende das
  configuracoes de dificuldade.
- `src/curriculum_learning/experiment.py`: vazio; reservado.
- `src/curriculum_learning/results.py`: CLI `curriculum-results`, que agrega
  os `training_summary.json` por metodo (media/desvio entre seeds) e compara
  cada variante com o baseline de mesma seed, modelo e epocas; a acuracia por
  nivel do baseline e recalculada nos niveis de teste da variante via
  `test_predictions.csv`.
- `scripts/run_final_experiments.sh`: comparacao final entre metricas de
  complexidade (o foco do projeto; heuristicas so formam os grupos): baseline,
  um curriculo por metrica de `METRICS` (as quatro `*_bzip2`), controle com
  grupos aleatorios e controle so de comprimento
  (`morphology_replacement_none`), mesmas seeds, depois `curriculum-results`.
  `INCLUDE_BASELINE=0`/`INCLUDE_CONTROLS=0` pulam o que ja existe.
- Execucoes com curriculo salvam `train_difficulty.csv` (escore, nivel e
  numero de palavras por exemplo de treino); `test_predictions.csv` inclui
  `word_count`; `curriculum-results` mostra palavras por nivel para medir o
  confundimento com comprimento.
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
- `tests/`: testes unitarios de niveis, sampler, metricas, grupos, retomada,
  carregamento do melhor modelo e agregacao de resultados (sem rede/GPU).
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
  grandes. Uma execucao padrao (15 epocas) leva cerca de 11 minutos numa
  RTX 5060 de 8 GB. Nao inicie uma execucao completa para validar uma
  alteracao pequena. Prefira testes focados ou os smoke tests documentados;
  em smoke tests, aponte `output_dir` para fora de `outputs/` se nao quiser
  gerar artefatos ali (o cache de dificuldade fica em
  `<pai de output_dir>/.cache/difficulty`).
- Testes: `uv run pytest`. Mantenha novos testes focados e sem dependencia de
  rede ou GPU.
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
