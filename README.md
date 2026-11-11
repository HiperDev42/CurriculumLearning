# Curriculum Learning

## Preparar o ambiente

O projeto requer Python 3.13 ou superior e `uv`. Na raiz do repositório, instale
as dependências travadas:

```bash
uv sync --frozen
```

O primeiro treinamento baixa o modelo e o dataset do Hugging Face. Para enviar
execuções ao W&B, autentique-se uma vez:

```bash
uv run wandb login
```

É possível validar a configuração resolvida sem iniciar treinamento:

```bash
uv run curriculum-learning --cfg job
```

## Executar treinamento

O comando padrão executa o baseline com 50 épocas e envia métricas ao W&B:

```bash
uv run curriculum-learning
```

Para executar o baseline sem W&B:

```bash
uv run curriculum-learning report_wandb=false
```

Para executar o método de currículo, mantendo os demais parâmetros:

```bash
uv run curriculum-learning curriculum_learning=true
```

Para um teste curto do pipeline (uma época para baseline, sem W&B):

```bash
uv run curriculum-learning \
  name=smoke-baseline \
  num_train_epochs=1 \
  report_wandb=false \
  full_determinism=false
```

Currículo exige pelo menos uma época por nível. Para testar com três níveis:

```bash
uv run curriculum-learning \
  name=smoke-curriculum \
  curriculum_learning=true \
  num_levels=3 \
  num_train_epochs=3 \
  report_wandb=false \
  full_determinism=false
```

As opções após o comando são overrides do Hydra. O grupo é definido
automaticamente como `baseline` ou `curriculum` conforme
`curriculum_learning`; `name` e `output_dir` acompanham esse grupo, salvo se
forem explicitamente sobrescritos. Use a mesma seed e orçamento de treinamento
ao comparar métodos, por exemplo `seed=42 num_train_epochs=50`.

O treinamento grava modelos, checkpoints e resultados em `outputs/`, em uma
pasta separada por execução. Cada execução inclui `training_config.json`,
`training_summary.json` e os logs do Hydra (`.hydra/` e `curriculum_learning.log`); as avaliações por época ficam nos logs do Trainer e no
W&B, se habilitado. O app Gradio e o notebook `notebooks/evaluate.ipynb` usam
esse mesmo diretório.

Para confirmar que o PyTorch consegue usar a GPU:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

## Reprodutibilidade

O treinamento fixa as seeds do Transformers para inicialização, treinamento e
embaralhamento, e ativa operações determinísticas por padrão. Isso pode reduzir
o desempenho ou não ser suportado por algumas operações/hardwares; nesses casos,
use `full_determinism=false` e mantenha a seed registrada.

Para repetir um experimento usando referências imutáveis do Hugging Face,
informe os commits do modelo e do dataset:

```bash
uv run curriculum-learning \
  seed=42 \
  model_revision=<commit-do-modelo> \
  dataset_revision=<commit-do-dataset>
```

As revisões são opcionais; quando omitidas, o Hugging Face usa a revisão padrão
do repositório, que pode mudar. O resumo registra a revisão resolvida do modelo
e o fingerprint de cada split carregado para ajudar a identificar os dados.

## Custo e armazenamento

Os experimentos continuam avaliando e salvando ao fim de cada época, sem parada
antecipada, para manter a mesma curva de avaliação entre métodos. O número de
checkpoints mantidos é limitado a dois; as métricas de todas as avaliações
permanecem nos logs do Trainer, e o melhor modelo é preservado para avaliação.

Em experimentos com currículo, os escores de dificuldade são armazenados em
`outputs/.cache/difficulty` e reutilizados entre execuções quando dataset,
heurística, métrica e parâmetros correspondem. Para a heurística aleatória, a
seed também faz parte da chave do cache.

Durante o treinamento, as avaliações incluem acurácia geral e acurácia em cada
nível de dificuldade da validação (`eval_accuracy_level_0`, etc.). Os níveis são
quantis ordenados do escore calculado pela heurística e métrica configuradas,
com a mesma regra de particionamento usada pelo sampler de currículo. A
avaliação final do teste também registra acurácia por nível (`test_accuracy_level_0`,
etc.); seus níveis são calculados separadamente, sem reutilizar os grupos da
validação.
