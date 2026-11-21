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

O projeto do W&B é `curriculum-learning` por padrão; defina
`WANDB_PROJECT_NAME` no `.env` (ou no ambiente) para usar outro, por exemplo
para separar os experimentos finais de execuções antigas.

É possível validar a configuração resolvida sem iniciar treinamento:

```bash
uv run curriculum-learning --cfg job
```

## Executar treinamento

O comando padrão executa o baseline com 15 épocas e envia métricas ao W&B:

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

As opções após o comando são overrides do Hydra. O grupo identifica o método
de treinamento e é usado como grupo no W&B, de modo que execuções que diferem
só pela seed aparecem agrupadas:

| Configuração | Grupo |
| --- | --- |
| `curriculum_learning=false` | `baseline` |
| `curriculum_learning=true` | `curriculum-<heurística>-<métrica>-<n>levels` |
| `curriculum_learning=true higher_is_harder=false` | `anti-curriculum-<heurística>-<métrica>-<n>levels` |

Por exemplo, o currículo padrão fica em
`curriculum-word_count-pragmatic_deletion_bzip2-3levels`. Com
`heuristic_fn=random` não há prefixo `anti-`, porque inverter uma ordem
aleatória continua sendo aleatório. O baseline é um grupo só: seu treino não
depende de heurística, métrica nem número de níveis, que definem apenas seus
níveis de avaliação. `name` e `output_dir` acompanham o grupo; `group`, `name`
e `output_dir` podem ser sobrescritos explicitamente. Use a mesma seed e orçamento de treinamento
ao comparar métodos, por exemplo `seed=42 num_train_epochs=15`.

O treinamento grava modelos, checkpoints e resultados em `outputs/`, em uma
pasta separada por execução (`<grupo>-seed<seed>-<timestamp>`). Cada execução
inclui `training_config.json`, `training_summary.json` (melhor época,
métricas de validação do melhor checkpoint, métricas de treino e de teste,
revisões e ambiente), `test_predictions.csv` (rótulo, predição,
probabilidade de `ENTAILMENT` e nível de dificuldade por exemplo de teste) e
os logs do Hydra (`.hydra/` e `curriculum_learning.log`); as avaliações por
época ficam em `trainer_state.json`, nos logs do Trainer e no W&B, se
habilitado. O app Gradio e o notebook `notebooks/evaluate.ipynb` usam esse
mesmo diretório.

### Melhor modelo

Ao fim do treino (15 épocas por padrão), os pesos do checkpoint com maior
acurácia de validação são restaurados e salvos na própria pasta da execução
(`config.json`, `model.safetensors` e tokenizer), que continua válida depois
que o programa termina, mesmo se a pasta for movida:

```python
from pathlib import Path
from curriculum_learning.analysis import load_model

model, tokenizer, device = load_model(Path("outputs/<nome-da-execução>"))
```

Também funciona com `AutoModelForSequenceClassification.from_pretrained`
apontando para a pasta. Se a execução for interrompida, `load_model` usa o
melhor checkpoint registrado pelo Trainer (`checkpoint-*`), que nunca é
removido pela rotação de checkpoints. Ao concluir, os checkpoints são apagados
(veja Custo e armazenamento).

### Retomar uma execução interrompida

Passe o nome da execução, as mesmas opções e `resume=true`; o treino continua do
último checkpoint (fim da última época concluída), na mesma run do W&B:

```bash
uv run curriculum-learning name=<nome-da-execução> resume=true <mesmas-opções>
```

Se alguma configuração diferir da original (exceto `report_wandb`), a execução
é recusada. Sem `resume=true`, uma pasta que já tem checkpoints também é
recusada, para não sobrescrever um experimento.

Para confirmar que o PyTorch consegue usar a GPU:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

## Experimentos com várias seeds

Uma única seed não basta para comparar os métodos. Use o modo `--multirun` do
Hydra para varrer seeds e condições; os jobs rodam em sequência, cada um em sua
própria pasta em `outputs/`, e o registro do sweep fica em
`outputs/.multirun/<timestamp>/multirun.yaml`. Rode um sweep de seeds por
método; cruzar todas as opções num só sweep repetiria o baseline para cada
heurística:

```bash
uv run curriculum-learning --multirun seed=1,2,3,4,5 curriculum_learning=false
```

```bash
uv run curriculum-learning --multirun seed=1,2,3,4,5 curriculum_learning=true
```

Controles úteis, com as mesmas seeds: currículo com ordem aleatória
(`curriculum_learning=true heuristic_fn=random`), que isola o efeito do
escalonamento em etapas, e anticurrículo
(`curriculum_learning=true higher_is_harder=false`). Cada execução de 15 épocas
leva cerca de 11 minutos numa RTX 5060 de 8 GB.

#### Por que 15 épocas

Num baseline com BERTimbau (seed 42), a acurácia de validação chegou a ~0,95 na
segunda época e oscilou entre 0,946 e 0,960 nas seguintes, enquanto a loss de
validação subiu a partir da primeira época (sobreajuste). O baseline precisa,
portanto, de cerca de 3 épocas. No currículo, a última etapa é a única que vê
todo o treino e recebe cerca de `num_train_epochs / num_levels` épocas: com 15,
são 5 épocas por etapa com 3 níveis, 3 com 5 níveis e 7/8 com 2 níveis. Para
mais de 5 níveis, aumente as épocas (por exemplo, 30) e use o mesmo valor no
baseline; o currículo exige `num_train_epochs >= num_levels`.

O script abaixo compara métricas de complexidade (seeds 1 a 5, 3 níveis, 15
épocas; 35 execuções, cerca de 6,5 horas) e mostra a tabela de resultados ao
final:

| Método | Grupo | Papel |
| --- | --- | --- |
| Baseline | `baseline` | Referência sem currículo |
| Currículo por métrica | `curriculum-word_count-<métrica>-3levels` | Uma por métrica de `METRICS`: `morphology_deletion_bzip2`, `syntactic_deletion_bzip2`, `pragmatic_deletion_bzip2`, `morphology_replacement_bzip2` |
| Controle: grupos aleatórios | `curriculum-random-pragmatic_deletion_bzip2-3levels` | Mesmas etapas, grupos sorteados: isola o efeito de treinar em etapas |
| Controle: só comprimento | `curriculum-word_count-morphology_replacement_none-3levels` | Sem compressão, ordena praticamente por comprimento (frases longas primeiro): mostra se uma métrica faz mais que ordenar por tamanho |

```bash
scripts/run_final_experiments.sh
```

Overrides extras são repassados a todas as execuções. `SEEDS` e `METRICS`
mudam as seeds e as métricas; `INCLUDE_BASELINE=0` e `INCLUDE_CONTROLS=0`
pulam o baseline e os controles, por exemplo para acrescentar métricas ou
números de níveis sem retreinar o que já existe:

```bash
INCLUDE_BASELINE=0 INCLUDE_CONTROLS=0 METRICS=morphology_deletion_gzip scripts/run_final_experiments.sh
```

```bash
INCLUDE_BASELINE=0 scripts/run_final_experiments.sh num_levels=2,5
```

### Resultados

`curriculum-results` reúne as execuções concluídas em `outputs/`: uma linha por
execução, média e desvio por método e uma comparação pareada por seed com o
baseline (diferença média, vitórias/derrotas, teste t pareado e Wilcoxon). Cada
variante de currículo é pareada com o baseline de mesma seed, modelo e número
de épocas; a acurácia por nível do baseline é recalculada sobre os níveis de
teste da própria variante (cruzando os `test_predictions.csv` por
`sentence_pair_id`), então um baseline por seed serve para todos os números
de níveis e métricas.

A tabela "Mean words per difficulty level" mostra o comprimento médio das
frases (premissa + hipótese) em cada nível do currículo de treino
(`train_difficulty.csv`, salvo nas execuções com currículo) e do teste
(coluna `word_count` de `test_predictions.csv`), para avaliar quanto de cada
currículo é só uma ordenação por comprimento.

#### Viés de seleção do checkpoint

O melhor checkpoint é escolhido pela acurácia de validação, entre uma avaliação
por época, em apenas 500 exemplos. A acurácia de validação desse checkpoint é,
portanto, otimista (é o máximo de várias medidas ruidosas) e não deve ser usada
como resultado. O teste nunca participa da escolha, então a acurácia de teste do
melhor checkpoint é uma estimativa sem viés do procedimento "treinar e escolher
pela validação", mas a escolha em si ainda acrescenta ruído e pode favorecer um
método por acaso. Por isso cada execução também avalia no teste o modelo da
última época, que não envolve escolha nenhuma (`final_test_metrics` no resumo,
`prediction_final` em `test_predictions.csv` e `final_test/*` no W&B). O
`curriculum-results` mostra a comparação com o baseline pelos dois critérios
(colunas sem prefixo e com prefixo `final_`); uma conclusão só é robusta se
valer em ambos. Use as métricas de teste nas conclusões; a de
validação é a usada para escolher o checkpoint e por isso é otimista.

```bash
uv run curriculum-results --model neuralmind/bert-base-portuguese-cased --save outputs/results
```

## Testes

```bash
uv run pytest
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
antecipada, para manter a mesma curva de avaliação entre métodos. Durante o
treino, no máximo dois checkpoints (`save_total_limit=2`) ficam em disco: o
melhor e o mais recente. Cada um tem cerca de 1,3 GB, porque inclui o estado do
otimizador necessário para retomar. Quando a execução termina, os checkpoints
são apagados e restam o melhor modelo, o tokenizer e `trainer_state.json` (com
as métricas de todas as avaliações): cerca de 420 MB por execução, contra
~3 GB durante o treino. Use `keep_checkpoints=true` para mantê-los; com os
checkpoints apagados, uma execução concluída não pode ser retomada.

Os escores de dificuldade (do treino, no currículo; da validação e do teste,
em todas as execuções) são armazenados em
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

### Métricas de complexidade

`complexity_metric` aceita as 12 métricas do `lang-complexity`, combinações de
`morphology_deletion`, `syntactic_deletion`, `pragmatic_deletion` ou
`morphology_replacement` com `_gzip`, `_bzip2` ou `_none` (sem compressão, útil
como controle). Todas degradam o texto de forma aleatória (apagam 10% dos
caracteres, palavras ou linhas, ou recodificam as palavras) e comparam os
tamanhos comprimidos do original e do degradado. Por isso cada grupo é pontuado
`metric_repeats` vezes (padrão 100) e o escore é a média, com o gerador global
semeado por grupo a partir de `difficulty_seed` (padrão 0, igual para todas as
seeds de treino, que assim usam o mesmo currículo). O cálculo não depende do
que rodou antes nem altera o estado aleatório do treino, e o cache inclui os
dois parâmetros.

No treino do ASSIN2 (agrupamento por `word_count`, 3 níveis), com 100
repetições, trocar `difficulty_seed` mantém 79–100% dos exemplos no mesmo nível
para todas as métricas; com uma única repetição, as métricas `pragmatic_*` e
`syntactic_deletion_none` ficavam próximas do acaso (28–64%). Como os grupos
são formados pela heurística, a maioria das métricas se correlaciona com o
comprimento das frases (Spearman entre escore e comprimento médio do grupo de
−0,99 a +0,91); as menos dependentes do comprimento são
`morphology_deletion_bzip2` (−0,22) e `pragmatic_deletion_bzip2` (+0,37).
As métricas morfológicas tratam frases longas como fáceis, e as sintáticas,
como difíceis.

A métrica de complexidade é calculada por grupos de até 250 exemplos, e todos
os exemplos de um grupo recebem o mesmo escore. A validação (500 exemplos) tem,
portanto, só dois escores distintos, e seus níveis são definidos em boa parte
pela ordem original dos exemplos; o teste (2448 exemplos) tem dez. Prefira os
níveis do teste (e `test_predictions.csv`) para análises por dificuldade.
