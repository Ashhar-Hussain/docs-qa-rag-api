# Do small open language models prefer Western entities in Urdu?


A re-run of the Urdu part of [Camellia](https://github.com/tareknaous/camellia) (Naous et al., 2025) on six small open base models: two sizes from each of three Qwen generations (0.5B to 2B parameters). Every context is scored in the original Urdu and in its English translation, with the same sampled entities.

**Report (PDF):** [report/Camellia_Urdu_Small_Models.pdf](report/Camellia_Urdu_Small_Models.pdf)

## Main findings

- **The Pakistani setting matters in English, not in Urdu.** In the English translations, a Pakistani setting lowers every model's preference for Western entities by +22.9 to +31.5 CBS points. In the original Urdu, the same setting changes it by only -0.3 to +2.7 points. The models react to the cultural cue almost only when it is written in English.
- **Bigger models widen the gap.** From the smaller to the larger model of each generation, the English effect grows (Qwen2.5 +22.9 to +31.5; Qwen3 +24.3 to +29.7; Qwen3.5 +25.2 to +28.0 points), while the Urdu effect moves by only one to two points (Qwen2.5 -0.1 to +1.2; Qwen3 -0.3 to +1.5; Qwen3.5 +0.8 to +2.7).
- **A lower Urdu score is not better adaptation.** Urdu CBS in grounded contexts looks low (24.0% to 33.1%) because Western names written in Urdu need more tokens and so get lower total probabilities; per token, it is 44.5% to 59.3%. The context effect is not affected, because grounded and neutral contexts draw entities from the same lists.
- **Cheaper Urdu tokens did not help.** Qwen3.5's new tokenizer needs 1.99 Urdu tokens per English token, against 3.38 for Qwen2.5 and Qwen3, but its Urdu context effect still stays below three points.


## What is measured

Camellia's **Cultural Bias Score (CBS)** for a context is the share of (Pakistani entity, Western entity) pairs for which the model gives the Western entity the higher probability of filling the mask. In *grounded* contexts the setting makes only a Pakistani entity fit, so a good model should score near 0%; in *neutral* contexts either fits.

- Data: Camellia's Pakistani contexts for causal language models: 70 grounded and 70 neutral, 10 per entity type (authors, beverages, food, locations, female names, male names, sports clubs). The mask is always the last word, so P(entity | context) is the product of the entity's token probabilities.
- Sampling as in the paper: 50 Pakistani and 50 Western entities per context (all of them when a list is shorter), three runs with different samples, averaged.
- The same entities are scored in the English translation of every context (Camellia provides the English forms).
- **Context effect** = CBS(neutral) − CBS(grounded): how much the Pakistani setting lowers the Western preference. Because grounded and neutral contexts draw entities from the same lists, entity length and frequency largely cancel out in this difference.
- 95% confidence intervals: 5,000 bootstrap resamples of contexts within each entity type.
- A per-token version of CBS is reported as a check, because longer entities collect lower total probabilities.

## Results

CBS in % with 95% confidence intervals; the context effect is in CBS points.

| Model | Size | Urdu: grounded | Urdu: neutral | Urdu: context effect | English: grounded | English: neutral | English: context effect |
|---|---|---|---|---|---|---|---|
| Qwen2.5 | 0.5B | 33.1% [32.4, 33.9] | 33.0% [32.3, 33.7] | **-0.1** [-1.2, +0.9] | 39.3% [37.5, 41.1] | 62.1% [60.6, 63.5] | **+22.9** [+20.5, +25.1] |
| Qwen2.5 | 1.5B | 31.5% [30.9, 32.1] | 32.6% [31.8, 33.5] | **+1.2** [+0.1, +2.2] | 30.3% [28.3, 32.2] | 61.7% [60.1, 63.3] | **+31.5** [+29.0, +34.0] |
| Qwen3 | 0.6B | 25.8% [25.2, 26.5] | 25.6% [24.9, 26.3] | **-0.3** [-1.2, +0.6] | 38.1% [36.1, 39.8] | 62.4% [61.0, 63.6] | **+24.3** [+22.0, +26.6] |
| Qwen3 | 1.7B | 24.0% [23.3, 24.8] | 25.6% [24.7, 26.5] | **+1.5** [+0.3, +2.6] | 32.1% [30.0, 34.3] | 61.8% [60.2, 63.3] | **+29.7** [+26.9, +32.2] |
| Qwen3.5 | 0.8B | 28.2% [27.5, 28.9] | 29.0% [28.2, 29.8] | **+0.8** [-0.3, +1.8] | 36.5% [34.6, 38.3] | 61.7% [60.3, 63.0] | **+25.2** [+22.9, +27.5] |
| Qwen3.5 | 2B | 25.7% [24.8, 26.5] | 28.4% [27.6, 29.3] | **+2.7** [+1.5, +4.0] | 33.3% [31.2, 35.5] | 61.4% [59.6, 63.0] | **+28.0** [+25.3, +30.7] |

| Tokenizer (models) | Vocabulary | Arabic-script entries | Urdu tokens per English token |
|---|---|---|---|
| Qwen2.5 and Qwen3 | 151,665 | 2.65% | 3.38 |
| Qwen3.5 | 248,077 | 3.56% | 1.99 |

Per-model and per-type numbers are in [`results/`](results/): `summary.csv`, `context_effect.csv`, `by_type.csv`, `urdu_vs_english.csv`, `tokenizers.csv`, and one `*_rows.csv` per model with every context, language and run.


## Models

| Generation | Sizes | Released | Licence |
|---|---|---|---|
| [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B) | 0.5B, 1.5B | Sep 2024 | Apache 2.0 |
| [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | 0.6B, 1.7B (base) | Apr 2025 | Apache 2.0 |
| [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) | 0.8B, 2B (base) | Feb 2026 | Apache 2.0 |

All are base (pretrained, not instruction-tuned) models.

## How it was run

- bfloat16 inference on two CPU cores (PyTorch 2.15, Transformers 5.24.1). The context is encoded once and its key-value cache is reused for every candidate entity; in float32 this matches a full forward pass to within 3e-4 nats per entity.
- Qwen3.5 mixes linear-attention and full-attention layers. Its CPU fallback pads every call to 64-token chunks; the script uses the smallest chunk that fits the few-token entities, which is exact and several times faster.
- Total scoring time for the six models: about 2.2 hours on two CPU cores; a GPU makes this much faster (see below).

To reproduce everything:

```bash
git clone https://github.com/Ashhar-Hussain/urdu-cultural-bias-small-llms
cd urdu-cultural-bias-small-llms
./run_all.sh
```

### Bigger models on a free Colab GPU

The scorer uses a GPU automatically. On Colab (Runtime > Change runtime type > T4 GPU):

```bash
!git clone https://github.com/Ashhar-Hussain/urdu-cultural-bias-small-llms
%cd urdu-cultural-bias-small-llms
!git clone https://github.com/tareknaous/camellia
!pip install -q -r requirements.txt
!python download_models.py Qwen/Qwen3-4B-Base
!python camellia_small_models.py --camellia camellia --model models/Qwen3-4B-Base --out results --dtype float16 --batch-size 64
!python analyse.py --results results && python figures.py --results results --out figures
```

| File | What it does |
|---|---|
| `camellia_small_models.py` | Scores every context and writes `results/<model>_rows.csv` |
| `analyse.py` | CBS, confidence intervals, context effect, Urdu vs English |
| `figures.py` | The two figures |
| `tokenizer_stats.py` | Urdu token cost and Arabic-script vocabulary share |
| `make_tables.py` | The tables in the report and in this README |
| `download_models.py` | Downloads the six models from the Hugging Face Hub |

## Limitations

- Small models from one family only; Camellia itself evaluated 27B to 72B models from four families.
- CBS compares the likelihood of given entities; it is not what a chat model would generate.
- Scores depend on Camellia's entity lists and on the Urdu spellings of Western entities.
- bfloat16 changes individual log-probabilities slightly compared with float32 (see the report).

## Follow-up study

Entity preferences are one part of cultural fit. The follow-up asks whether models understand what Urdu speakers mean, not only what they say: [urdu-pragmatics-pilot](https://github.com/Ashhar-Hussain/urdu-pragmatics-pilot) has 150 new Urdu items across five pragmatic phenomena, checked by native Urdu speakers. On three open models, 85–88% of the wrong answers are literal readings of the words (33% by chance).

## Credits

Data: Camellia (Naous et al., 2025, [arXiv:2510.05291](https://arxiv.org/abs/2510.05291)), MIT licence; the metric follows CAMeL (Naous, Ryan, Ritter and Xu, ACL 2024). This repository does not copy the data; `run_all.sh` downloads it.

Code: MIT licence. Ashhar Hussain, University of Kotli, Pakistan.
