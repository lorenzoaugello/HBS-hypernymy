# Hierarchy Beyond Similarity (HBS)

This repository represents the work behind the paper _Hierarchy Beyond Similarity: A Comparison between Taxonomic and Similarity Representations in Language Models_.
Please note that the paper is not published.

## Environment

Python versions 3.10 or 3.11 are required. The dataset preparation uses [NLTK WordNet](https://www.nltk.org/howto/wordnet.html) and `[wordfreq](https://pypi.org/project/wordfreq/)`; differences in those data/package versions may change the generated dataset. The preparation script writes a manifest with the runtime versions, configuration, aggregate counts, and dataset SHA-256. Retain that manifest with your run outputs.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
# Install a PyTorch build appropriate for your CPU/CUDA setup:
# https://pytorch.org/get-started/locally/
```

The preparation script downloads NLTK's `wordnet` and `omw-1.4` corpora automatically. They can also be installed ahead of time:

```bash
python -m nltk.downloader wordnet omw-1.4
```

The models used in the code have the following Hugging Face IDs: 
- [`gpt2`](https://huggingface.co/openai-community/gpt2)
- [`EleutherAI/pythia-1b`](https://huggingface.co/EleutherAI/pythia-1b)
- [`Qwen/Qwen2.5-1.5B`](https://huggingface.co/Qwen/Qwen2.5-1.5B)
- [`bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased).

The causal interventions use the first three only. On first run, Transformers downloads the weights and tokenizers. GPU execution is strongly recommended for steering and ablation;, while CPU is supported but can take a long time and require substantial memory. Therefore, ensure enough disk space for four checkpoints, cached embeddings, and outputs.

## Prepare the dataset

From the repository root, run:

```bash
python scripts/prepare_dataset.py
```

This writes:

- `work/hbs_dataset.pkl` — `(wdf, pairs, chains)`, consumed by the experiment scripts.
- `work/dataset_build_manifest.json` — configuration, package versions, counts, and SHA-256 for the generated pickle.

As reported in Section 3.1 of the paper, the dataset contains 6,875 words, 477 branches, 1,307 chains, and 15,011 pair rows. The script prints a warning if generated aggregate counts differ. To explicitly rebuild and replace an existing pickle, use `python scripts/prepare_dataset.py --force`.

The source builder seeds its Python and NumPy RNGs and uses a CRC32 branch assignment for the 30/70 dev/test split. For exact row-level reproduction, also record the NLTK WordNet corpus version and the installed `wordfreq` version. `work/` is excluded from Git because it contains generated data and large model caches; commit or distribute the manifest separately if your release process requires it.

It is advised to check the generated dataset before running the experiments:

```bash
python scripts/check_inputs.py
```

## Run the experiments

For clarity and easyness in following, we define five code blocks to run (A-E).

Run all blocks in order, ideally including the final evidence ledger:

```bash
python scripts/run_experiments.py all
```

Run one analysis block:

```bash
python scripts/run_experiments.py A  # direction probe
python scripts/run_experiments.py B  # generality and lexical controls
python scripts/run_experiments.py C  # erasure and subspace decoding (also runs B to select layers)
python scripts/run_experiments.py D  # steering (also runs B to select layers)
python scripts/run_experiments.py E  # ablation (also runs B to select layers)
```

Block C, D, and E rely on the development-selected layers computed in Block B. Running those sections independently therefore reruns B first. The full run shares the Python process and cached representations, so it avoids that repeated work. To create the combined diagnostic plot after a full run:

```bash
python scripts/run_experiments.py all --figures
```

We recommend at least 1,000 bootstrap replicates for final results. Changing this setting changes reported intervals and should be documented. GPU kernels, package versions, checkpoint revisions, and bootstrap resampling can also affect exact numeric output. Record `pip freeze` and the resolved Hugging Face revisions with released results.

## Scripts and outputs

| Path | Purpose |
|---|---|
| `src/hbs_dataset.py` | WordNet dataset configuration and builder transcribed from the original data. |
| `scripts/prepare_dataset.py` | Build `work/hbs_dataset.pkl` and its manifest. |
| `src/hbs_core.py` | Shared experiment imports, data/representation loading, and methods. |
| `scripts/blocks/block_a_direction.py` | Block A: leak-free direction probes and frequency subsets. |
| `scripts/blocks/block_b_generality.py` | Block B: generality prediction and lexical confound controls. |
| `scripts/blocks/block_c_erasure.py` | Block C: INLP erasure curves and subspace decoding. |
| `scripts/blocks/block_d_steering_helpers.py`, `block_d_steering.py` | Block D: steering methods and causal-model run. |
| `scripts/blocks/block_e_ablation.py` | Block E: activation ablation and forced-choice evaluation. |
| `scripts/blocks/finalize_ledger.py` | Write an evidence ledger and print summary. |
| `scripts/blocks/make_figures.py` | Produce a combined diagnostic figure. |

The results for steering and ablation studies are mostly reported in the Appendix of the paper.

CSV outputs are written to `work/followup/`. Embedding caches are written to `work/emb_<model>.npz`. Generated data, cached embeddings, and results are not committed and included in this repository, which from the beginning mimics the experiments explained in the paper. Keep the input row order unchanged: representations are aligned to `wdf.word` by position.

## Data and artifact disclosure

The data builder derives its examples from WordNet noun synsets, filtered by the criteria and settings preserved in `src/hbs_dataset.py`.  
