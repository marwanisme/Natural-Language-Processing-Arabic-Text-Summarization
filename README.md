# Arabic Summarization — environment setup

End-to-end runnable notebook for Seq2Seq Arabic summarization on the AraSum
corpus: three from-scratch LSTM baselines + an AraBART fine-tune.

- **Notebook:** [`model2.ipynb`](model2.ipynb) (74 cells, 17 sections)
- **Required input:** `AraSum-main/AbsArSumCorpus_DW_article tab lead.csv`
  (tab-separated, two columns: `article`, `summary` — already in this repo).

## What you need

| | RTX 5080 path (recommended) | Apple-silicon path |
|---|---|---|
| OS | Linux or Windows 11 | macOS 13+ |
| GPU | RTX 5080 (16 GB, Blackwell `sm_120`) | M1/M2/M3/M4 with MPS |
| CUDA driver | 555+ (CUDA 12.8 toolkit) | n/a |
| Python | 3.10 – 3.12 | 3.10 – 3.12 |
| Disk | ~15 GB free (CSV + splits + 4 checkpoints) | same |
| Estimated full retrain | **~4–7 h** | ~24–30 h |

## 1 — Get the project onto the GPU machine

```bash
# from this directory on your laptop:
rsync -av --exclude='model2_artifacts/checkpoints' \
          --exclude='model2_artifacts/outputs' \
          --exclude='model2_artifacts/checkpoints_50k' \
          --exclude='model2_artifacts/outputs_50k' \
          "./" user@rtx-box:~/arasum/
```

Keep `AraSum-main/` and `model2_artifacts/splits/` — the splits are reusable
across machines. Skip the checkpoint dirs; they'll be rebuilt by the run.

## 2 — Create the env

### RTX 5080 (Linux/Windows, CUDA)

```bash
# Conda
conda create -n arasum python=3.11 -y
conda activate arasum

# PyTorch (Blackwell needs sm_120 → cu128 wheels)
pip install --index-url https://download.pytorch.org/whl/cu128 \
            torch torchvision torchaudio

# Everything else
pip install \
    transformers>=4.45 \
    sentencepiece>=0.2 \
    scikit-learn>=1.4 \
    pandas>=2.2 \
    numpy>=1.26 \
    matplotlib>=3.8 \
    tqdm>=4.66 \
    rouge-score>=0.1.2 \
    sacrebleu>=2.4 \
    jiwer>=3.0 \
    accelerate>=0.30 \
    ipykernel \
    jupyterlab
```

Verify CUDA is live:

```bash
python -c "import torch; \
print('CUDA:', torch.cuda.is_available(), \
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
# Expect: CUDA: True NVIDIA GeForce RTX 5080
```

If `torch.cuda.is_available()` is `False` on a fresh Blackwell card, you're
on an older PyTorch wheel — reinstall with `--index-url
https://download.pytorch.org/whl/nightly/cu128` (nightly has the broadest
`sm_120` coverage).

### Apple-silicon (MPS, for short-run validation)

```bash
conda create -n arasum python=3.11 -y
conda activate arasum
pip install torch torchvision torchaudio          # MPS-enabled by default on macOS
pip install transformers>=4.45 sentencepiece scikit-learn pandas numpy \
            matplotlib tqdm rouge-score sacrebleu jiwer accelerate \
            ipykernel jupyterlab
```

Verify MPS:

```bash
python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
```

## 3 — Run the notebook

```bash
cd ~/arasum
jupyter lab model2.ipynb
```

In the first cell (`## 1. Setup and configuration`), set:

```python
RETRAIN = True
```

Then **Run All Cells**. The notebook auto-selects the best device
(`CUDA → MPS → CPU`) — no other changes needed.

### What gets produced

After a full run with `RETRAIN=True`:

```
model2_artifacts/
├── splits/                              # cleaned train/val/test CSVs (cached)
├── tokenizer/sp_bpe_50k.model           # 50k SentencePiece BPE
├── checkpoints_50k/
│   ├── main/{best.pt, epoch_N.pt, history.json}
│   ├── no_attn/{best.pt, ...}
│   ├── unidir/{best.pt, ...}
│   └── arabart/{best/, history.json}    # HF save_pretrained format
└── outputs_50k/
    ├── main/{test_metrics.json, test_predictions.json}
    ├── no_attn/{test_metrics.json, ...}
    ├── unidir/{test_metrics.json, ...}
    └── arabart/{test_metrics.json, ...}
```

A second run with `RETRAIN=False` loads everything from cache and just
regenerates plots — handy for editing the notebook narrative without paying
the training cost.

## 4 — Memory / batch-size tuning

The defaults (batch 24, max_src 400, max_tgt 64) sit at roughly:

| variant | params | peak VRAM @ batch 24 |
|---|---|---|
| `main`     | 94 M  | ~7 GB |
| `no_attn`  | 67 M  | ~5 GB |
| `unidir`   | 80 M  | ~6 GB |
| `arabart`  | 139 M | ~9 GB |

On a 16 GB RTX 5080 you have headroom. To go faster:

- **Bigger batch:** raise `BATCH_SIZE` to 32 or 48 in §1 setup cell.
- **Mixed precision** (~30% faster): wrap the training forward+backward in
  `torch.amp.autocast('cuda', dtype=torch.bfloat16)` and use
  `torch.amp.GradScaler('cuda')` for the LSTM models. AraBART benefits the
  same way.

To go smaller (e.g. a 12 GB card): drop `BATCH_SIZE` to 16 and `MAX_SRC` to
320 — both controllable in the §1 cell. The notebook is designed so every
hyperparameter lives in one place.

## 5 — Reproducibility notes

- `SEED = 42` is set for `random`, `numpy`, `torch` (CPU + CUDA + MPS).
- The 80/10/10 split is deterministic for a given seed; splits are cached
  under `model2_artifacts/splits/` and re-used across machines.
- The summary-longer-than-article filter is applied **at load time**, not
  at cache-write time, so it always takes effect regardless of cache state.
- AraBART uses the **same hyperparameters as the LSTM baselines** by design
  (epochs, batch size, learning rate, label smoothing, beam settings) — this
  is an apples-to-apples comparison, not an AraBART tuning run. If `LR=1e-3`
  diverges (it's high for a pretrained transformer), flip
  `USE_TRANSFORMER_LR = True` in §13.0 to switch to `3e-5`.

## 6 — Troubleshooting

| Symptom | Fix |
|---|---|
| `torch.cuda.is_available()` returns `False` on RTX 5080 | Wrong wheel. Reinstall PyTorch with `--index-url https://download.pytorch.org/whl/cu128` (or `nightly/cu128`). |
| `RuntimeError: CUDA error: no kernel image is available for execution on the device` | Same — Blackwell `sm_120` not in your wheel. Use cu128 wheels. |
| `OSError: Can't load tokenizer for 'moussaKam/AraBART'` | First run needs internet (downloads ~500 MB). Subsequent runs use HuggingFace cache. |
| OOM at start of epoch 1 | Lower `BATCH_SIZE` or `MAX_SRC`. |
| `ModuleNotFoundError: jiwer` (or `sacrebleu`, `rouge_score`) | `pip install -r requirements.txt` — or just re-run the pip line in §2. |
| Notebook hangs at "Training SentencePiece BPE..." | Expected — takes 10–15 minutes for 50k vocab on the full corpus. |
