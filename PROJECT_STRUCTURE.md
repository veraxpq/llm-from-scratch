# Project structure

The project is organized into **core / data / training / scripts** layers for easier maintenance and extension. **Function and class implementations are unchanged**; only module layout and imports were reorganized.

## Directory layout

```
pq/
├── core/                      # Shared core: model, tokenizer, generation
│   ├── __init__.py
│   ├── tokenizer.py           # text_to_token_ids, token_ids_to_text
│   ├── generate.py            # generate_text_simple
│   ├── gpt_download.py        # download_and_load_gpt2
│   ├── load_gpt.py            # GPTModel, load_weights_into_gpt, generate, model_configs, GPT_CONFIG_124M
│   └── components/           # GPT submodules
│       ├── GELU.py
│       ├── LayerNorm.py
│       ├── MultiHeadAttention.py
│       ├── FeedForward.py
│       └── TransformerBlock.py
│
├── data/                      # Data loading and datasets
│   ├── __init__.py
│   ├── instruction.py        # download_and_load_file, format_input, split_instruction_data, InstructionDataset
│   ├── instruction_collate.py # custom_collate_fn, etc.
│   └── spam.py                # download_and_unzip_spam_data, prepare_spam_csvs, SpamDataset, create_balanced_dataset, random_split
│
├── training/                  # Training and evaluation
│   ├── __init__.py
│   ├── loss_lm.py             # LM: calc_loss_*, evaluate_model, train_model_simple, generate_and_print_sample
│   ├── loss_clf.py            # Classification: calc_loss_*, calc_accuracy_loader, train_classifier_simple, classify_review
│   └── plot_utils.py          # plot_losses, plot_values
│
├── scripts/                   # Executable entry points
│   ├── instruction_finetune.py   # Instruction tuning: data → DataLoader → train → plot → test samples
│   ├── instruction_generate.py   # Generate responses on test set and save JSON
│   └── classification_finetune.py # Classification tuning: CSV → DataLoader → train → plot → save model
│
├── instruction_fine_tuning/   # Instruction data and compatibility entries
│   ├── download_data.py       # Compatibility: calls scripts.instruction_finetune.main
│   ├── generate_test_response.py
│   └── instruction-data.json  # Data file (created when run)
│
├── classification_fine_tuning/# Classification data and compatibility entries
│   ├── load_csv_data.py       # Compatibility: calls scripts.classification_finetune.main
│   ├── download_dataset.py    # Original download script (optional to keep)
│   ├── load_data_into_csv.py  # Original CSV prep script (optional to keep)
│   ├── text_generation.py     # Moved to core/generate.py; keep for compatibility if needed
│   └── train.csv / validation.csv / test.csv  # Created when run
│
├── gpt2_sample/               # Original GPT code kept; new logic uses core/
├── gpt2/                      # Model weights dir (created after download)
├── tokenization.py            # Standalone script, unchanged
├── self-attention*.py
└── simple_self_attention.py
```

## How to run

**Recommended**: run from project root `pq`:

```bash
cd /path/to/pq

# Instruction fine-tuning (download data, train, plot, test samples)
python scripts/instruction_finetune.py

# Generate responses on test set and save JSON
python scripts/instruction_generate.py

# Classification fine-tuning (prepare CSV, train, plot, save model)
python scripts/classification_finetune.py
```

## Design notes

- **core**: Shared model, tokenizer, generation, and download for all tasks; avoids cross-references between `gpt2_sample` and `classification_fine_tuning`.
- **data**: Split by task (instruction / spam); datasets and collate are separate for easier addition of new tasks.
- **training**: Split by task for loss/training/plotting (LM vs classification) for clearer logic.
- **scripts**: One entry script per workflow; data paths are derived from project root `_ROOT` for portability.
