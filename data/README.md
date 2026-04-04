# Sample Data Snapshot

This repository intentionally excludes the full MindCube dataset and generated artifacts. The files committed under `data/` are lightweight samples with only the first few examples from each generated file so the notebook structure is inspectable on GitHub and small smoke tests are possible.

Included here:
- `data/raw/`: sample raw dataset rows
- `data/scaffold/all/`: sample scaffolded rows
- `data/prompts/general/`: sample prompt variants
- `data/prompts/subsets/deepseek_phase1/`: sample DeepSeek phase-1 subsets
- `data/prompts/training/deepseek_vl2/`: sample DeepSeek SFT-format exports
- `data/other_all_image/`: only the sample images referenced by the rows above

For full reproduction, download the complete dataset and regenerate the full prompt/scaffold outputs locally.
