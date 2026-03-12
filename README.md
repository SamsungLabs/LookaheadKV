# LookaheadKV: Fast and Accurate KV Cache Eviction by Glimpsing into the Future without Generation
This is official github repository for [LookaheadKV: Fast and Accurate KV Cache Eviction by Glimpsing into the Future without Generation](https://arxiv.org/abs/2603.10899), accepted at ICLR 2026.

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2603.10899-b31b1b.svg)](https://arxiv.org/abs/2603.10899)
[![NeurIPS](https://img.shields.io/badge/ICLR-2026-blue.svg)](https://iclr.cc/)

</div>


## 📢 Overview

<img src="docs/overview.jpg">

We introduce ***LookaheadKV***, a novel method to perform **efficient KV cache eviction** by predicting the attention pattern of the model's future response with parameter-efficient modules—lookahead tokens and lookahead LoRA. 

## ✨ Features
- **Fast and Accurate KV Cache Eviction** for Llama-3, Qwen3, and more.
  - Accuracy: Shows a performance drop less than $0.7$% with $1K$ cache budget (~$81$% compression).
  - High Efficiency: Reduces the eviction cost by up to $14.5$×, leading to significantly faster TTFT.
- **Training**: A minimal training example that can serve as a starting point for customizing LookaheadKV to your own experiments/applications.
  - `scripts/prepare_train_dataset.sh`
  - `scripts/train.sh`
- **Reproduction**: Evaluation scripts of long-context benchmarks including LongBench and RULER.
  - `scripts/eval_longbench_lookaheadkv.sh`
  - `scripts/eval_ruler_lookaheadkv.sh`

## 🚀 Usage
### Setup
We recommend building your environment with Python 3.12 and PyTorch 2.5.1.
```bash
git clone https://github.com/SamsungLabs/LookaheadKV
cd LookaheadKV
pip install -r requirements.txt
```
### Configuration
- Set the following model configurations for LookaheadKV in `config.json` corresponding to the trained lookahead modules:
  - `lookahead_size`: `32` by default
  - `lora`: `["q", "k", "v", "o", "gate", "up", "down"]` by default
  - `lora_rank`: `8` by default


### Training
We provide a minimal training example of LookaheadKV for `Llama` models. Use it as a reference implementation and extend it for your own LookaheadKV experiments.

1. Preparation: Generate model response data for your long SFT dataset. The expected `.jsonl` format is: 
```jsonl
{"text": [{"content": "Long SFT prompt", "role": "user"}, {"role": "assistant", "content": "Model generated response."}]}
```

```bash
bash scripts/prepare_train_dataset.sh
```

2. Run Training
```bash
bash scripts/train.sh
```

### Reproduction
In order to reproduce our results for 1B-scale models (`Llama3.2-1B-Instruct`, `Qwen3-1.7B`), take the following steps:

1. Preparation (RULER only): To synthesize RULER dataset, follow the instructions in the official [RULER](https://github.com/NVIDIA/RULER) repository. Then place the synthesized dataset in the following directory structure:

    <details>
    <summary>RULER</summary>
      <div markdown="1">

      ```
    🗃 data/RULER
    ├── 📁base_llama3 # use_chat_template: False / Same hierarchy for all directories.
        ├── 📁4086
            ├── 📁cwe
                └── validation.jsonl
            ├── 📁fwe
                └── validation.jsonl
            ...
            └── 📁vt
                └── validation.jsonl
        ├── 📁8192
        ├── 📁16384
        └── 📁32768
    ├── 📁base_qwen3
    ├── 📁llama3 # use_chat_template: True
    └── 📁qwen3
      ```

      </div>
</details>


2. Run Evaluation

```bash
bash scripts/eval_longbench_lookaheadkv.sh
bash scripts/eval_ruler_lookaheadkv.sh
```

## 📝 Citation
Use the following to cite our paper:
```bibtex
@inproceedings{ahn2026lookaheadkv,
  title={LookaheadKV: Fast and Accurate KV Cache Eviction by Glimpsing into the Future without Generation},
  author={Ahn, Jinwoo and Seong, Ingyu and Kedia, Akhil and Kim, Junhan and Jang, Hyemi and Lee, Kangwook and Jeon, Yongkweon},
  booktitle={International Conference on Learning Representations},
  year={2026}
}
```

### Acknowledgement
This codebase is built on the top of [KVCache-Factory](https://github.com/Zefan-Cai/KVCache-Factory). We thank the authors for open-sourcing KV Cache Compression framework.

### License
Released under the [MIT License](https://github.com/SamsungLabs/LookaheadKV/blob/main/LICENSE).
