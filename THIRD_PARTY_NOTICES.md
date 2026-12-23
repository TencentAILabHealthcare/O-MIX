# Third-Party Notices and Component Provenance

O-MIX is licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)).
To comply with upstream attribution and license-retention requirements, this document
explicitly delineates which source files are adapted from third-party open-source
projects versus newly developed for O-MIX, and reproduces the full copyright and
license notices of all incorporated upstream software.

---

## 1. File-Level Provenance Summary

### A. Adapted from `scGPT` (MIT License)
Source: [https://github.com/bowang-lab/scGPT](https://github.com/bowang-lab/scGPT)
Reference: Cui, H. et al. scGPT: toward building a foundation model for single-cell multi-omics using generative AI. *Nature Methods* **21**, 1470–1480 (2024).

- `code/omix/model/model_uni.py` — Adapted from scGPT's encoder scaffold (`GeneEncoder`, value encoders, expression decoders, CLS pooling), modified in O-MIX to replace quadratic Transformer blocks with Performer linear attention for bulk omics.
- `code/omix/model/model_multi.py` — Extended from the scGPT encoder scaffold to support multi-omics Stage II integration, frozen unimodal backbones, and adapter layers.
- `code/omix/tokenizer/gene_tokenizer.py` — Adapted from `scgpt/tokenizer/gene_tokenizer.py` (`GeneVocab`, `tokenize_and_pad_batch`, `random_mask_value`).
- `code/omix/preprocess_bulk.py` & `code/omix/preprocess_rppa.py` — Adapted from `scgpt/preprocess.py` (`Preprocessor`, ordinal expression binning); `preprocess_rppa.py` is modified for finite-value binning of dual-centered proteomic matrices so unmeasured `NaN` entries are excluded rather than conflated with low expression.
- `code/omix/data_collator.py`, `code/omix/data_sampler.py`, `code/omix/loss.py`, `code/omix/model/grad_reverse.py`, `code/omix/utils/util.py` — Adapted from corresponding scGPT utilities and extended for O-MIX multi-omics training.
- `code/omix/model/dsbn.py` — Adapted via scGPT from `wgchang/DSBN` (MIT License; [https://github.com/wgchang/DSBN](https://github.com/wgchang/DSBN)).

### B. Adapted from `performer-pytorch` (MIT License)
Source: [https://github.com/lucidrains/performer-pytorch](https://github.com/lucidrains/performer-pytorch)
Reference: Choromanski, K. et al. Rethinking attention with performers. *ICLR* (2021).

- `code/omix/model/performer_pytorch.py`, `code/omix/model/reversible.py` — Adapted from `performer-pytorch` linear-attention (`FastAttention`, `Performer`) and reversible residual layers.
- `code/omix/performer_pytorch/performer_pytorch.py`, `code/omix/performer_pytorch/reversible.py` — Retained linear-attention and reversible modules used by O-MIX encoders.
- `code/omix/performer_pytorch/reversible_adapter.py` — Modified from `reversible.py` to insert parameter-efficient modality adapter hooks for Stage II multimodal pretraining.

### C. Adapted from `FastMoE` (Apache License 2.0)
Source: [https://github.com/laekov/fastmoe](https://github.com/laekov/fastmoe)
Reference: He, J. et al. FastMoE: a fast mixture-of-expert training system. *arXiv:2103.13262* (2021).

- `code/omix/model/moe_module.py` — Extends FastMoE (`FMoE`, `NoisyGate`) with `FixedFMoE`, `FMoETransformerMLP`, and `AddtionalNoisyGate` for multimodal mixture-of-experts routing in `OmniFusionBlock`.

### D. Original O-MIX Components (Apache License 2.0)
The following modules and workflows are newly developed for O-MIX:

- `code/omix/model/omni_fusion.py` — `OmniFusionBlock`, learnable missing-modality embedding pool (`ModalityTokenEncoder`), `MultiModalAdaLN`, `ModalityAdapter`, and momentum-queue contrastive alignment (`MultiModalSimCLR`).
- `code/omix/trainer_omix_o.py`, `code/omix/trainer_omix_t.py`, `code/pretrain/*` — Two-stage pretraining framework combining Stage I unimodal masked reconstruction with Stage II incomplete-pairing multimodal alignment (contrastive + cross-modal masked reconstruction).
- `code/data_preprocess/*` — Bulk RNA-seq TPM conversion, methylation probe-to-gene aggregation, dual-stage proteomic normalization, metadata flattening, and LLM-based biomedical narrative synthesis.
- `code/finetune/*` — Downstream fine-tuning and evaluation pipelines for pan-cancer classification, survival prognosis, and CCLE drug-response prediction.
- `code/clustering/*`, `code/crossmodal_retrieval/*`, `code/biomarker_analysis/*` — Pan-cancer clustering, zero-shot text-to-omics retrieval/classification, OMIM–GSVA biological concordance, and gradient-based biomarker attribution.
- `code/treatment_exploration/*` — Neoadjuvant breast cancer (TransNEO) *in silico* treatment-response exploration and gene attribution.
- `code/rag_summary/*` — PubMed dense retrieval, cross-encoder reranking, and retrieval-augmented clinical summary generation.

---

## 2. Retained Third-Party License Texts

### scGPT (MIT License)

```text
MIT License

Copyright (c) 2023 Bo Wang Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### performer-pytorch (MIT License)

```text
MIT License

Copyright (c) 2020 Phil Wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### DSBN (MIT License)

```text
MIT License

Copyright (c) 2019 Woong-Gi Chang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### FastMoE (Apache License 2.0)

```text
Copyright 2021-2023 FastMoE Authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
