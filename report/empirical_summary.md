# Text-to-SQL unified PEFT (He et al., 2021) and QLoRA ablation results

| Method | He 2021 insertion & target | Trainable params (%) | Backbone storage | Peak VRAM | Best val loss | Exact match (before -> after) | Schema-exec (%) | Token F1 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`prefix_tuning`** | parallel (softmax-gated) @ `attention_kv` | 1,837,312 (0.370%) | 949.3 MB | 6665 MB | 0.0772 | 0.6% -> **68.4%** | **94.6%** | 95.0% |
| **`sequential_adapter`** | sequential (output) @ `ffn` | 2,752,512 (0.554%) | 952.8 MB | 6685 MB | 0.0500 | 47.6% -> **75.4%** | **95.2%** | 96.7% |
| **`parallel_adapter`** | parallel (input) @ `ffn` | 2,752,512 (0.554%) | 952.8 MB | 6685 MB | 0.0427 | 47.6% -> **77.6%** | **95.6%** | 97.0% |
| **`lora`** | parallel @ `q_proj,k_proj,v_proj,o_proj` | 2,703,360 (0.544%) | 952.6 MB | 7089 MB | 0.0447 | 47.6% -> **77.8%** | **95.6%** | 97.2% |
| **`mam_adapter`** | parallel + parallel @ `attention_kv + ffn` | 4,489,472 (0.901%) | 959.4 MB | 6823 MB | 0.0425 | 3.4% -> **77.4%** | **95.8%** | 97.0% |
| **`qlora`** | parallel @ `q_proj,k_proj,v_proj,o_proj` | 2,703,360 (0.544%) | 446.2 MB | 7273 MB | 0.0468 | 31.2% -> **76.6%** | **95.0%** | 97.0% |
| **`qmam`** | parallel + parallel @ `attention_kv + ffn` | 4,489,472 (0.901%) | 453.0 MB | 7014 MB | 0.0452 | 1.8% -> **76.6%** | **95.0%** | 96.6% |
