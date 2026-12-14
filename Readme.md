# TPT

A small GPT-style language model trained from scratch, and a mixture-of-experts version of it, compared on the same data. 

for more in-depth reading of my code go to the TPT.ipynb file under LLMs repository 

## What is in here

- `model.py`: the transformer and the MoE layer
- `train.py`: training loop with checkpoint and resume
- `data.py`:streams FineWeb-Edu and Wikipedia and mixes them 65/35
- `evaluate.py`:text generation (temperature, top-k, top-p and repetition penalty). Validation loss, perplexity and bits per byte are not implemented yet
- `config.py`: empty for now

## Data and tokenizer

Text comes from FineWeb-Edu (65%) and Wikipedia (35%). The tokenizer is byte-level BPE with a vocabulary of 16,384 was trained on the full data stream rather than the training split only. Bytes per token on the validation set has not been measured yet.

cool things i learnt that saved me a lot because it cut memory and compute usage by a large margin was to always train with torch.bfloat16


## Models

| | Dense | MoE |
|---|---|---|
| Layers / heads / width | 8 / 8 / 1024 | 8 / 8 / 768|
| Experts | none | 4, top-2 |


## Training

Both runs used the same data order, token budget, context length (512), learning rate(constant, no warmup or decay), seed and GPU.

| | Dense | MoE |
|---|---|---|
| Tokens seen | 2B | 2B |
| Peak learning rate | 3e-4 | 3e-4 |
| GPU hours (A100) | 3hrs | 5hrs |
| Peak memory | 65 GB | 73 GB |

## Results

These numbers are provisional. The validation split was drawn from the same shuffled stream as the training data, so it is not truly held out, and the code that computed them is not in this repo yet.

| | Loss (nats) | Perplexity |
|---|---|---|
| Dense | 3.4 |30| 
| MoE | 3.2 | 24 |

Perplexity is exp(loss).

For the dense Layer I aimed to increase the emb_dim to allow the model to capture more semantic relationships between words but in the end the MoE model was just better and the reason is it had more neural layer, because for the dense layer the emb_dim took a large chunk of the model's total parameters and I really wanted the models total parameter to hover around a hundred million because of compute. I further realised that increasing the embedding dim is less important than increasing the feed forward layer. I also noticed faster inference speed for the MoE although I used a 2 layer MLP for the routing network.

![loss curves]: not added yet



## Samples

Prompt: "Paris is the capital and most populous city of"

> Dense: Paris is the capital and most populous city of the state.
        The city is located at , with a population density of . The town has an average elevation of . The population density includes the following towns:
        - Kinx Falls, Shanghai
        - Wujiang Yi (Singinglong)
        - Tongyang (Tongyang)
        The capital is Guangzhou and Shengao Jhua. There are four major cities in China and a total of  is the city's capital, Chennai (Linglong) and Kunbu (Kand 

> MOE: Paris is the capital and most populous city of the U.S., but it’s also a major      commercial center in southern Washington, where it is the largest and biggest shopping district in the country.
The Miami Heights neighborhood (named after Hilary Clinton) has been one of the world’s richest cities for over two decades since its founding. Today, it’s a popular spot to visit and watch television shows as well as movie clips by many people throughout the United States.
There are more than 750 square miles in Washington in the U.S., according to the Miami Heights International 


Temperature 0.8, top-k 40.

## Limits

The models are small and trained on 2B tokens, so the text is often wrong or repetitive. 



## References

GPT-2 (Radford et al.), Switch Transformer (Fedus et al.), Mixtral (Jiang et al.)
