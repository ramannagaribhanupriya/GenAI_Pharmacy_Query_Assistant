
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModel

# Step 1: Extract attention weights
def extract_attention(model_id, sentence):

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModel.from_pretrained(
        model_id,
        output_attentions=True,
        attn_implementation="eager"
    )

    model.eval()

    inputs = tokenizer(sentence, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    attentions = outputs.attentions

    raw_tokens = tokenizer.convert_ids_to_tokens(
        inputs["input_ids"][0]
    )

    clean_tokens = [tok.replace("Ġ", "·") for tok in raw_tokens]

    return attentions, clean_tokens


# Step 2: Input sentence
sentence = "The animal didn't cross the street because it was too tired."

# Step 3: Load BERT and GPT-2
bert_attn, bert_tokens = extract_attention(
    "bert-base-uncased", sentence
)

gpt2_attn, gpt2_tokens = extract_attention(
    "gpt2", sentence
)

print("BERT layers:", len(bert_attn))
print("GPT-2 layers:", len(gpt2_attn))

print("BERT tensor shape:", bert_attn[0].shape)
print("GPT-2 tensor shape:", gpt2_attn[0].shape)


# Step 4: Select layer and attention head
layer_idx = 5
head_idx = 3

bert_matrix = bert_attn[layer_idx][0, head_idx].numpy()
gpt2_matrix = gpt2_attn[layer_idx][0, head_idx].numpy()


# Step 5: Compare BERT and GPT-2
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

sns.heatmap(
    bert_matrix,
    xticklabels=bert_tokens,
    yticklabels=bert_tokens,
    cmap="Blues",
    vmin=0,
    vmax=1,
    ax=axes[0]
)

axes[0].set_title("BERT - Bidirectional Attention")
axes[0].set_xlabel("Key Tokens")
axes[0].set_ylabel("Query Tokens")
axes[0].tick_params(axis="x", rotation=45)


sns.heatmap(
    gpt2_matrix,
    xticklabels=gpt2_tokens,
    yticklabels=gpt2_tokens,
    cmap="Oranges",
    vmin=0,
    vmax=1,
    ax=axes[1]
)

axes[1].set_title("GPT-2 - Causal Attention")
axes[1].set_xlabel("Key Tokens")
axes[1].set_ylabel("Query Tokens")
axes[1].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig("bert_vs_gpt2_attention.png", dpi=300)
plt.show()


# Step 6: Visualize first four BERT attention heads
fig, axes = plt.subplots(2, 2, figsize=(14, 11))

for h in range(4):

    ax = axes[h // 2, h % 2]

    sns.heatmap(
        bert_attn[0][0, h].numpy(),
        xticklabels=bert_tokens,
        yticklabels=bert_tokens,
        cmap="YlGnBu",
        ax=ax
    )

    ax.set_title(f"BERT Layer 1 - Head {h+1}")
    ax.tick_params(axis="x", rotation=45)

plt.tight_layout()

plt.savefig("bert_multihead_grid.png", dpi=300)

plt.show()
