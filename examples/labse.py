"""Local LaBSE retrieval probe on held-out translation pairs. No external requests."""
import argparse
import hashlib
import json
from pathlib import Path


def prepare(corpus, tokenizer_path, output):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    groups = set()
    rows = []
    with corpus.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            group = row["group"]
            texts = row["texts"]
            source = row["original"]
            if group in groups or not group.startswith("tatoeba/") or len(texts) != 2 or source not in texts:
                continue
            target, = texts.keys() - {source}
            pair = [tokenizer.encode(texts[k]).ids for k in (source, target)]
            if min(map(len, pair)) < 5 or max(map(len, pair)) > 48:
                continue
            groups.add(group)
            rows.append([hashlib.sha256(group.encode()).hexdigest(), *pair])
            if len(rows) == 192:
                break
    if len(rows) != 192:
        raise ValueError("Need 192 distinct development groups")
    with output.open("x") as stream:
        json.dump(sorted(rows), stream)


def load(checkpoint, data, device):
    from safetensors.torch import load_file
    projection = load_file(checkpoint.path.with_name("labse-2_Dense-model.safetensors"), device=str(device))
    # Keep the large vocabulary on the host. Only transfer the selected embedding rows.
    weights = {key: checkpoint.tensor(key).to(device) for key in checkpoint.shapes
               if key != "embeddings.word_embeddings.weight"}
    weights["embeddings.word_embeddings.weight"] = checkpoint.tensor("embeddings.word_embeddings.weight")
    return weights, projection, json.loads(data.read_bytes()), device


def parameters(model):
    return model[0]


def score(model, seed):
    import torch
    from torch.nn import functional as F

    weights, projection, rows, device = model
    panel = rows[seed * 16:(seed + 1) * 16]
    if len(panel) != 16:
        raise ValueError("LaBSE example uses panel IDs 0 through 11")
    seq = [ids for _, a, b in panel for ids in (a, b)]
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in seq], batch_first=True)
    batch, width = ids.shape
    visible = ids.ne(0).to(device)[:, None, None, :]

    def linear(h, name):
        return F.linear(h, weights[name + ".weight"], weights[name + ".bias"])

    def norm(h, name):
        return F.layer_norm(h, (768,), weights[name + ".weight"], weights[name + ".bias"], eps=1e-12)

    x = weights["embeddings.word_embeddings.weight"][ids].to(device)
    x = x + weights["embeddings.token_type_embeddings.weight"][0] + weights["embeddings.position_embeddings.weight"][:width]
    x = norm(x, "embeddings.LayerNorm")
    for i in range(12):
        layer = f"encoder.layer.{i}."
        q, k, v = [linear(x, layer + "attention.self." + key).view(batch, width, 12, 64).transpose(1, 2)
                   for key in ("query", "key", "value")]
        logits = (q @ k.transpose(-1, -2)) * 0.125
        ctx = (logits.masked_fill(~visible, -torch.inf).softmax(-1) @ v).transpose(1, 2).reshape(batch, width, 768)
        x = norm(x + linear(ctx, layer + "attention.output.dense"), layer + "attention.output.LayerNorm")
        y = F.gelu(linear(x, layer + "intermediate.dense"))
        x = norm(x + linear(y, layer + "output.dense"), layer + "output.LayerNorm")
    embeddings = F.normalize(torch.tanh(F.linear(x[:, 0], projection["linear.weight"], projection["linear.bias"])))
    similarity = embeddings[::2] @ embeddings[1::2].T
    matched = similarity.diagonal()
    other = similarity.masked_fill(torch.eye(len(panel), dtype=torch.bool, device=device), -torch.inf).max(1).values
    margin = matched - other
    return {"items": {row[0]: value for row, value in zip(panel, margin.tolist(), strict=True)},
            "metrics": {"top1": float((margin > 0).float().mean()), "matched": float(matched.mean())}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare 12 LaBSE retrieval panels from local translation pairs.")
    parser.add_argument("--corpus", type=Path, required=True, help="JSONL translation pairs")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Local LaBSE tokenizer JSON")
    parser.add_argument("output", type=Path, help="New panel file")
    args = parser.parse_args()
    prepare(args.corpus, args.tokenizer, args.output)
