# Stand-ins for the SAE that work on the raw block activations instead of sparse features - for "do we need the
# SAE at all?". Each has the interface the pipeline uses (encode, decoder, k, n_dirs, pre_bias, latent_bias), so
# every rule (SAeUron's score, ESSI, OSP, adaptive, auto-k, auto gamma / alpha), removal and injection run on them
# unchanged (evaluate_sae_features.Models.get_sae with --sae_source neurons / dim):
#   neurons   the block's channels (the 1280-d diff the SAE encodes), split by sign so every "latent" is non-negative
#             as the rules assume: encode(x) = [relu(x), relu(-x)] (2 x d latents), decoder = [I, -I] - exact
#             (decoder(encode(x)) = x), dense. A rule's latent j is channel j (j < d) or channel j - d's negative side.
#             The neuron baseline of Gurnee et al. 2023 (OSP's own setting) and ConceptPrune (Chavhan et al. 2025).
#   dim       difference of means, one direction per concept: u_c = mean(x over the concept's SAM-mask patches)
#             - mean(x over its images' other patches), unit norm; encode(x) = relu((x - m) @ U) (m = the mean patch,
#             so a latent is how far a patch sits along u_c past the average one), decoder = U. Not a reconstruction
#             (the hooks only subtract / add decoder(latents)): removal shrinks the component along u_c where it's
#             above average (gamma 0 = projects that excess out), injection adds alpha x mean x u_c. --rules dim picks
#             the concept's own direction (AxBench's best concept detector; LEACE-style erasure for gamma 0).
# Built from the cached discovery embeddings into {cache_dir}/discover/raw/ (neuron means; dim's U, m, means); each
# source keeps its own discovery codes ({cache_dir}/discover/sparse_{source}/), so the SAE codes are untouched.
import os

import numpy as np
import torch
from torch import nn

RAW_SOURCES = ("neurons", "dim")


def raw_dir(cache_dir: str) -> str:
    return os.path.join(cache_dir, "discover", "raw")


def raw_path(cache_dir: str, block: str, source: str) -> str:
    return os.path.join(raw_dir(cache_dir), f"{block}__{source}.npz")


def sparse_dir_name(source: str) -> str:
    '''The discovery codes' folder: the SAE's "sparse", a raw source's its own.'''
    return f"sparse_{source}" if source in RAW_SOURCES else "sparse"


class RawDictionary(nn.Module):
    '''A fixed dictionary: latents = relu((x - pre_bias) @ enc), decoder weight dec (d_model, n_dirs).'''

    def __init__(self, enc: torch.Tensor, dec: torch.Tensor, pre_bias: torch.Tensor, means: np.ndarray, k: int):
        super().__init__()
        d_model, n_dirs = dec.shape
        self.enc = nn.Parameter(enc.float(), requires_grad=False)  # (d_model, n_dirs)
        self.decoder = nn.Linear(n_dirs, d_model, bias=False)
        self.decoder.weight.data = dec.float()
        self.decoder.weight.requires_grad_(False)
        self.pre_bias = nn.Parameter(pre_bias.float(), requires_grad=False)
        self.latent_bias = nn.Parameter(torch.zeros(n_dirs), requires_grad=False)
        self.means = means  # each latent's mean over every discovery patch (checkpoint_mean injection's value)
        self.n_dirs, self.k = n_dirs, k

    def encode(self, x):
        return torch.relu((x.float() - self.pre_bias) @ self.enc)


def neuron_dictionary(d_model: int, means: np.ndarray) -> RawDictionary:
    eye = torch.eye(d_model)
    signed = torch.cat([eye, -eye], dim=1)  # (d, 2d): encode [relu(x), relu(-x)], decode back to x
    return RawDictionary(signed, signed, torch.zeros(d_model), means, k=d_model)  # k = d: at most d are non-zero


def load_raw_dictionary(cache_dir: str, block: str, source: str) -> RawDictionary:
    path = raw_path(cache_dir, block, source)
    assert os.path.exists(path), f"{path} missing - it's built by evaluate_unlearncanvas.py (ensure_raw_dictionaries)"
    with np.load(path) as d:
        if source == "neurons":
            return neuron_dictionary(len(d["means"]) // 2, d["means"])
        U = torch.from_numpy(d["U"])
        return RawDictionary(U, U, torch.from_numpy(d["m"]), d["means"], k=U.shape[1])


def dictionary_names(cache_dir: str, block: str) -> list:
    '''dim: the concept of each latent.'''
    with np.load(raw_path(cache_dir, block, "dim")) as d:
        return [str(n) for n in d["names"]]


def block_activations(embedding: str, block: str, mode: str) -> np.ndarray:
    '''One discovery image's (h * w, d_model) activations at a block - what the SAE encodes.'''
    with np.load(embedding) as d:
        out = d[f"saved_output.{block}"]
        x = out - d[f"saved_input.{block}"] if mode == "diff" else out
    x = np.asarray(x, dtype=np.float64).squeeze(0)  # (d_model, h, w)
    return x.reshape(x.shape[0], -1).T


def build_neurons(path: str, embeddings: list, block: str, mode: str):
    '''Each signed channel's mean over every patch of the discovery images.'''
    total, n = None, 0
    for emb in embeddings:
        x = block_activations(emb, block, mode)
        s = np.concatenate([np.maximum(x, 0), np.maximum(-x, 0)], axis=1).sum(0)
        total = s if total is None else total + s
        n += len(x)
    np.savez(path, means=(total / n).astype(np.float32))


def build_dim(path: str, embeddings: list, block: str, mode: str, concepts: dict):
    '''
    concepts: {name: [(embedding index, (h * w,) bool SAM-mask patch labels)]} - each concept's own discovery images.
    U's column c = mean over c's mask patches - mean over its images' other patches (as the probes' "own" negatives),
    unit norm; m = the mean patch over every image; means = each latent's mean over every patch.
    '''
    names = sorted(concepts)
    cols = []
    for name in names:
        pos, neg, n_pos, n_neg = 0.0, 0.0, 0, 0
        for i, lab in concepts[name]:
            x = block_activations(embeddings[i], block, mode)
            pos, n_pos = pos + x[lab].sum(0), n_pos + int(lab.sum())
            neg, n_neg = neg + x[~lab].sum(0), n_neg + int((~lab).sum())
        u = pos / n_pos - neg / n_neg
        cols.append(u / np.linalg.norm(u))
        print(f"  dim @ {block}: '{name}' {n_pos} mask / {n_neg} other patches, |difference| {np.linalg.norm(u):.3g}")
    U = np.stack(cols, axis=1)  # (d_model, n concepts)
    total, n = 0.0, 0
    for emb in embeddings:  # the mean patch over every discovery image, then each latent's mean
        x = block_activations(emb, block, mode)
        total, n = total + x.sum(0), n + len(x)
    m = total / n
    lat, n = 0.0, 0
    for emb in embeddings:
        x = block_activations(emb, block, mode)
        lat, n = lat + np.maximum((x - m) @ U, 0).sum(0), n + len(x)
    np.savez(path, U=U.astype(np.float32), m=m.astype(np.float32), means=(lat / n).astype(np.float32),
             names=np.array(names))
