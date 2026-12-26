"""Reconstruct the two joint t-SNE inputs for Figure 7 from Single training."""

import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from doscope.data import ROOT, dataset
from doscope.model import DoScope

from .cohorts import workflow
from .fitting import Study


def _equal_scale(blocks, fit):
    scaled = []
    for block in blocks:
        x = block.astype(np.float64)
        z = StandardScaler().fit(x[fit]).transform(x)
        scaled.append(z / np.sqrt(np.mean(np.square(z[fit]).sum(axis=1))))
    return np.hstack(scaled)


@torch.inference_mode()
def _representations():
    _, labels = dataset()
    train = workflow(labels, "Single", "train")
    cal = workflow(labels, "Single", "calibration")
    test = np.concatenate([workflow(labels, k, "test") for k in ("D1", "D2")])
    ids = np.concatenate([train, cal, test])
    study = Study(train)
    fit = np.arange(len(train))
    chars = study.words[ids]
    history = study.history[ids]
    voc = len(study.pre.vocab) + 2
    word = chars.numpy().reshape(len(ids), -1)
    row, col = np.nonzero(word)
    counts = csr_matrix(
        (np.ones(len(row)), (row, word[row, col].astype(np.int32))), shape=(len(ids), voc)
    )
    tfidf = TfidfTransformer(sublinear_tf=True, norm="l2").fit(counts[fit]).transform(counts)
    svd = TruncatedSVD(n_components=64, random_state=42, n_iter=7).fit(tfidf[fit])
    inputs = _equal_scale((svd.transform(tfidf), history.numpy()), fit)
    net = DoScope(voc).eval()
    with np.load(ROOT / "models/single.npz", allow_pickle=False) as w:
        net.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files})
    prompt = torch.cat([net.encode(b.long()) for b in chars.split(128)]).numpy()
    hist = torch.cat([net.history(b) for b in history.split(128)]).numpy()
    learned = _equal_scale((prompt, hist), fit)
    return inputs[-len(test) :], learned[-len(test) :], [labels[i] for i in test]


def project():
    raw, learned, rows = _representations()
    result = []
    for name, x in (("Input", raw), ("DoScope", learned)):
        coords = TSNE(
            n_components=2,
            perplexity=30,
            early_exaggeration=12,
            init="pca",
            learning_rate="auto",
            max_iter=1500,
            random_state=42,
            n_jobs=1,
        ).fit_transform(x)
        for r, (a, b) in zip(rows, coords):
            result.append(
                dict(
                    representation=name,
                    scenario=r["collection_condition"],
                    role=r["request_class"].title(),
                    x=a,
                    y=b,
                )
            )
    return result
