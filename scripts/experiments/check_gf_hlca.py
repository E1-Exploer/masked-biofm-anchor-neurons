import json, pickle
import anndata as ad
import numpy as np

cfg = json.load(open("/cloud/cloud-ssd1/geneformer/weights/config.json"))
print("[GF_CFG]", cfg.get("num_hidden_layers"), cfg.get("hidden_size"), cfg.get("intermediate_size"), cfg.get("vocab_size"))

tok = pickle.load(open("/cloud/cloud-ssd1/geneformer/weights/token_dictionary_gc104M.pkl", "rb"))
med = pickle.load(open("/cloud/cloud-ssd1/geneformer/weights/gene_median_dictionary_gc104M.pkl", "rb"))
print("[TOK]", len(tok), "med:", len(med), "CLS:", tok.get("<cls>"), "EOS:", tok.get("<eos>"), "PAD:", tok.get("<pad>"))

a = ad.read_h5ad("/dev/shm/hlca_full.h5ad", backed="r")
sub_x = a.X[:5].toarray()
print("[X]", a.X.shape, a.X.dtype, "min/max/int:", float(sub_x.min()), float(sub_x.max()), bool(np.allclose(sub_x, np.round(sub_x))))
print("[RAW]", a.raw is not None, "layers:", list(a.layers.keys()))
if a.raw is not None:
    sub_r = a.raw.X[:5].toarray()
    print("[RAW.X]", a.raw.X.shape, a.raw.X.dtype, "min/max/int:", float(sub_r.min()), float(sub_r.max()), bool(np.allclose(sub_r, np.round(sub_r))))
    overlap = len(set(a.raw.var.index) & set(tok.keys()))
    print("[OVERLAP raw.var & tok]", overlap)
else:
    overlap = len(set(a.var.index) & set(tok.keys()))
    print("[OVERLAP var & tok]", overlap)
