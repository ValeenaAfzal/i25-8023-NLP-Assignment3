# i25-8023 NLP Assignment 3: Encoder, Retrieval and Decoder on Amazon Reviews

Repository: https://github.com/ValeenaAfzal/i25-8023-NLP-Assignment3

DS 5007 Natural Language Processing, Assignment 3 (section DS-A). A three-stage pipeline on Amazon reviews:

* **Part A**: encoder-only Transformer trained on two tasks at once: 3-class sentiment (1-2 stars negative, 3 neutral,
  4-5 positive) and product category (beauty / cell phones / sports). It also outputs a 128-d review vector.
* **Part B**: retrieval over the saved training-set vectors (cosine similarity, configurable top-k).
* **Part C**: decoder-only Transformer that writes a 1-2 sentence explanation from the review, the predicted
  sentiment, the predicted category and the top-k retrieved reviews, plus an ablation without retrieval.

Both Transformers are written from scratch in PyTorch. No pretrained models are used, and neither is
`nn.Transformer`, `nn.MultiheadAttention` or `nn.TransformerEncoder`.

## Layout

```
i25-8023_Assignment3_DS-A/
|-- i25-8023-NLP-Assignment3.ipynb   notebook, every cell executed (Parts A-C + pipeline demo)
|-- report.pdf                       report
|-- data/
|   |-- amazon_subset.csv            the 36,000 sampled reviews with their train/val/test split
|   `-- Dataset/                     raw *.json.gz files (git-ignored, see below)
|-- models/
|   |-- encoder.pt                   Part A encoder (state dict + config)
|   |-- decoder_rag.pt              Part C decoder trained with retrieved context
|   |-- decoder_norag.pt            Part C baseline decoder without retrieval
|   `-- vocab.json                   vocabulary (index -> token), built on the training split
`-- results/
    |-- train_embeddings.npy         encoder vectors of the 25,200 training reviews (retrieval index)
    |-- val_embeddings.npy, test_embeddings.npy
    |-- train_index.csv              row i of train_embeddings.npy <-> row i of this file
    |-- encoder_tuning_log.csv, decoder_tuning_log.csv
    |-- encoder_history.csv, decoder_rag_history.csv, decoder_norag_history.csv
    |-- encoder_metrics.json, summary_metrics.json
    |-- retrieval_quality.csv, retrieval_examples.csv
    |-- rag_ablation.csv, generated_explanations.csv, generated_examples_top10.csv
    |-- cue_lexicon.json             opinion words used for the reference explanations
    `-- figures/                     every plot of the notebook as PNG
```

## Running

```bash
pip install torch numpy pandas scipy scikit-learn matplotlib jupyter
jupyter nbconvert --to notebook --execute --inplace i25-8023-NLP-Assignment3.ipynb --ExecutePreprocessor.timeout=-1
```

Run it from the repository folder. `data/amazon_subset.csv` is already in the repo, so the raw files are only needed
to rebuild the subset from scratch. In that case put `beauty.json.gz`, `cellphones.json.gz` and `sports.json.gz`
(5-core files from https://nijianmo.github.io/amazon/index.html) in `data/Dataset/` and delete the csv.

Everything runs on CPU. A full run on my laptop (8 CPU threads) took 3 h 45 min: about an hour each for the encoder and decoder searches
and 1.5 hours for the two final decoders.
Setting the environment variable `A3_QUICK=1` runs every stage on a small slice in a few minutes (only for checking
that the code runs, the numbers are meaningless).
