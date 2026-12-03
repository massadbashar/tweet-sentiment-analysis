# Architecture and evaluation

| Module | Responsibility |
| --- | --- |
| `tweet_sentiment.__main__` | Command-line argument validation for input acquisition, GPU preflight, training, and prediction |
| `assets.py` | Checksum-verified Twitter GloVe download |
| `data.py` | CSV schema validation, tweet tokenization, label mapping, deduplication, splitting, and vocabulary |
| `model.py` | Streamed GloVe loading, minibatch padding, and sequence classification |
| `runtime.py` | CUDA computation and deterministic execution settings |
| `training.py` | Optimization, validation checkpoint selection, and final holdout evaluation |
| `reports.py` | Metrics and headless plots |
| `checkpoint.py`, `inference.py` | Versioned checkpoint loading and batched prediction |

## Data flow and leakage controls

1. Decode HTML entities, normalize Unicode and case, and standardize handles and URLs. Keep contractions, punctuation, emoticons, and emoji as tokens. Apply the same tokenization and default 64-token limit in training and inference.
2. Group rows by normalized, truncated token sequence. Drop empty rows and any group with conflicting target labels. Collapse repeated rows with the same label. Remove normalized overlaps from the supplied training file and reserve a stratified 15% of the remaining training examples for validation, using seed 42 by default. The cleaned supplied test file serves as the final holdout.
3. Build the token index from the training split. Stream the 50D GloVe file into a compact embedding matrix for that vocabulary. Unknown tokens and training tokens without a pretrained vector use the mean of the matched vectors. Padding has its own zero vector.
4. Dynamically right-pad each batch and run a single-layer, 50-unit tanh RNN over the word vectors. The classifier projects a summary of the recurrent states to three raw logits. Final-state pooling uses the last valid step. Mean pooling averages all valid steps, so tokens throughout a tweet contribute directly to the classifier. The embeddings remain frozen as in the original project. The nonlinear Elman recurrence replaces the original unconstrained linear recurrence, and the batched operator removes the Python loop over words.
5. Train with Adam and inverse-frequency class weights calculated on training labels. Class weighting retains the original intent of balancing label influence while shuffling through each training example per epoch. Clip the gradient norm at 5. Use unweighted cross-entropy for both reported loss curves so they are comparable.
6. Select the checkpoint by validation macro F1, retain the earliest epoch on ties, and stop after five consecutive non-improving epochs by default. Evaluate the selected checkpoint on every test example once. Report macro F1, accuracy, weighted F1, balanced accuracy, and class-wise precision, recall, and F1. The majority reference predicts the most frequent training label on the same holdout.

## Reproducibility

The run records seed and hyperparameters, SHA-256 digests for inputs and ordered split membership, the PyTorch and CUDA versions, and GPU computation checks. The split and minibatch shuffle have explicit seeds, and training enables deterministic PyTorch algorithms. Use the dependency lock and the same hardware and runtime for exact comparisons. Different GPU architectures or runtime versions can change floating-point results.

The training command writes the complete artifact set after evaluation. Checkpoints store versioned tensor weights, the pooling method, and plain metadata. Inference uses PyTorch's restricted `weights_only` path and also supports the original final-state checkpoints.

## Evaluation scope

The label distribution is specific to the supplied corpus. The split prevents exact normalized duplicates across partitions. It does not group by author, timestamp, or near-duplicate similarity. The overlap between the public GloVe pretraining corpus and the held-out tweets is unknown. Confidence scores have not been calibrated.
