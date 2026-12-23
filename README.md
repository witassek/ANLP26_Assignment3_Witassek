# ANLP Assignment 3

**Author:** Yvo Witassek  
**Task:** Character-level language modelling and text generation with an LSTM.

## Requirements

- Python and PyTorch for training, evaluation, text generation and probing
- Unidecode for converting the input texts to ASCII
- Matplotlib for the training loss and probing figures
- tqdm for the training progress bars

Install the dependencies in the Python environment used to run the project:

```bash
python -m pip install torch Unidecode matplotlib tqdm
```

## Project Files

| Path | Purpose                                                                                                                                                                          |
| --- |----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `assignment3.py` | Selects the configurations required by the command-line options and loads the training and test data                                                                             |
| `utils.py` | Loads and encodes the texts, prepares input and target sequences for both training procedures and updates the shared csv files                                                   |
| `model/model.py` | Defines the character embeddings, optional feature inputs, recurrent layers and linear decoder, initializes the hidden and cell states and provides both forward implementations |
| `model/backward.py` | Computes gradients through the decoder, recurrent layers and embedding matrix for manual backpropagation                                                                         |
| `language_model.py` | Trains and restores models, runs the selected evaluations, plots training losses and generates text at different temperatures                                                    |
| `evaluation.py` | Computes bits per character for the original and extended test sets in a single forward pass                                                                                     |
| `extensions.py` | Builds the character feature configurations, extracts the representations for both probing tasks, fits the linear probes and plots their scores                                  |
| `data/dickens_train.txt` | Training corpus shared by all configurations                                                                                                                                     |
| `data/dickens_test.txt` | Original test corpus, corresponding to the first 5,476 characters of the extended test corpus                                                                                    |
| `data/dickens_test_large.txt` | Extended test corpus, used for evaluation, text generation and probing                                                                                                           |

## Execution

Run the following commands from the project directory containing `assignment3.py`, `data/` and `model/`. The scripts create `results/` for the tables and figures and `checkpoints/` for the training states. Both test sets are obtained from `dickens_test_large.txt` to avoid loading overlapping data separately.

### Complete Run

Run all assignment and extension procedures with a single command:

```bash
python assignment3.py --default_train --custom_train --plot_loss --diff_temp --full_train --feature_eng --probing
```

The script combines the configurations required by all selected procedures before training. Each of the 12 configurations is trained once, with the resulting models reused for evaluation, text generation and probing and the recorded losses retained for visualization. The complete run produces four csv files and two figures.
### Assignment Runs

Train the default configuration A5 for 3,000 updates and save its training state in `checkpoints/`:

```bash
python assignment3.py --default_train
```

Train A1–A8 and record their minimum training losses and BPC on both test sets in `results/configurations.csv`:

```bash
python assignment3.py --custom_train
```

Compare the mean training losses of A7, A5 and A8 at learning rates of 0.00125, 0.005 and 0.02. Save the mean loss over successive intervals of ten updates in `results/training_loss.csv` and the corresponding curves in `results/training_loss.png`:

```bash
python assignment3.py --plot_loss
```

Generate six 200-character continuations with A5 at temperatures of 0.2, 0.5, 0.8, 1.0, 1.2 and 1.5, using the same ten-character priming string sampled from the original test set. Save the priming string and continuations in `results/temperature.csv`:

```bash
python assignment3.py --diff_temp
```
### Extension Runs

Train A6 on randomly sampled sections and A9 on three complete passes through the training corpus. Record their minimum training losses and BPC on both test sets in `results/configurations.csv` and their 200-character continuations at temperature 0.8 in `results/temperature.csv`. Include `--diff_temp` to generate the corresponding A5 sample:

```bash
python assignment3.py --full_train
```

Train and evaluate the reference configuration A5 (F0 in the report) and the three alternative character representations F1–F3. Record their minimum training losses and BPC on both test sets in `results/configurations.csv`:

```bash
python assignment3.py --feature_eng
```

Reconstruct word boundaries and within-word positions from current character identities and the final-layer hidden states of A5 before and after training. Fit both linear probes on the first 80% of the extended test text following the original test set and evaluate them on the remaining 20%. Save the reconstruction scores in `results/probing.csv` and the corresponding figure in `results/probing.png`:

```bash
python assignment3.py --probing
```

### Resuming Training and Reusing Models

The script maintains one checkpoint per configuration in `checkpoints/`, replacing it every 500 parameter updates and upon completion of training.
Append `--resume` to any training command to restore available checkpoints. Interrupted runs therefore can continue from the last saved update, restoring the model parameters, optimizer state, recorded losses and training sequence order. Completed models are reused directly, while configurations without a matching checkpoint must be again trained from scratch.

For example, regenerate both figures and their corresponding csv files using the available checkpoints.

```bash
python assignment3.py --plot_loss --probing --resume
```

Without `--resume`, all selected configurations are trained from their initial parameters, replacing any existing checkpoints.

## Output Files

| File | Configurations | Contents |
| --- | --- | --- |
| `results/configurations.csv` | A1–A9, F1–F3 | Model and training parameters, minimum training loss in nats per character and BPC on both test sets |
| `results/training_loss.csv` | A7, A5, A8 | Number of completed updates, learning rate and mean training loss in nats per character over the preceding ten updates |
| `results/training_loss.png` | A7, A5, A8 | Training loss curves for all three learning rates |
| `results/temperature.csv` | A5, A6, A9 | Configuration identifier, sampling temperature, priming string and generated continuation |
| `results/probing.csv` | A5 | Representation, reconstruction task, character distance, balanced accuracy and coefficient of determination (R²) |
| `results/probing.png` | A5 | Word boundary and within-word position reconstruction scores for all three representations |

Rerunning individual procedures updates the corresponding observations in the shared csv files while retaining unaffected entries. The training loss csv and both figures are replaced whenever their respective procedures are executed.

## Model Configurations

### Assignment Runs

All eight configurations share an input and output vocabulary of 100 characters, a learned embedding of 128 dimensions and a training budget of 3,000 parameter updates. The configurations vary the dimensionality and depth of the recurrent network and the learning rate.

| Configuration | Recurrent layers | Hidden units per layer | Learning rate |
| --- | ---: | ---: | ---: |
| A1 | 1 | 64 | 0.005 |
| A2 | 1 | 128 | 0.005 |
| A3 | 1 | 256 | 0.005 |
| A4 | 2 | 64 | 0.005 |
| A5 (default) | 2 | 128 | 0.005 |
| A6 | 2 | 256 | 0.005 |
| A7 | 2 | 128 | 0.00125 |
| A8 | 2 | 128 | 0.02 |

Each update uses a randomly sampled section of 201 consecutive characters to construct two sequences of 200 character indices offset by one position. The hidden and cell states of all recurrent layers are initialized to zero before processing the complete input sequence in a single forward pass. Backpropagation uses the summed cross-entropy across all predictions, followed by one Adam parameter update. The mean loss per character is retained for monitoring and visualization.

Python and PyTorch are initialized with seed 1 at the beginning of each training run, ensuring reproducible parameter initialization and identical sequences of randomly sampled training sections. The PyTorch seed is additionally reset before generating each continuation.

### Extension Runs

**Extended training.** A9 retains the architecture and learning rate of A6 while replacing random sampling with three complete traversals of the training corpus. Each traversal partitions the corpus into sections of up to 200 consecutive character transitions, including the shorter remaining section, and shuffles their processing order. Every transition contributes once per traversal, yielding 17,052 parameter updates in total.

**Character representations.** F1–F3 retain the recurrent architecture, learning rate and training procedure of A5 (F0) while varying the composition of the input vectors supplied to the first recurrent layer.

| Configuration | Learned dimensions | Fixed dimensions | Total dimensions | Input representation |
| --- | ---: | ---: | ---: | --- |
| A5 (F0) | 128 | 0 | 128 | Original character embedding |
| F1 | 128 | 10 | 138 | Character embedding concatenated with its explicit binary feature vector |
| F2 | 138 | 0 | 138 | Extended character embedding with ten additional trainable dimensions |
| F3 | 128 | 10 | 138 | Character embedding concatenated with a randomly reassigned binary feature vector |

The fixed feature matrix contains one row per vocabulary character and ten binary columns encoding five hierarchical distinctions.

- Non-whitespace and whitespace
- Letters and symbols
- Uppercase and lowercase letters
- Vowels and consonants
- Digits and punctuation

Both coordinates of a distinction remain zero whenever the corresponding parent class does not apply. F3 uses a seeded permutation of the complete feature matrix rows of F1, preserving the feature vectors while changing their assignment to vocabulary characters.

**Representation probing.** Both probes use ridge regression to reconstruct orthographic properties from three representations of the same character sequence.

| Representation | Input to the linear probe |
| --- | --- |
| `character` | One-hot encoding of the current character |
| `untrained` | Final-layer hidden state of A5 at initialization |
| `trained` | Final-layer hidden state of A5 after 3,000 parameter updates |

The language model parameters remain fixed throughout probing. Both probes standardize the input coordinates using the means and standard deviations of the fitting section and apply the same transformation to the evaluation section.

- `word_boundary` reconstructs whether a transition from an alphabetic to a non-alphabetic character occurred at each distance from 0 to 20 characters. Distance 0 refers to the current character. Reconstruction is evaluated using balanced accuracy.
- `word_position` reconstructs the ordinal position of each letter within an uninterrupted sequence of alphabetic characters, starting at 1. Reconstruction is evaluated using the coefficient of determination (R²).

### Manual Implementations

The command-line procedures use the standard PyTorch implementations. Additional manual implementations expose the underlying computations for tracing the individual operations of the forward pass, backpropagation, evaluation and text generation.

Each alternative can be selected through the corresponding function argument, which defaults to `False`.

| Function | Optional argument | Explicit computation |
| --- | --- | --- |
| `LSTM.forward()` | `manual_gates=True` | Embedding lookup, gate and candidate activations, successive hidden and cell state updates across all recurrent layers, and linear decoding |
| `train()` | `manual_loss=True` | Numerically stabilized log-softmax and summed cross-entropy across all target characters, retaining automatic differentiation |
| `train()` | `manual_bptt=True` | Manual forward pass and loss calculation followed by explicit backpropagation through time using `backward_manual()` |
| `compute_bpc()` | `manual_bpc=True` | Negative log probabilities of the observed continuations and conversion of their mean to bits per character |
| `generate()` | `manual_sampling=True` | Temperature scaling, numerically stabilized softmax and categorical sampling from cumulative probabilities using a uniform random draw |

The manual implementations were developed to facilitate a step-by-step understanding of the underlying computations and were executed separately to check their functionality. Both training implementations use the same PyTorch Adam optimizer and all reported experiments use the standard PyTorch implementations.