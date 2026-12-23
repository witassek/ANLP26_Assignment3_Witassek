import torch
import torch.nn as nn
import string
import random
import csv
import matplotlib.pyplot as plt

from utils import char_tensor, random_training_set, full_training_set, CHUNK_LEN, load_dataset, TRAIN_PATH, save_results
from extensions import probe_word_boundaries
from evaluation import compute_bpc
from itertools import islice
from model.model import LSTM
from model.backward import backward_manual
from pathlib import Path
from tqdm import tqdm


# disable gradient tracking during text generation since successive predictions
# use learned model parameters without computing gradients or updating their values;
# avoid storing intermediate computations of successive recurrent steps for backpropagation
@torch.no_grad()
def generate(decoder, prime_str='A', predict_len=100, temperature=0.8, manual_sampling: bool = False):
    hidden, cell = decoder.init_hidden()
    prime_input = char_tensor(prime_str)
    predicted = prime_str
    all_characters = string.printable

    # Use priming string to "build up" hidden state
    for p in range(len(prime_str) - 1):
        _, (hidden, cell) = decoder(prime_input[p], (hidden, cell))
    inp = prime_input[-1]

    for p in range(predict_len):
        output, (hidden, cell) = decoder(inp, (hidden, cell))

        ############################ STUDENT SOLUTION ############################
        # select one next character according to the conditional character distribution
        # determined by the previously processed character sequence and supplied temperature;
        # manual_sampling selects explicit normalization of temperature-scaled prediction scores
        # and subsequent sampling through the cumulative character probability distribution;
        # retains the predefined multinomial sampling procedure for default text generation

        if not manual_sampling:
            # divide prediction scores by the supplied temperature and normalize across all possible characters;
            # subtracting the maximum scaled score internally preserves relative character probabilities
            # while preventing numerical overflow during exponentiation;
            # -> obtain a vector containing one sampling probability per vocabulary character
            output_dist = torch.softmax(output.view(-1) / temperature, dim=0)
            # extract sampled vocabulary index from the single-element tensor
            # to select the corresponding character from the vocabulary string -> avoids IDE Warnings/Errors
            top_i = int(torch.multinomial(output_dist, 1).item())
        else:
            # transform the unnormalized prediction scores of all possible next characters
            # into a conditional probability distribution over the character vocabulary;
            # regulate the concentration of probability mass among possible continuations
            # by scaling differences between prediction scores with the supplied temperature

            # remove the single position axis from the decoder output matrix
            # -> each entry of the resulting vector represents the unnormalized prediction score
            # of the corresponding next character given the character sequence observed up to that point
            logits = output.view(-1)
            # subtract the highest prediction score from each entry of the logit vector;
            # preserve differences between prediction scores and their resulting character probabilities
            # while restricting all exponential arguments to non-positive values to prevent overflow;
            # divide each shifted prediction score by the supplied positive temperature
            # -> temperatures below one increase differences between prediction scores
            # -> temperatures above one decrease differences between prediction scores
            shifted = (logits - logits.max()) / temperature
            # exponentiate each temperature-scaled prediction score;
            # each entry of the resulting vector represents the unnormalized probability weight
            # of the corresponding possible next character;
            # the ratio between two weights determines their relative selection probabilities
            weights = torch.exp(shifted)
            # sum exponential weights across all possible next characters
            # and divide each individual weight by the resulting normalization term;
            # each entry now represents the conditional probability of the corresponding next character
            # given the previously processed character sequence and supplied temperature
            probabilities = weights / weights.sum()

            # construct the cumulative probability distribution in vocabulary order
            # to associate each possible next character with an interval between zero and one;
            # the length of each interval corresponds to the predicted probability of its character
            # -> uniform selection of a position within the unit interval reproduces
            # the predicted categorical probability distribution over possible next characters

            # accumulate character probabilities along vocabulary axis;
            # each entry represents the sum of probabilities assigned to the corresponding character
            # and all characters preceding it in vocabulary order;
            # successive entries determine the upper boundaries of the individual character intervals
            cumulative = torch.cumsum(probabilities, dim=0)
            # assign the exact upper boundary of the unit interval to the final vocabulary entry;
            # -> prevent accumulated floating-point rounding errors from leaving a remaining interval
            # without a corresponding character index
            cumulative[-1] = 1.0
            # sample a single uniformly distributed value from the interval [0, 1);
            # each position within this interval determines one possible realization
            # of the predicted next-character distribution
            sample = torch.rand((), device=probabilities.device)
            # compare each cumulative probability with the sampled value;
            # each entry of the resulting boolean vector indicates whether the corresponding
            # character interval ends at or before the sampled position;
            # sum these entries to obtain the number of intervals preceding the selected interval
            # -> the resulting count equals the zero-based vocabulary index of the selected character
            top_i = int((cumulative <= sample).sum().item())

        # Add predicted character to string and use as next input
        predicted_char = all_characters[top_i]
        predicted += predicted_char
        # retain the sampled vocabulary index as the input of the following recurrent step;
        # the selected character already corresponds to this index in the shared vocabulary;
        # construct a single-element tensor with the same integer type and device as the initial input
        # to avoid reconstructing the vocabulary mapping and encoding the same character again
        inp = prime_input.new_tensor([top_i])
        ##########################################################################

    return predicted


def train(decoder, decoder_optimizer, inp, target, manual_loss: bool = False, manual_bptt: bool = False):
    ############################ STUDENT SOLUTION ############################
    # modified the starter code to process the complete input sequence in a single forward pass;
    # the original implementation separately calls the model and computes the loss at each character position;
    # delegate the successive recurrent state updates to the lstm and compute all character losses jointly
    # to reduce the computational overhead of repeated python function calls;
    # preserve the original temporal dependencies, loss accumulation and parameter update procedure

    # inp contains the vocabulary indices of the observed characters in sequence order;
    # target contains the vocabulary indices of their respective following characters;
    # adjust the model parameters to increase the probabilities assigned to the observed continuations

    # manual_loss selects explicit computation of the negative log probabilities
    # assigned to the observed next characters;
    # manual_bptt additionally selects explicit forward computation and analytical backpropagation
    # through the decoder, successive recurrent layers and character embeddings

    # initialize the hidden states and cell states of all recurrent layers;
    # process the current text section independently of previously sampled training sections
    hidden, cell = decoder.init_hidden()
    # reset the gradients of all trainable model parameters;
    # prevent gradients from preceding training updates from accumulating in the current update
    decoder.zero_grad()
    # initialize empty dictionary for the intermediate representations
    # required to calculate parameter gradients explicitly
    cache = {} if manual_bptt else None

    # disable automatic gradient tracking during analytical backpropagation
    with torch.set_grad_enabled(not manual_bptt):
        # process the complete input sequence starting from the initial hidden states and cell states;
        # each row of the output matrix represents a sequence position and each column a possible next character;
        # each entry represents the unnormalized prediction score of the corresponding next character
        # given the character sequence observed up to that point;
        # discard the final hidden states and cell states since the next training section starts with zero states
        # supply the optional dictionary to retain intermediate gate activations,
        # recurrent states and layer inputs required for analytical backpropagation
        output, _ = decoder(inp, (hidden, cell), cache=cache)

        # compute total sequence loss from the predicted next-character logits
        # and corresponding vocabulary indices of the observed continuations;
        # retain the predefined cross-entropy function for the default training procedure
        if not manual_loss and not manual_bptt:
            # the original training loop computes the cross-entropy separately for each sequence position
            # and accumulates the resulting scalar losses through successive addition;
            # sum reduction performs the same addition across the individual row losses of the output matrix
            # to obtain the total sequence loss for backpropagation in a single loss calculation
            criterion = nn.CrossEntropyLoss(reduction='sum')
            # apply log-softmax across the character columns of each row of the output matrix;
            # select the log probability of the observed next character using the corresponding target index;
            # sum the negative log probabilities across all positions to obtain a scalar loss tensor
            loss = criterion(output, target)
        # explicitly compute the negative log probabilities of observed next characters;
        # retain intermediate exponential weights and normalization terms
        # to subsequently determine the derivatives of the loss with respect to the predicted logits
        else:
            # determine highest prediction score in each row of the output matrix;
            # retain character axis to obtain column vector with one maximum per sequence position;
            # subtract corresponding maximum from every prediction score of the same position;
            # preserve differences between prediction scores and resulting character probabilities
            # while restricting exponential arguments to non-positive values -> prevent overflow
            shifted = output - output.max(dim=1, keepdim=True).values
            # exponentiate each shifted prediction score to obtain a non-negative weight
            # for the corresponding possible next character at each sequence position;
            # each row contains the unnormalized weights of one conditional character distribution
            weights = torch.exp(shifted)
            # sum exponential weights across character columns of each row;
            # retain # character axis to obtain a column vector containing one normalization term
            # for predicted character distribution at each sequence position
            normalizer = weights.sum(dim=1, keepdim=True)
            # generate consecutive row indices corresponding to positions in the training sequence;
            # pair each row index with the vocabulary index of its observed next character
            # to identify the matrix entry representing the actual continuation of each context
            positions = torch.arange(len(target), device=target.device)
            # select one entry per row to obtain a vector containing the shifted prediction scores
            # assigned to the observed next characters
            target_scores = shifted[positions, target]
            # remove single character axis from the column vector of normalization terms;
            # subtract natural logarithm of each normalization term
            # from the shifted prediction score of the corresponding observed next character;
            # each entry represents the natural logarithm of the probability assigned
            # to the observed continuation of the respective preceding character sequence
            log_probs = target_scores - torch.log(normalizer.squeeze(1))
            # negate and sum the logarithmic probabilities across all sequence positions;
            # obtain a scalar tensor representing the total negative log-likelihood
            # of observed continuations for the current training section
            loss = -log_probs.sum()

        # propagate total sequence loss through the preceding model computations
        # using either automatic differentiation or explicit analytical derivatives
        if not manual_bptt:
            # propagate loss gradients backwards through decoder and successive recurrent state updates;
            # accumulate contributions of all sequence positions to gradients of the shared model parameters
            loss.backward()
        # calculate the derivative of summed cross-entropy with respect to each next-character logit;
        # -> use resulting gradient matrix in analytical backpropagation
        else:
            # divide each exponential weight by the sum of all weights at the corresponding position;
            # each row contains conditional probability distribution over possible next characters;
            # each entry initially represents the contribution of the logarithmic normalization term
            # to the derivative of the corresponding prediction score
            grad_logits = weights / normalizer
            # subtract one from the predicted probability of the observed next character per row
            # -> obtain difference between the predicted and observed character distributions;
            # each entry represents the derivative of total sequence loss
            # with respect to the corresponding next-character logit
            grad_logits[positions, target] -= 1
            # propagate logit gradients through linear decoder, successive recurrent layers
            # and character embeddings using intermediate values retained during the forward pass;
            # assign accumulated derivatives to the gradient attributes of the trainable model parameters
            backward_manual(decoder, grad_logits, cache)

    # update the embedding matrix, recurrent weights, decoder weights and corresponding biases
    # according to their gradients and the update rule of the selected optimizer
    decoder_optimizer.step()

    # extract the total sequence loss from the zero-dimensional tensor;
    # divide by the number of predicted characters and return a scalar value
    # representing the mean negative log probability of the observed next characters
    # given their respective preceding character sequences
    return loss.item() / len(target)
    ##########################################################################


def tuner(n_epochs=3000, plot_every=10, hidden_size=128, n_layers=2, lr=0.005, resume=False, full_epochs=0,
          data=None, name="lstm", embedding_size=128, feature_matrix=None, features="none"):
    ################################### STUDENT SOLUTION #######################
    # implement training procedure of default_train for an adjustable hyperparameter configuration;
    # initialize separate language model for each configuration supplied by the calling function;
    # repeatedly call train() to optimize its parameters on randomly selected training sections;
    # retain trained model and training losses for subsequent evaluation of each configuration

    # n_epochs determines number of parameter updates using randomly selected training sections;
    # plot_every determines number of successive updates over which the training loss is averaged;
    # hidden_size and n_layers determine dimensionality and depth of the recurrent representations;
    # lr determines learning rate used to update the trainable model parameters;
    # resume determines whether to restore the previously saved training state
    # of the corresponding hyperparameter configuration;
    # full_epochs determines number of complete traversals of the training corpus;
    # -> a positive value replaces independent random section selection with successive permutations
    # of all training sections and determines the corresponding number of parameter updates;
    # data contains the vocabulary indices of all training characters in sequence order;
    # name identifies the corresponding experimental configuration across checkpoints and results;
    # embedding_size determines the number of learned coordinates representing each character
    # independently of the preceding character sequence;
    # feature_matrix optionally supplies one fixed vector of character properties
    # per vocabulary entry in the same order as the learned embedding matrix;
    # features identifies whether these properties retain their original assignment
    # or are permuted across vocabulary characters

    # initialize random number generators before each training run;
    # reproduce the selection of training sections across different hyperparameter configurations
    # and the initialization of model parameters when repeating the same configuration
    random.seed(1)
    torch.manual_seed(1)
    # determine number of characters in the vocabulary shared by the embedding and decoder layers;
    # each character corresponds to one embedding row and one possible prediction class
    n_characters = len(string.printable)
    # load and normalize the complete training corpus and replace each character with its vocabulary index
    # if the calling function has not already supplied the encoded training corpus;
    # retain the resulting one-dimensional tensor across all training updates and model configurations
    # to avoid repeatedly loading and encoding the same text
    if data is None:
        data = char_tensor(load_dataset(TRAIN_PATH))
    # determine total number of parameter updates required for complete corpus traversals;
    # each character following the first provides one observed continuation of a preceding character;
    # divide number of available character transitions by number of predictions per training section
    # and round upwards to include a potentially shorter final section
    if full_epochs:
        sections_per_epoch = (len(data) - 1 + CHUNK_LEN - 1) // CHUNK_LEN
        # multiply number of training sections per epoch by number of complete corpus traversals
        # -> each observed character transition contributes once per epoch to the training procedure
        n_epochs = full_epochs * sections_per_epoch

    # initialize the embedding matrix, recurrent layers and linear decoder;
    # the input and output vocabularies contain the same characters in the same order;
    # determine the dimensionality of the learned character embeddings independently
    # of the dimensionality of the context dependent hidden states

    # supply the optional matrix of fixed character properties together with
    # the dimensionality of the learned embeddings;
    # determine the input dimensionality of the first recurrent layer
    # from both components of the character representation
    decoder = LSTM(n_characters, hidden_size, n_characters, n_layers,
                   embedding_size=embedding_size, feature_matrix=feature_matrix)

    # initialize optimizer with all trainable model parameters and the supplied learning rate;
    # maintain exponentially weighted averages of previous gradients and squared gradients for each parameter;
    # use average gradient to determine the direction of parameter adjustments
    # and average squared gradient to scale the adjustments relative to previous gradient magnitudes
    decoder_optimizer = torch.optim.Adam(decoder.parameters(), lr=lr)
    # collect mean training loss of successive intervals in chronological order;
    # accumulate individual training losses within current interval
    all_losses = []
    loss_avg = 0.0
    # retain number of predicted characters contributing to the current interval
    # when complete corpus traversals include training sections of different lengths
    interval_characters = 0
    # initialize minimum training loss with positive infinity;
    # -> the first observed training loss therefore replaces the initial value
    min_loss = float("inf")
    # initialize number of completed parameter updates for a new model
    completed = 0

    # associate each hyperparameter configuration with a separate checkpoint file
    # to resume interrupted training and reuse completed models across subsequent experiments;
    # encode corresponding training configuration in file name
    # and store intermediate training states separately from experimental results;
    # distinguish complete corpus traversals from independent random section selection

    # include the configuration identifier, learned embedding dimensionality
    # and number of complete corpus traversals in the checkpoint name;
    # distinguish models sharing recurrent architecture and learning rate
    # but differing in their input representation or training procedure
    prefix = f"{name}_e{embedding_size}_full{full_epochs}"
    # additionally identify the assignment and number of explicitly represented properties
    # when extending the learned character embeddings
    if feature_matrix is not None:
        prefix += f"_{features}{feature_matrix.size(1)}"
    checkpoint = Path("checkpoints") / f"{prefix}_h{hidden_size}_l{n_layers}_lr{lr}_n{n_epochs}_p{plot_every}.pt"
    # create the shared checkpoint directory if it does not already exist
    checkpoint.parent.mkdir(exist_ok=True)

    # restore previously saved training state if requested and available;
    # retain the initial model parameters and empty loss history for a new training run
    if resume and checkpoint.exists():
        # load dictionary containing the model parameters, optimizer state,
        # recorded training losses and random number generator states
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        # replace initial embedding matrix, recurrent weights, decoder weights
        # and corresponding biases with their learned values at the last saved training update
        decoder.load_state_dict(saved["model"])
        # restore accumulated gradient averages, squared gradient averages and update counts;
        # subsequent parameter adjustments therefore incorporate preceding optimization steps
        decoder_optimizer.load_state_dict(saved["optimizer"])
        # restore number of completed parameter updates to determine next training iteration
        completed = saved["update"]
        # restore chronological sequence of previously completed interval means
        all_losses = saved["all_losses"]
        # restore accumulated loss of the current interval to complete its remaining updates
        loss_avg = saved["loss_avg"]
        # restore lowest mean character loss observed before last checkpoint
        min_loss = saved["min_loss"]
        # restore number of previously predicted characters contributing to the current interval
        interval_characters = saved.get("interval_characters", 0)
        # restore random number generator state following the last saved parameter update
        # when independently selecting random training sections;
        # retain the initial python random number generator state for complete corpus traversals
        # to reconstruct the original permutations of training sections from their beginning
        if not full_epochs:
            random.setstate(saved["python_rng"])
        # restore random tensor generation following the last saved parameter update
        torch.set_rng_state(saved["torch_rng"])

    # identify current training configuration throughout the training procedure;
    # distinguish successive models by their configuration identifier, number of recurrent layers,
    # dimensionality of their hidden states and learning rate
    run_label = f"{name} | LSTM | layers={n_layers} | hidden={hidden_size} | lr={lr}"
    # identify the dimensionality of the learned embeddings and assignment of fixed properties
    # during the comparison of alternative character representations
    if name.startswith("F"):
        run_label += f" | embedding={embedding_size} | features={features}"
    # identify the number of complete corpus traversals
    if full_epochs:
        run_label += f" | epochs={full_epochs}"
    # reuse the restored model and its recorded training losses
    # if all requested parameter updates have already been completed
    if completed == n_epochs:
        print(f"reuse {run_label} ({completed} updates)", flush=True)
        return decoder, all_losses, min_loss

    # provide successive training sections of all requested corpus traversals;
    # each call to full_training_set() generates a new permutation of the available sections;
    # request individual input and target sequences only when required for the next parameter update
    if full_epochs:
        sections = (section for _ in range(full_epochs) for section in full_training_set(data))
        # skip sections already processed before the last saved training update;
        # reconstruct preceding permutations using the same initial random number generator state
        # without repeating forward computations, backpropagation or parameter updates
        # -> the next section corresponds to the first unprocessed section of the interrupted run
        sections = islice(sections, completed, None)

    # initialize progress bar at the number of previously completed updates
    # to retain the training progress of an interrupted configuration
    progress = tqdm(range(completed + 1, n_epochs + 1), total=n_epochs, initial=completed, desc=run_label, unit="update")

    # process one training section and update the model parameters at each iteration;
    # the updated parameters provide the starting point for the following training iteration
    for epoch in progress:
        # retrieve the next section of the current corpus permutation
        # or independently select a contiguous section of the encoded training corpus;
        # both procedures provide two equally sized sequences of vocabulary indices
        # offset by one character position
        if full_epochs:
            inp, target = next(sections)
        else:
            inp, target = random_training_set(data)
        # predict observed continuations and update the model parameters through backpropagation;
        # obtain mean negative log probability of observed next characters
        # given their respective preceding character sequences
        loss = train(decoder, decoder_optimizer, inp, target)
        # retain lowest mean character loss observed across all training sections processed
        min_loss = min(min_loss, loss)
        # account for training sections of different lengths during complete corpus traversals;
        # multiply mean character loss by number of predicted characters to recover total section loss;
        # accumulate corresponding character counts to assign equal weight to each predicted character
        # when calculating the mean training loss of the current interval;
        # apply the same procedure to equally sized random training sections
        # since their common character count cancels when calculating the weighted mean
        loss_avg += loss * len(target)
        interval_characters += len(target)
        # average accumulated training losses over completed updates of the current interval;
        # include remaining updates if the final interval is incomplete
        if epoch % plot_every == 0 or epoch == n_epochs:
            # divide accumulated character losses by number of predicted characters;
            # for equally sized training sections this corresponds to the arithmetic mean
            # of the individual section losses;
            # shorter sections contribute proportionally fewer character predictions
            # during complete corpus traversals
            all_losses.append(loss_avg / interval_characters)
            # represent mean negative log probability per character
            # that subsequently determines one point of the training loss curve;
            progress.set_postfix_str(f"mean loss={all_losses[-1]:.4f}", refresh=False)
            # reset accumulated loss for the following interval
            loss_avg = 0.0
            # reset number of predicted characters for the following interval
            interval_characters = 0

        # save current training state after every 500 parameter updates
        # and after the final update of the current training configuration
        if epoch % 500 == 0 or epoch == n_epochs:
            # write updated training state to temporary file before replacing the previous checkpoint;
            # preserve last complete checkpoint if writing is interrupted
            temporary = checkpoint.with_suffix(".tmp")
            # store current position in the training procedure together with learned parameters,
            # optimization history, recorded losses and random number generator states
            torch.save({
                "update": epoch,
                "model": decoder.state_dict(),
                "optimizer": decoder_optimizer.state_dict(),
                "all_losses": all_losses,
                "loss_avg": loss_avg,
                "interval_characters": interval_characters,
                "min_loss": min_loss,
                "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state()
            }, temporary)
            # replace preceding checkpoint with the successfully written training state;
            # retain only most recent checkpoint of each hyperparameter configuration
            temporary.replace(checkpoint)

    # return trained language model for evaluating its predictive performance and generating text;
    # return chronologically ordered list of interval means for visualizing the training loss
    # and minimum observed training loss for documenting the corresponding hyperparameter configuration
    return decoder, all_losses, min_loss
    ############################################################################


def plot_loss(curves, n_epochs, plot_every):
    ###################################### STUDENT SOLUTION ##########################
    # compare development of training loss across different learning rates;
    # retain default model architecture and the same sequence of training sections
    # to isolate the influence of the learning rate on the optimization procedure

    # curves associates each learning rate with a chronologically ordered list
    # of mean character losses obtained during the corresponding training run;
    # reuse these numerical observations directly for visualization and tabular documentation
    # without repeatedly training or restoring the same language models

    # determine the training positions of all recorded interval means;
    # successive entries identify the number of completed parameter updates
    # following each averaging interval
    updates = list(range(plot_every, n_epochs, plot_every)) + [n_epochs]
    # retain the numerical observations underlying the figure for subsequent analysis and reproduction
    results_path = Path("results/training_loss.csv")
    results_path.parent.mkdir(exist_ok=True)
    # initialize figure and common coordinate system for all learning rates
    fig, ax = plt.subplots(figsize=(8, 5))

    # write column names followed by the corresponding experimental observations;
    # replace previously recorded training losses when repeating the visualization
    with results_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["update", "learning_rate", "mean_training_loss"])
        # retrieve each learning rate and its corresponding sequence of interval means;
        # order learning rates numerically to retain the same ordering
        # in the resulting table and legend independently of training order
        for lr, losses in sorted(curves.items()):
            # plot mean training loss against number of completed parameter updates;
            # each pair of entries at the same index of updates and losses
            # determines one point of the training curve;
            # connect successive observations to represent the development of the prediction error
            # and identify the resulting training curve by its learning rate in the legend
            ax.plot(updates, losses, label=f"lr = {lr}", linewidth=1.2)
            # combine each training position with its corresponding learning rate and mean loss;
            # write successive observations directly to the table
            # without constructing and subsequently filtering an additional collection of results
            writer.writerows((update, lr, loss) for update, loss in zip(updates, losses))

    # label horizontal axis with the number of completed parameter updates
    # and vertical axis with the mean training loss in nats per character
    ax.set_xlabel("Training Updates")
    ax.set_ylabel("Mean Training Loss (Nats per Character)")
    ax.set_xlim(0, n_epochs)
    ax.legend(title="Learning Rate")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    # save the figure alongside the table containing the underlying observations
    fig.savefig(results_path.parent / "training_loss.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    # identify the training losses and their corresponding graphical representation
    print(f"Training losses saved to {results_path}", flush=True)
    print(f"Training loss curves saved to {results_path.parent / 'training_loss.png'}", flush=True)
    ##################################################################################


def diff_temp(temp_list, decoder, configuration, test_data):
    ################################ STUDENT SOLUTION ################################
    # compare character sequences generated by the same trained language model
    # at different temperatures using a common initial character sequence;
    # vary concentration of predicted character distributions during sampling
    # while retaining the learned model parameters and initial context
    # reuse the supplied language model immediately following its training or restoration;
    # retain the supplied test sequence to select the same generation context
    # independently of the model configuration and sampling temperature;
    # avoid repeatedly initializing the language model and loading the same test corpus

    # switch the supplied or restored language model to evaluation mode
    # before generating successive character sequences
    decoder.eval()
    # initialize random number generator to reproduce the selection of the test section;
    # restrict possible starting positions to those followed by a complete section of 200 characters
    random.seed(1)
    start_index = random.randint(0, len(test_data) - CHUNK_LEN)
    # select 200 consecutive characters from the test corpus starting at the sampled position
    chunk = test_data[start_index:start_index + CHUNK_LEN]
    # retain first ten characters as the common initial sequence;
    # processing these characters establishes the same initial context in the recurrent states
    # before generating the first continuation at each temperature
    prime_string = chunk[:10]
    # collect one generated continuation per temperature for the subsequent qualitative comparison
    results = []

    for temperature in temp_list:
        # reset random number generator before sampling each continuation;
        # reproduce same starting conditions for the random selection of successive characters
        torch.manual_seed(1)
        # generate 200 successive characters from learned conditional character distributions;
        # divide predicted character logits by the current temperature before sampling;
        # lower temperatures increase the relative probability of characters with higher logits
        # while higher temperatures reduce the probability differences between possible continuations
        generated_text = generate(decoder, prime_string, CHUNK_LEN, temperature)
        # exclude initial character sequence already contained in the returned string;
        # retain only the 200 characters sampled from the model at the corresponding temperature
        continuation = generated_text[len(prime_string):]
        # associate temperature, common initial context and corresponding generated continuation
        # with the identifier of the language model producing the character sequence
        results.append({
            "configuration": configuration,
            "temperature": temperature,
            "prime_string": prime_string,
            "generated_text": continuation
        })

    # integrate generated continuations into the common text generation table;
    # identify each observation by model configuration and sampling temperature
    # -> retain generated continuations of other models and previously evaluated temperatures
    results_path = save_results("temperature.csv", results, ("configuration", "temperature"))

    # identify the table containing the shared initial character sequence
    # and the generated continuation corresponding to each sampling temperature
    print(f"Generated text samples saved to {results_path}", flush=True)
    ##################################################################################


def custom_train(configurations, data, test_data, args):
    ################################# STUDENT SOLUTION ##########################
    # compare predictive performance of supplied hyperparameter configurations;
    # each dictionary in configurations specifies the recurrent architecture and learning rate
    # of one language model trained on the same training corpus;
    # evaluate each selected model on the same complete test sequences

    # perform all requested experimental tasks immediately following each training run;
    # reuse the trained language model for evaluation and text generation
    # and retain only the numerical observations required for subsequent visualization;
    # -> avoid repeatedly initializing models and restoring previously learned parameters

    # the original test corpus consists of the first 5476 characters
    # of the extended test corpus supplied with the assignment;
    # retain the corresponding initial section for selecting the generation context
    # and determining the number of characters contributing to the original test bpc
    test = test_data[:5476]
    # encode the complete extended test corpus once if predictive evaluation is requested;
    # retain the resulting one-dimensional tensor of vocabulary indices across all evaluations
    if args.custom_train or args.full_train or args.feature_eng or args.probing:
        # replace each character with its corresponding vocabulary index;
        # retain the resulting one-dimensional tensor across all model configurations
        encoded_test = char_tensor(test_data)
    # associate each evaluated configuration with the corresponding
    # mean information content per character in bits on the original test corpus
    bpc_dict = {}
    # collect one row per hyperparameter configuration for the joint comparison
    # of minimum training loss and predictive performance on both test corpora
    results = []
    # associate each learning rate selected for visualization
    # with its chronologically ordered sequence of mean training losses
    curves = {}

    # retrieve each model identifier and its corresponding hyperparameter dictionary;
    # retain the same identifier independently of the number and order of supplied configurations
    for name, configuration in configurations.items():
        # unpack dictionary entries as named arguments of the training function;
        # train corresponding language model or restore its previously saved training state;
        # retain trained model, successive interval means and minimum training loss
        # for the corresponding experimental tasks
        decoder, losses, min_loss = tuner(**configuration, name=name, data=data, resume=args.resume)
        # retrieve the learning rate determining the scale of parameter adjustments
        # and identifying the corresponding training curve
        lr = configuration["lr"]
        # evaluate all models contributing to the hyperparameter comparison;
        # include both the original reference model and its complete training configuration
        # when comparing independent random section selection with complete corpus traversals;
        # include the default model A5 and the alternative character representations
        # when comparing learned and explicitly encoded character properties
        if (args.custom_train or (args.full_train and name in ("A6", "A9"))
                or (args.feature_eng and (name == "A5" or name.startswith("F")))):
            # switch the trained model to evaluation mode before processing the test sequence
            decoder.eval()
            # compute the mean negative base two log probability of observed next characters
            # given their respective preceding character sequences throughout both test corpora;
            # use the length of the original test sequence as the additional averaging boundary;
            # -> reuse the individual predictions corresponding to the shared initial test sequence
            bpc, bpc_large = compute_bpc(decoder, encoded_test, prefix_length=len(test))
            # associate the calculated bpc value on the original test corpus
            # with the same model identifier used throughout the experimental comparison
            bpc_dict[name] = bpc
            # report lowest mean character loss observed during training
            # and mean information content of observed next characters in both test corpora;
            # distinguish the minimum training loss in nats from the test cross-entropies in bits
            print(f"{name} | minimum training loss={min_loss:.4f} | test BPC={bpc:.4f} | large BPC={bpc_large:.4f}",
                  flush=True)
            # retrieve the number of complete corpus traversals if supplied;
            # otherwise retain the requested number of independent random training updates
            full_epochs = configuration.get("full_epochs", 0)
            n_epochs = configuration["n_epochs"]

            # associate the configuration identifier with the corresponding model architecture,
            # learning rate, training procedure and character representation;
            # retrieve hidden state dimensionality, number of recurrent layers and embedding dimensionality
            # directly from the evaluated model;
            # distinguish independent random section selection from complete corpus traversals
            # and retain the corresponding training extent

            # retain one dictionary representing one row of the common configuration table
            results.append({
                "configuration": name,
                "hidden_size": decoder.hidden_size,
                "n_layers": decoder.n_layers,
                "learning_rate": lr,
                "training": f"full_{full_epochs}" if full_epochs else f"random_{n_epochs}",
                "embedding_size": decoder.embedding.embedding_dim,
                "features": configuration.get("features", "none"),
                "min_training_loss": min_loss,
                "bpc": bpc,
                "bpc_large": bpc_large
            })

        # examine recurrent representations of the trained reference model;
        # reuse model parameters obtained during corresponding training run;
        # perform requested representation analysis once for configuration A5
        if args.probing and name == "A5":
            # exclude initial section corresponding to the original test corpus;
            # retain remaining vocabulary indices in their original sequence order
            probe_data = encoded_test[len(test):]
            # reconstruct preceding word boundaries and current positions within words;
            # compare trained hidden representations with the current character identity
            # and the recurrent representations of the corresponding untrained model
            probe_word_boundaries(decoder, probe_data)
        # retain training losses of configurations sharing the same recurrent architecture
        # and differing only in their learning rate;
        # each dictionary entry associates one learning rate with its recorded interval means
        if args.plot_loss and name in ("A7", "A5", "A8"):
            curves[lr] = losses
        # compare generated continuations at different temperatures using the default model;
        # retain its learned parameters and initial context across all sampling conditions
        if args.diff_temp and name == "A5":
            # define the temperatures applied to the next-character logits before sampling;
            # values below one -> probability mass concentrated around high-scoring characters
            # values around one -> approximately preserve the learned probability distribution
            # values above one -> reduce probability differences between possible characters
            temp_list = [0.2, 0.5, 0.8, 1.0, 1.2, 1.5]
            # generate one continuation of the same initial character sequence per temperature
            # to examine how temperature affects the selection of successive characters
            diff_temp(temp_list, decoder, name, test)
        # compare generated character sequences of the reference model
        # and the same architecture following three complete corpus traversals;
        # generate one continuation of the same randomly selected initial character sequence
        # using the default sampling temperature of 0.8;
        # supply the previously evaluated model and test corpus directly
        # -> reuse learned parameters without repeating training or loading another checkpoint
        if args.full_train and name in ("A6", "A9"):
            diff_temp([0.8], decoder, name, test)

    # integrate results of all evaluated configurations into the common model comparison;
    # use configuration identifiers to replace previously evaluated configurations
    # while retaining observations obtained during subsequent experimental extensions
    if results:
        results_path = save_results("configurations.csv", results, ("configuration",))
        # identify table containing the results of evaluated configurations
        print(f"Hyperparameter comparison saved to {results_path}", flush=True)
    # visualize recorded training losses after completing all contributing configurations;
    # retrieve the number of parameter updates and averaging interval
    # from the default model shared by the learning rate comparison
    if curves:
        default = configurations["A5"]
        plot_loss(curves, default["n_epochs"], default["plot_every"])

    # return mapping from hyperparameter configurations to their respective bpc values
    return bpc_dict
    #############################################################################
