import torch
import math
import torch.nn as nn
from utils import char_tensor


# disable gradient tracking during evaluation since the trained model parameters remain unchanged;
# avoid storing intermediate computations for backpropagation across the complete test sequence
@torch.no_grad()
def compute_bpc(model, string, manual_bpc: bool = False, prefix_length=None):
    """
    Given a model and a string of characters, compute bits per character
    (BPC) using that model.

    Args:
        model: RNN-based model (RNN, LSTM, GRU, etc.)
        string: string of characters or corresponding tensor of vocabulary indices
        manual_bpc: explicitly compute negative logarithmic probabilities
        prefix_length: number of characters belonging to the smaller test corpus

    Returns:
        BPC for the complete sequence or BPC for both the prefix and complete sequence.
    """
    ################# STUDENT SOLUTION ################################
    # evaluate predictive performance of the trained language model on the complete test corpus;
    # determine mean information content of the observed next characters in bits
    # given their respective preceding character sequences

    # manual_bpc selects explicit normalization of next-character logits,
    # selection of observed next-character scores and calculation of mean negative log probability;
    # retain the predefined cross-entropy function for the default evaluation procedure

    # evaluate both test corpora through a common sequence of character predictions;
    # the smaller test corpus constitutes the beginning of the larger test corpus;
    # retain individual character losses to calculate their respective averages
    # without processing the shared character sequence twice

    # replace each character of the test corpus with its corresponding vocabulary index
    # if the calling function has not already encoded the complete test corpus;
    # retain original character order in a tensor of integer indices
    data = char_tensor(string) if isinstance(string, str) else string
    # exclude final character to obtain the sequence of observed input characters;
    # -> each index selects the character embedding processed at the corresponding sequence position
    inp = data[:-1]
    # exclude the first character to shift the sequence of observed characters by one position;
    # -> each index identifies the actual continuation of the context represented by the corresponding hidden state
    target = data[1:]
    # initialize hidden states and cell states of all recurrent layers
    hidden, cell = model.init_hidden()
    # process complete input sequence in a single forward pass;
    # retain recurrent dependencies between successive characters throughout the test corpus;
    # each row of the output matrix represents a sequence position and each column a possible next character;
    # each entry represents the unnormalized prediction score of the corresponding next character
    # given the character sequence observed up to that point
    output, _ = model(inp, (hidden, cell))

    # compute individual cross-entropies from the same matrix of next-character logits
    # and corresponding sequence of observed next-character indices
    if not manual_bpc:
        # retain the individual character losses before averaging across the respective test sequences;
        # -> obtain one information value per observed character transition
        criterion = nn.CrossEntropyLoss(reduction='none')
        # apply log-softmax across character columns of each row of the output matrix;
        # select and negate log probability of observed next character using corresponding target index;
        # -> obtain a vector representing information content in nats at each predicted position
        loss = criterion(output, target)

    # explicitly compute logarithmic probabilities of observed next characters
    # from their individual prediction scores and the normalization terms
    # of corresponding conditional character distributions
    else:
        # determine highest prediction score per row of the output matrix;
        # retain character axis to obtain a column vector with one maximum per sequence position;
        # subtract corresponding maximum from every prediction score of the same position;
        # preserve differences between prediction scores and the resulting character probabilities
        # while restricting exponential arguments to non-positive values -> prevent overflow
        shifted = output - output.max(dim=1, keepdim=True).values
        # exponentiate each shifted prediction score to obtain a positive weight
        # for the corresponding possible next character;
        # sum weights across character columns of each row and apply the natural logarithm;
        # -> obtain a vector containing the logarithmic normalization term
        # of the predicted character distribution at each sequence position
        log_normalizer = torch.log(torch.exp(shifted).sum(dim=1))
        # generate consecutive row indices corresponding to positions in the test sequence;
        # pair each row index with the vocabulary index of its observed next character;
        # select one entry per row to obtain a vector containing the shifted prediction scores
        # assigned to the actual continuations of the respective preceding character sequences
        target_scores = shifted[torch.arange(len(target), device=target.device), target]
        # subtract logarithmic normalization term of each character distribution
        # from the shifted prediction score of the corresponding observed next character;
        # each entry of the resulting vector represents the natural logarithm of the probability
        # assigned to the observed next character given the preceding character sequence
        log_probs = target_scores - log_normalizer
        # negate logarithmic probabilities to obtain the information content
        # of the individual observed next characters under the predicted distributions;
        # retain one entry per predicted character for subsequent averaging across both test corpora
        loss = -log_probs

    # average negative natural log probabilities across all predicted positions;
    # extract mean cross-entropy from the resulting scalar tensor;
    # divide by the natural logarithm of two to convert natural logarithms to base-two logarithms
    bpc = loss.mean().item() / math.log(2)
    # retain the original scalar return value when evaluating a single character sequence
    if prefix_length is None:
        return bpc

    # select the losses corresponding to character transitions within the smaller test corpus;
    # subtract one from its character count since the first character provides initial context
    # without itself being predicted from preceding characters;
    # return mean information content in bits per character for the smaller and larger test corpus
    return loss[:prefix_length - 1].mean().item() / math.log(2), bpc
    ###################################################################
