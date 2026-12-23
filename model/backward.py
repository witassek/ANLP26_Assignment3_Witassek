import torch


# disable automatic gradient tracking throughout the analytical backward computation;
# calculate derivatives explicitly from intermediate values retained during the forward pass
@torch.no_grad()
def backward_manual(decoder, grad_logits: torch.Tensor, cache: dict):
    ############################ STUDENT SOLUTION ############################
    # decoder contains the trainable parameters of the character-level language model;
    # grad_logits contains derivatives of the total sequence loss with respect to the predicted logits;
    # cache contains character indices, layer inputs, intermediate recurrent states,
    # gate activations and final layer representations retained during the preceding forward computation;
    # -> propagate loss gradients backwards through the linear decoder, successive recurrent layers
    # and character embeddings to determine how changes in the individual model parameters
    # affect the probabilities assigned to the observed continuations throughout the sequence

    # follow dependencies between successive forward operations in reverse order
    # -> multiply incoming loss gradients by local derivatives of corresponding operations;
    # accumulate gradients wherever the same parameter or intermediate representation
    # contributes to the sequence loss through multiple subsequent computations;
    # assign resulting parameter gradients to the corresponding trainable parameters
    # for the subsequent parameter update performed by the optimizer in train()

    # calculate gradients of the linear decoder parameters and corresponding input representations;
    # the decoder transforms each hidden vector of the final recurrent layer
    # into unnormalized prediction scores for all possible next characters;
    # each row of the incoming gradient matrix represents a sequence position
    # and each column a possible next character;
    # each entry represents the derivative of the total sequence loss
    # with respect to the corresponding unnormalized prediction score

    # retrieve matrix of hidden states supplied to the linear decoder;
    # each row contains the context dependent representation of one sequence position;
    # each column corresponds to one hidden dimension of the final recurrent layer
    features = cache["features"]
    # transpose the logit gradient matrix to obtain one row per possible next character;
    # multiply each row by each column of the hidden state matrix and sum the products across positions;
    # each row of the resulting gradient matrix corresponds to one possible next character
    # and each column to one hidden coordinate;
    # each entry represents the derivative of the total sequence loss with respect to the weight
    # determining how strongly the corresponding hidden activation affects the character prediction score
    decoder.decoder.weight.grad = grad_logits.T @ features
    # sum logit gradients across sequence positions for each possible next character;
    # the same character bias is added to the corresponding prediction score at every position;
    # each entry of the resulting vector therefore represents the accumulated derivative
    # of the total sequence loss with respect to the corresponding character bias
    decoder.decoder.bias.grad = grad_logits.sum(dim=0)
    # multiply each row of the logit gradient matrix by each column of the decoder weight matrix
    # and sum the products across all possible next characters;
    # each hidden coordinate contributes to the prediction scores of all characters
    # according to its corresponding decoder weights;
    # accumulate the resulting contributions to the loss gradient of each hidden coordinate
    # and restore the single sequence axis to obtain a tensor with shape (#positions, #sequences, #hidden coordinates)
    grad_sequence = (grad_logits @ decoder.decoder.weight).unsqueeze(1)

    # propagate gradients of the final layer representations backwards through successive recurrent layers;
    # each layer receives gradients of its output sequence and determines the corresponding gradients
    # of its recurrent parameters and input sequence;
    # the input sequence of each layer represents the output sequence of the preceding layer
    # or the learned character embeddings and optional fixed properties supplied to the first layer
    for layer in reversed(range(decoder.n_layers)):
        # retrieve input sequence and intermediate representations of the current recurrent layer;
        # inputs contains one input vector per position and sequence
        # with shape (#positions, #sequences, #input coordinates);
        # steps contains one tuple per position in chronological order representing
        # the preceding recurrent states, current gate, candidate activations and updated cell state
        inputs, steps = cache["layers"][layer]

        # retrieve weight matrices and bias vectors of the current layer;
        # each contains four consecutive blocks corresponding to the input gate,
        # forget gate, cell candidate and output gate;
        # each block contains one row or bias per cell coordinate

        # each row contains one weight per coordinate of the current input vector of the corresponding layer;
        # these weights determine how changes in individual input coordinates
        # affect the corresponding gate or cell candidate pre-activation
        W_ih = getattr(decoder.lstm, f"weight_ih_l{layer}")
        # each row contains one weight per coordinate of the previous hidden state;
        # these weights determine how changes in individual hidden coordinates
        # affect the corresponding pre-activation at the following sequence position
        W_hh = getattr(decoder.lstm, f"weight_hh_l{layer}")
        # each entry contains a learned bias added to the weighted sum of the corresponding input coordinates
        b_ih = getattr(decoder.lstm, f"bias_ih_l{layer}")
        # each entry contains a learned bias added to the weighted sum of the corresponding previous hidden coordinates
        b_hh = getattr(decoder.lstm, f"bias_hh_l{layer}")

        # initialize gradients propagated backwards through successive hidden states and cell states;
        # the final recurrent states are not supplied to any subsequent position of the training section;
        # -> initial gradient contributions from subsequent recurrent steps are therefore zero

        # initialize one zero vector per sequence matching the dimensionality of the hidden state;
        # each entry subsequently represents the loss gradient propagated through the corresponding
        # hidden coordinate to the preceding recurrent step
        grad_h = torch.zeros_like(grad_sequence[0])
        # initialize one zero vector per sequence matching the dimensionality of the cell state;
        # each entry subsequently represents the loss gradient propagated through the corresponding
        # memory coordinate to the preceding recurrent step
        grad_c = torch.zeros_like(grad_sequence[0])

        # retain intermediate derivatives and recurrent inputs of all sequence positions
        # to calculate gradients of the shared weight matrices and bias vectors jointly
        # after resolving the temporal dependencies between successive recurrent states

        # matrix with one row per sequence position and four equally sized blocks of columns;
        # -> corresponding columns of each block refer to the same cell coordinate;
        # each entry contains the derivative of the total sequence loss
        # with respect to one gate or cell candidate pre-activation at the corresponding position
        grad_scores = inputs.new_empty((len(steps), 4 * decoder.hidden_size))
        # remove single sequence axis from the recurrent output gradient tensor
        # to obtain the shape of the corresponding matrix of hidden states;
        # allocate a matrix with one row per position and one column per hidden coordinate
        # to collect the preceding hidden vectors used to calculate the current pre-activations
        previous_hidden = torch.empty_like(grad_sequence.squeeze(1))

        # traverse sequence positions in reverse chronological order starting at the final position;
        # each hidden state contributes to further processing at the same sequence position
        # and to the calculation of gate and candidate activations at the following position;
        # each cell state contributes to the current hidden state and the subsequent memory update;
        # combine loss gradients received through these dependencies before propagating them
        # to the corresponding inputs and recurrent states of the preceding position
        for t in reversed(range(len(steps))):
            # retrieve intermediate representations retained during the corresponding forward operation;
            # h_prev and c_prev contain hidden and cell states preceding the current input;
            # i, f, g and o contain input gate, forget gate, cell candidate and output gate activations;
            # c contains the resulting updated memory values;
            # each matrix contains one vector per sequence with one entry per hidden or cell coordinate
            h_prev, c_prev, i, f, g, o, c = steps[t]
            # select preceding hidden vector and store its coordinates in the row corresponding to the current position
            previous_hidden[t] = h_prev[0]
            # add gradients received from the following recurrent step to those received
            # from the subsequent layer or linear decoder at the current sequence position;
            # each entry now represents the derivative of the total sequence loss
            # with respect to the corresponding current hidden activation
            grad_h = grad_h + grad_sequence[t]

            # propagate hidden state gradients through the elementwise multiplication
            # of transformed memory values and output gate activations;
            # determine the respective gradients of the output gate and updated cell state
            # from their joint contribution to the current hidden representation

            # apply tanh to each entry of the updated cell state
            # to reconstruct the transformed memory values used to calculate the current hidden state;
            # retain these values for calculating the output gate gradients
            # and derivatives of the corresponding memory transformations
            transformed = torch.tanh(c)
            # multiply each hidden state gradient by the corresponding transformed memory value;
            # a change in one output gate activation changes the corresponding hidden coordinate
            # proportionally to the transformed memory value available at that position;
            # each entry therefore represents the derivative of the total sequence loss
            # with respect to the corresponding output gate activation
            grad_o = grad_h * transformed
            # subtract the square of each transformed memory value from one
            # to obtain the local derivative of tanh with respect to the corresponding memory value;
            # multiply each hidden state gradient by the corresponding output gate activation
            # and local derivative to determine the gradient received through the current hidden state;
            # add gradients propagated through the subsequent memory update;
            # each entry now represents the derivative of the total sequence loss
            # with respect to the corresponding updated memory value
            grad_c = grad_c + grad_h * o * (1 - transformed.square())

            # propagate cell state gradients through the addition of retained and newly selected memory content;
            # each updated memory value depends on the corresponding previous memory value,
            # forget gate activation, candidate value and input gate activation;
            # determine the respective gradients of these four components before proceeding
            # to the preceding memory state and the current gate pre-activations

            # multiply each cell state gradient by the corresponding candidate memory value;
            # each candidate value determines how a change in its input gate activation
            # affects the amount of new content entering the corresponding memory coordinate;
            # each entry represents the derivative of the total sequence loss
            # with respect to the corresponding input gate activation
            grad_i = grad_c * g
            # multiply each cell state gradient by the corresponding previous memory value;
            # each previous memory value determines how a change in its forget gate activation
            # affects amount of previously stored content retained in the current memory;
            # each entry represents the derivative of the total sequence loss
            # with respect to the corresponding forget gate activation
            grad_f = grad_c * c_prev
            # multiply each cell state gradient by the corresponding input gate activation;
            # each input gate activation determines how strongly a change in the candidate value
            # affects the corresponding updated memory coordinate;
            # each entry represents the derivative of the total sequence loss
            # with respect to the corresponding cell candidate activation
            grad_g = grad_c * i
            # multiply each cell state gradient by the corresponding forget gate activation;
            # the same activation determining how much of the previous memory value is retained
            # determines how strongly the current memory gradient is transmitted
            # through the direct connection to the preceding memory coordinate;
            # retain the resulting gradient matrix for the preceding recurrent step
            grad_c = grad_c * f

            # propagate gradients of gate and candidate activations through their nonlinear transformations;
            # determine the derivatives of sigmoid and tanh directly from their previously retained activations;
            # multiply each incoming gradient by the corresponding local derivative
            # to obtain gradients of the weighted sums preceding the nonlinear transformations

            # multiply each input gate activation by its complement to obtain the derivative of sigmoid;
            # multiply the resulting values by the corresponding input gate gradients;
            # each entry represents the derivative of the total sequence loss
            # with respect to the corresponding input gate pre-activation
            grad_a_i = grad_i * i * (1 - i)
            # multiply each forget gate activation by its complement to obtain the derivative of sigmoid;
            # multiply the resulting values by the corresponding forget gate gradients;
            # each entry represents the derivative of the total sequence loss
            # with respect to the corresponding forget gate pre-activation
            grad_a_f = grad_f * f * (1 - f)
            # subtract the square of each candidate activation from one to obtain the derivative of tanh;
            # multiply the resulting values by the corresponding cell candidate gradients;
            # each entry represents the derivative of the total sequence loss
            # with respect to the corresponding cell candidate pre-activation
            grad_a_g = grad_g * (1 - g.square())
            # multiply each output gate activation by its complement to obtain the derivative of sigmoid;
            # multiply the resulting values by the corresponding output gate gradients;
            # each entry represents the derivative of the total sequence loss
            # with respect to the corresponding output gate pre-activation
            grad_a_o = grad_o * o * (1 - o)

            # concatenate the four pre-activation gradient matrices;
            # reverse the separation of gate and candidate pre-activations during the forward computation;
            # restore the original ordering of input gate, forget gate, cell candidate and output gate
            # to align each gradient with the corresponding row of both weight matrices
            # and the corresponding entry of both bias vectors
            grad_step = torch.cat((grad_a_i, grad_a_f, grad_a_g, grad_a_o), dim=1)
            # select the pre-activation gradient vector and store its entries in the row
            # corresponding to the current sequence position
            grad_scores[t] = grad_step[0]
            # multiply the current pre-activation gradient vector by each column of the recurrent weight matrix
            # and sum the products across all gate and candidate pre-activations;
            # each previous hidden coordinate contributes to the current pre-activations
            # according to the weights contained in its corresponding column;
            # each entry represents the gradient propagated to the corresponding previous hidden coordinate
            # through the current recurrent transformation;
            # retain the resulting gradient matrix for the preceding recurrent step
            grad_h = grad_step @ W_hh

        # calculate gradients of the current layer parameters after processing all sequence positions;
        # the same input weights, recurrent weights and biases contribute to successive pre-activations
        # throughout the sequence;
        # accumulate their position-specific gradient contributions jointly across all positions
        # using the corresponding input representations and previously determined pre-activation gradients

        # remove single sequence axis to obtain a matrix containing one input vector per position;
        # transpose the pre-activation gradient matrix to obtain one row per gate or candidate coordinate;
        # multiply each row by each column of the input matrix and sum the products across positions;
        # each entry represents the derivative of the total sequence loss with respect to one weight
        # connecting an input coordinate of the current layer to a gate or candidate pre-activation

        # retain all input coordinates of the first recurrent layer throughout this calculation;
        # the weights connecting fixed character properties to gate and candidate pre-activations
        # remain trainable independently of whether the corresponding input values are learned
        W_ih.grad = grad_scores.T @ inputs.squeeze(1)
        # multiply each row of the transposed pre-activation gradient matrix
        # by each column of the preceding hidden state matrix and sum the products across positions;
        # each entry represents the derivative of the total sequence loss with respect to one weight
        # connecting a previous hidden coordinate to a current gate or candidate pre-activation
        W_hh.grad = grad_scores.T @ previous_hidden
        # sum each column of the pre-activation gradient matrix across sequence positions;
        # the same input bias is added to the corresponding weighted sum at every position;
        # each entry of the resulting vector represents the accumulated derivative
        # of the total sequence loss with respect to the corresponding input bias
        b_ih.grad = grad_scores.sum(dim=0)
        # each recurrent bias and corresponding input bias contribute
        # to the same gate or candidate pre-activation at every sequence position;
        # the derivative of each pre-activation with respect to either corresponding bias equals one
        # -> both biases receive identical loss gradients across all sequence positions
        # -> retain an independent copy of the accumulated gradients for the recurrent bias parameters
        b_hh.grad = b_ih.grad.clone()
        # propagate gradients of the current layer to its input representations;
        # multiply each row of the pre-activation gradient matrix by each column of the input weight matrix
        # and sum the products across all gate and candidate pre-activations;
        # each entry represents the derivative of the total sequence loss
        # with respect to one input coordinate at the corresponding sequence position;
        # restore the single sequence axis to obtain a tensor with shape (#positions, #sequences, #input coordinates);
        # the resulting gradients correspond to hidden states of the preceding recurrent layer
        # or to the complete character representations after processing the first recurrent layer
        grad_sequence = (grad_scores @ W_ih).unsqueeze(1)

    # separate gradients of the learned character embeddings
    # from gradients of the explicitly represented character properties;
    # the first recurrent layer receives both components of the character representation
    # and determines how changes in their individual coordinates affect the total sequence loss

    # retrieve the number of trainable coordinates per vocabulary character;
    # the forward computation places these coordinates before the optional fixed properties
    # in the input representation of the first recurrent layer
    embedding_size = decoder.embedding.embedding_dim
    # select the initial coordinates of each input gradient vector
    # corresponding to the learned character embedding;
    # retain all sequence positions and the single sequence axis;
    # exclude gradients of fixed character properties from the embedding parameter update
    # while retaining their previously calculated contributions
    # to the gradients of the recurrent input weights;
    # -> obtain a tensor with shape (#positions, #sequences, #embedding dimensions)
    grad_sequence = grad_sequence[..., :embedding_size]

    # propagate gradients of the character representations to the shared embedding matrix;
    # each occurrence of a character selects the same embedding row during the forward computation
    # but receives a position-specific gradient depending on its contribution to subsequent predictions;
    # accumulate these gradients across all occurrences of the corresponding character

    # remove single sequence axis to obtain a vector of vocabulary indices in sequence order;
    # each index identifies the row of the embedding matrix supplying the character representation
    # at the corresponding sequence position
    indices = cache["indices"].squeeze(1)
    # initialize a zero matrix matching the dimensions of the trainable embedding matrix;
    # each row corresponds to one character in the vocabulary
    # and each column to one learned embedding dimension;
    # characters absent from the current input sequence retain zero loss gradients
    decoder.embedding.weight.grad = torch.zeros_like(decoder.embedding.weight)
    # remove single sequence axis to obtain one embedding gradient vector per position;
    # add each vector to the row of the gradient matrix identified by its corresponding vocabulary index;
    # repeated occurrences of the same character therefore contribute to the same row;
    # each entry represents the derivative of the total sequence loss
    # with respect to one coordinate of the shared representation of the corresponding character
    decoder.embedding.weight.grad.index_add_(0, indices, grad_sequence.squeeze(1))
    ##########################################################################
