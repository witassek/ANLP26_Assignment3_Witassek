import torch
import torch.nn as nn


class LSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int, n_layers: int = 1,
                 embedding_size: int = 128, feature_matrix=None):
        """
        Think about which (hyper-)parameters your model needs; i.e., parameters that determine the
        exact shape (as opposed to the architecture) of the model. There's an embedding layer, which needs
        to know how many elements it needs to embed, and into vectors of what size. There's a recurrent layer,
        which needs to know the size of its input (coming from the embedding layer). PyTorch also makes
        it easy to create a stack of such layers in one command; the size of the stack can be given
        here. Finally, the output of the recurrent layer(s) needs to be projected again into a vector
        of a specified size.
        """
        ############################ STUDENT SOLUTION ############################
        # input_size is the number of vocabulary characters represented by the rows of the embedding matrix;
        # embedding_size is the number of learned coordinates representing each vocabulary character;
        # hidden_size is the number of coordinates representing each hidden state and cell state;
        # n_layers is the number of recurrent layers processing the input sequence;
        # output_size is the number of possible next characters represented by the output scores;
        # feature_matrix optionally contains one fixed vector of explicitly encoded properties
        # per vocabulary character in the same row order as the learned embedding matrix

        # initialize lstm as a pytorch neural network to collect the weights and biases of its layers;
        # the optimizer accesses these parameters through model.parameters() to update them during training
        super().__init__()

        # retain the number of recurrent layers and state coordinates for init_hidden();
        # each layer maintains a separate hidden state and cell state throughout the sequence
        self.n_layers = n_layers
        self.hidden_size = hidden_size

        # initialize three trainable mappings from observed characters to predicted character scores;
        # character indices -> character embeddings -> contextual representations -> character scores

        # initialize an embedding matrix with one row per vocabulary character and one column per embedding dimension;
        # each entry is a learned coordinate of the vector representation of the corresponding character;
        # all occurrences of the same character initially receive same representation
        self.embedding = nn.Embedding(input_size, embedding_size)
        # register the supplied feature matrix as a fixed component of the model state;
        # retain its values when storing and restoring the trained model
        # while excluding them from the trainable parameters supplied to the optimizer;
        # -> the model learns how strongly each property contributes to the recurrent computation
        # while the assignment of properties to vocabulary characters remains unchanged
        self.register_buffer("feature_matrix", feature_matrix)
        # determine the number of explicitly represented coordinates per character;
        # each column of the feature matrix supplies one additional input coordinate;
        # retain zero additional coordinates when using exclusively learned character embeddings
        feature_size = feature_matrix.size(1) if feature_matrix is not None else 0
        # combine the dimensionality of the learned embeddings
        # and the number of explicitly represented character properties;
        # each coordinate of the resulting character representation supplies one input
        # to each gate and cell candidate of the first recurrent layer
        input_dimensions = embedding_size + feature_size

        # initialize separate weight matrices and bias vectors for input gate, forget gate,
        # cell candidate and output gate of each recurrent layer;
        # input weights connect the current character embedding or hidden state of the layer below
        # to gates and cell candidate of the current layer at the same sequence position;
        # recurrent weights connect previous hidden state to same gates and cell candidate
        # of the same layer at following sequence position;
        # both sets of weights are shared across all positions of the sequence

        # initialize the input weight matrices of the first recurrent layer
        # with one column per learned or explicitly represented input coordinate;
        # retain the original hidden state dimensionality throughout all recurrent layers
        self.lstm = nn.LSTM(input_dimensions, hidden_size, n_layers)
        # initialize weight matrix with one row per possible next character and one column per hidden coordinate;
        # each entry determines how strongly one hidden activation of the final layer
        # contributes to the prediction score of the corresponding next character;
        # initialize bias vector with one additional offset per character shared across all sequence positions
        self.decoder = nn.Linear(hidden_size, output_size)
        ##########################################################################

    def forward(self, inp: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor], manual_gates: bool = False, cache=None):
        """
        Your implementation should accept input character, hidden and cell state,
        and output the next character distribution and the updated hidden and cell state.
        """
        ############################ STUDENT SOLUTION ############################
        # inp contains vocabulary indices of the observed characters in sequence order;
        # state contains hidden states and cell states representing previously processed context;
        # manual_gates selects explicit computation of character embeddings,
        # lstm gates, state updates and next-character logits;
        # cache optionally receives intermediate values required for manual backpropagation;
        # use context up to each character to predict the immediately following character

        # select explicit computation of the successive forward operations
        # when requested directly or when intermediate values are required for manual backpropagation
        explicit = manual_gates or cache is not None
        # arrange character indices in a matrix with one row per position and one column per sequence;
        # a single character therefore forms a sequence of length one
        indices = inp.reshape(-1, 1)

        # initialize temporary storage of intermediate values required for manual backpropagation;
        # retain character indices to associate gradients of individual character representations
        # with corresponding rows of the shared embedding matrix;
        # collect input sequences and intermediate states of successive recurrent layers in processing order
        if cache is not None:
            cache["indices"] = indices
            cache["layers"] = []

        # replace each character index with corresponding row of the embedding matrix;
        # sequence now contains one context independent character vector per position
        # with shape (#positions, #sequences, #embedding dimensions)
        # select character representations directly from the trainable embedding matrix
        # or perform corresponding lookup through the predefined embedding layer
        if explicit:
            # each row contains the learned representation of one character;
            # each column corresponds to one learned dimension shared across the character vocabulary;
            # select complete rows at the supplied vocabulary indices while preserving their sequence order
            sequence = self.embedding.weight[indices]
        else:
            sequence = self.embedding(indices)

        # optionally extend each learned character representation
        # by the explicitly encoded properties of the corresponding vocabulary character
        if self.feature_matrix is not None:
            # select complete rows of the fixed feature matrix at the same vocabulary indices
            # previously used to retrieve the learned character embeddings;
            # each resulting vector contains the binary properties assigned to the character
            # observed at the corresponding sequence position;
            # -> obtain a tensor with shape (#positions, #sequences, #explicit properties)
            properties = self.feature_matrix[indices]
            # concatenate learned and explicitly represented coordinates along the final tensor axis;
            # retain the original sequence positions and corresponding character assignments;
            # the first coordinates contain the learned embedding and the remaining coordinates
            # contain the fixed properties of the same character;
            # -> obtain one extended input vector per position with shape
            # (#positions, #sequences, #embedding dimensions + #explicit properties)
            sequence = torch.cat((sequence, properties), dim=-1)

        # transform character embeddings into context dependent hidden states;
        # each recurrent layer updates its memory and hidden representation at each sequence position
        if not explicit:
            # sequence contains hidden states of final layer at all positions;
            # state contains hidden states and cell states of all layers at final position
            sequence, state = self.lstm(sequence, state)
        else:
            # separate hidden states representing preceding context
            # from cell states containing the corresponding memory contents
            hidden, cell = state
            # collect final hidden state and cell state of each layer for the next forward pass
            final_hidden, final_cell = [], []
            # process the complete character representations in the first layer
            # and the resulting sequence of hidden states in each subsequent layer
            for layer in range(self.n_layers):
                # contains successive hidden states forming the output sequence of the current layer
                outputs = []

                # retain input sequence of the current layer and initialize an empty list
                # of intermediate states and gate activations at successive sequence positions;
                # the input sequence contains learned embeddings and optional fixed properties
                # in the first layer and hidden states of the preceding layer in each subsequent layer;
                # retain these inputs to determine the contribution of each input coordinate
                # to the gradient of its corresponding input weight
                if cache is not None:
                    steps = []
                    cache["layers"].append((sequence, steps))

                # select hidden state and cell state preceding the first input of the current layer;
                # each matrix contains one state vector per sequence
                h, c = hidden[layer], cell[layer]

                # retrieve weight matrices and bias vectors of the current layer;
                # each contains four consecutive blocks corresponding to the input gate,
                # forget gate, cell candidate and output gate;
                # each block contains one row or bias per cell coordinate

                # each row contains one weight per coordinate of the current input vector of the corresponding layer;
                # the weighted sum contributes to one gate or cell candidate pre-activation
                W_ih = getattr(self.lstm, f"weight_ih_l{layer}")
                # each row contains one weight per coordinate of the previous hidden state
                W_hh = getattr(self.lstm, f"weight_hh_l{layer}")
                # each entry contains a learned bias added to the weighted sum of the corresponding row,
                # applied at every sequence position
                b_ih = getattr(self.lstm, f"bias_ih_l{layer}")
                # each entry contains a learned bias added to the weighted sum of the corresponding row
                b_hh = getattr(self.lstm, f"bias_hh_l{layer}")

                # multiply each row of the input weight matrix by each input vector and sum the products;
                # add the corresponding input biases to obtain the input contribution to each pre-activation;
                # compute these contributions jointly for all positions since they are independent
                # of the preceding hidden states of the current layer
                input_scores = sequence @ W_ih.T + b_ih

                # process input contributions in sequence order to incorporate the preceding context;
                # x contains input contributions to all four transformations at the current position
                for x in input_scores:
                    # multiply each row of the recurrent weight matrix by the previous hidden state vector
                    # and sum the products;
                    # add corresponding recurrent biases and input contributions;
                    # each pre-activation now combines current input with previously represented context
                    scores = x + (h @ W_hh.T + b_hh)
                    # split pre-activation matrix into four equally sized blocks of columns;
                    # corresponding columns of each block refer to the same cell coordinate
                    i, f, g, o = scores.chunk(4, dim=-1)
                    # apply sigmoid to each entry of the column block containing the input gate pre-activations;
                    # each activation determines how much of the corresponding candidate value enters memory
                    i = torch.sigmoid(i)
                    # apply sigmoid to each entry of the column block containing the forget gate pre-activations;
                    # each activation determines how much of the corresponding previous memory value is retained
                    f = torch.sigmoid(f)
                    # apply tanh to each entry of the column block containing the cell candidate pre-activations;
                    # each activation represents a potential new memory value between minus one and one
                    g = torch.tanh(g)
                    # apply sigmoid to each entry of the column block containing the output gate pre-activations;
                    # each activation determines how much of the corresponding transformed memory value
                    # contributes to the hidden state
                    o = torch.sigmoid(o)

                    # retain a reference to the previous cell state before updating memory;
                    # each previous memory value determines how a change in its corresponding forget gate
                    # activation affects the updated memory value
                    previous_c = c
                    # update each cell coordinate by adding the retained memory content
                    # and selected new content through elementwise multiplication
                    c = f * c + i * g

                    # retain intermediate values of the current recurrent step
                    # before replacing the previous hidden state with the updated hidden state;
                    # each tuple contains the previous hidden state and cell state,
                    # input gate, forget gate, cell candidate and output gate activations
                    # and the corresponding updated cell state;
                    # preserve chronological order to subsequently propagate loss gradients
                    # from later to earlier sequence positions
                    if cache is not None:
                        steps.append((h, previous_c, i, f, g, o, c))

                    # transform each updated cell coordinate with tanh and multiply by its output gate activation;
                    # the resulting hidden state represents the context up to the current character
                    h = o * torch.tanh(c)
                    # retain hidden state as the output at the current position;
                    # h and c provide the preceding states for the next position of the same layer
                    outputs.append(h)
                # stack the successive hidden states along the position axis;
                # each hidden vector becomes input to the layer above at the same position
                # or the input to the decoder after the final layer
                sequence = torch.stack(outputs)
                # retain hidden state and cell state representing the entire sequence in the current layer
                final_hidden.append(h)
                final_cell.append(c)
            # stack final states along the layer axis to restore the original state structure;
            # both tensors have shape (#layers, #sequences, #hidden coordinates)
            state = torch.stack(final_hidden), torch.stack(final_cell)

        # remove the single sequence axis to obtain a matrix with one hidden vector per position;
        # retain resulting matrix as common input to both implementations of the linear decoder
        features = sequence.squeeze(1)

        # retain hidden states of the final recurrent layer at all sequence positions;
        # each hidden activation determines how a change in its corresponding decoder weight
        # affects the prediction score of the associated next character
        if cache is not None:
            cache["features"] = features

        # multiply each row of the decoder weight matrix by each hidden vector and sum the products;
        # add the corresponding character biases to obtain the matrix of next-character logits;
        # each row represents a sequence position and each column a possible next character;
        # each entry represents the corresponding unnormalized prediction score of the next character
        # given the character sequence observed up to that point
        # compute next-character logits directly from the trainable decoder weights and biases
        # or perform the corresponding transformation through the predefined linear decoder
        if explicit:
            logits = features @ self.decoder.weight.T + self.decoder.bias
        else:
            logits = self.decoder(features)

        # return unnormalized character scores for the loss calculation or sampling;
        # return final states of all layers to continue processing the same text
        return logits, state
        ##########################################################################

    def init_hidden(self):
        """
        Finally, you need to initialize the (actual) parameters of the model (the weight
        tensors) with the correct shapes.
        """
        ############################ STUDENT SOLUTION ############################
        # initialize hidden states and cell states before processing an independent character sequence;
        # each recurrent layer starts without contextual information from previously processed sequences

        # selects recurrent layer, sequence within the batch and coordinate
        # of the corresponding state representation;
        # the model processes one independent character sequence at a time
        shape = (self.n_layers, 1, self.hidden_size)

        # initialize zero vector per layer as the previous hidden state;
        # the previous hidden activations therefore contribute zero to the pre-activations
        # of the input gate, forget gate, cell candidate and output gate at the first sequence position
        hidden = self.embedding.weight.new_zeros(shape)

        # initialize separate zero vector per layer as the previous cell state;
        # the first memory update therefore contains only candidate values selected by the input gate
        cell = self.embedding.weight.new_zeros(shape)

        # return both tensors with shape (#layers, #sequences, #hidden coordinates);
        # forward receives initial hidden states and cell states for the first recurrent update
        return hidden, cell
        ##########################################################################
