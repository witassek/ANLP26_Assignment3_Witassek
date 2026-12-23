import string
import torch
import matplotlib.pyplot as plt
from model.model import LSTM
from utils import save_results


def feature_configurations(reference):
    ############################ STUDENT SOLUTION ############################
    # extend the learned character representations by explicitly encoded orthographic properties;
    # reference contains the architectural parameters and training settings of configuration A5;
    # retain these settings across all additional configurations to examine the influence
    # of the character representation on the prediction of successive characters;
    # construct a fixed feature matrix with one row per vocabulary character
    # and one column per explicitly represented character property;
    # retain the same character ordering as the embedding matrix and linear decoder
    # to associate each vocabulary index with its corresponding feature vector

    # organize the character properties into successive distinctions between character classes;
    # distinguish whitespace from non-whitespace characters, letters from symbols,
    # uppercase from lowercase letters, vowels from consonants and digits from punctuation;
    # explicitly represent both alternatives of each distinction within its corresponding class in the hierarchy;
    # -> retain general character properties together with their more specific subdivisions;
    # the absence of both properties belonging to a subordinate distinction
    # indicates that the corresponding character lies outside its parent class;
    # -> distinguish absence of a particular property from the inapplicability
    # of the corresponding distinction to the observed character

    # define the orthographic vowel characters used throughout the feature representation;
    # determine vowel membership independently of capitalization;
    # retain capitalization as a separate property of the original character
    vowels = "aeiou"
    # collect one binary feature vector per vocabulary character;
    # each entry indicates whether the corresponding property applies to the current character;
    # retain the same ordering of properties across all character representations
    features = []

    for character in string.printable:
        # determine whether the current character represents whitespace;
        # use this membership to distinguish spaces, line breaks and other spacing characters
        # from letters, digits and punctuation
        whitespace = character.isspace()
        # determine whether the current character belongs to the alphabet;
        # retain this property both as an independent coordinate
        # and as the condition for the more specific orthographic distinctions
        letter = character.isalpha()
        # identify non-alphabetic characters outside the whitespace class;
        # combine digits and punctuation into a common symbol class
        # to explicitly represent their shared distinction from alphabetic characters
        symbol = not whitespace and not letter
        # convert the current character to lowercase before determining vowel membership;
        # assign the same orthographic classification to uppercase and lowercase occurrences
        vowel = character.lower() in vowels

        # associate the current vocabulary character with its ordered feature values;
        # consecutive pairs of coordinates represent alternative properties
        # within the corresponding general character class
        features.append([
            # distinguish characters contributing visible textual content from whitespace;
            # exactly one of these two coordinates is active for each vocabulary character
            not whitespace,
            whitespace,
            # distinguish alphabetic characters from digits and punctuation;
            # retain two inactive coordinates for characters belonging to the whitespace class
            letter,
            symbol,
            # distinguish uppercase and lowercase occurrences of alphabetic characters;
            # retain capitalization independently of the corresponding vowel or consonant membership;
            # both coordinates remain inactive for symbols and whitespace
            character.isupper(),
            character.islower(),
            # distinguish orthographic vowels from the remaining alphabetic characters;
            # restrict consonant membership to letters outside the predefined vowel class;
            # both coordinates remain inactive for symbols and whitespace
            vowel,
            letter and not vowel,
            # distinguish decimal digits from the remaining ascii punctuation and symbols;
            # both coordinates remain inactive for alphabetic characters and whitespace
            character.isdigit(),
            character in string.punctuation
        ])

    # convert the ordered collection of boolean feature vectors into a matrix;
    # each row corresponds to one vocabulary character and each column to one character property;
    # represent absence and presence of the corresponding property through zero and one
    # to permit concatenation with the learned character embeddings;
    # -> obtain a matrix with shape (#vocabulary characters, #explicit properties)
    feature_matrix = torch.tensor(features, dtype=torch.float32)
    # generate a reproducible alternative assignment of complete feature vectors to characters;
    # initialize a separate random number generator to retain the original random state
    # used for initializing model parameters and sampling training sections
    generator = torch.Generator().manual_seed(1)
    # randomly permute all vocabulary indices without replacement;
    # each entry determines which original feature vector is assigned
    # to the character at the corresponding position of the permuted feature matrix
    permutation = torch.randperm(len(feature_matrix), generator=generator)
    # select complete rows of the feature matrix in the permuted order;
    # retain the number and frequency of individual properties and their combinations
    # across vocabulary entries together with the hierarchical relationships between properties;
    # change the assignment of these complete representations to individual characters
    # to examine the influence of their original orthographic correspondence
    permuted_matrix = feature_matrix[permutation]
    # retrieve the number of learned coordinates representing each reference character;
    # determine the number of additional coordinates directly from the feature matrix
    # to retain equal input dimensionality across the extended configurations
    embedding_size = reference["embedding_size"]
    feature_size = feature_matrix.size(1)

    # derive three experimental configurations from the same reference model;
    # retain its recurrent architecture, learning rate and number of parameter updates;
    # -> vary the dimensionality and assignment of learned and explicitly represented properties
    return {
        # extend the original learned character embeddings by the corresponding
        # explicitly represented orthographic properties
        "F1": dict(reference, feature_matrix=feature_matrix, features="explicit"),
        # replace the additional fixed coordinates by equally many learned coordinates;
        # retain the same total number of inputs to the first recurrent layer
        "F2": dict(reference, embedding_size=embedding_size + feature_size),
        # extend the original learned character embeddings by the permuted feature vectors;
        # retain the same dimensionality and number of trainable parameters as F1
        # while changing the linguistic assignment of the supplied properties
        "F3": dict(reference, feature_matrix=permuted_matrix, features="permuted")
    }
    ##########################################################################


# disable gradient tracking throughout the analysis of the character representations;
# retain the trained language model parameters while independently determining
# the linear relationships between internal representations and orthographic word structure
@torch.no_grad()
def probe_word_boundaries(decoder, data):
    ############################ STUDENT SOLUTION ############################
    # examine whether the occurrence of preceding word boundaries and the current position
    # within a continuous sequence of letters can be reconstructed
    # from the representations available at individual character positions;
    # decoder contains the trained reference language model A5;
    # data contains the vocabulary indices of successive characters
    # in the section of the extended test corpus reserved for probing;
    # define an orthographic word as a continuous sequence of alphabetic characters;
    # identify its end through the transition from an alphabetic to a non-alphabetic character;
    # determine the position within the current word through the number of consecutive letters
    # processed since the beginning of the corresponding alphabetic sequence;
    # compare the identity of the current character with the hidden representations
    # of an untrained and a trained recurrent network of the same architecture;
    # -> distinguish information available through the current character alone
    # from information accessible through recurrent processing
    # and changes in its accessibility resulting from language model training

    # examine every preceding character position up to a distance of twenty characters;
    # include current position to determine the accessibility of directly observed word boundaries;
    # retain consecutive distances to examine the development of reconstruction performance
    # across successive recurrent state updates
    distances = list(range(21))
    # determine earliest position for which all investigated word boundaries
    # can be identified within the same text section;
    # retain one additional preceding character since the identification of a word ending
    # requires both the current character and its immediate predecessor
    start = max(distances) + 1
    # associate each vocabulary index with the alphabetic property of its corresponding character;
    # retain the same character ordering as the embedding matrix and linear decoder
    letters = torch.tensor([character.isalpha() for character in string.printable])
    # divide available character sequence into two successive text sections;
    # determine linear reconstruction weights on the first section
    # and evaluate generalization to previously unused representations on second section
    split = int(len(data) * 0.8)
    # retain separate sequences of vocabulary indices for fitting and evaluation;
    # initialize recurrent processing independently for both sections
    sections = (data[:split], data[split:])

    # collect reconstruction targets for both text sections;
    # retain one matrix of preceding word boundary occurrences, one vector of current word positions
    # and corresponding selection of valid alphabetic observations
    boundary_targets = []
    word_targets = []
    word_masks = []

    for section in sections:
        # retrieve alphabetic property associated with each observed vocabulary index;
        # -> resulting boolean vector identifies all positions occupied by letters
        alphabetic = letters[section]
        # identify word endings through transitions between successive character classes;
        # retain binary observation per sequence position;
        # initialize all positions as absent word boundaries before identifying transitions
        boundaries = torch.zeros_like(alphabetic)
        # compare each preceding character with its immediate successor;
        # identify positions at which an alphabetic character is followed by a non-alphabetic character;
        # assign observed word boundary to the first non-alphabetic position;
        # -> subsequent delimiters therefore do not introduce additional word endings
        boundaries[1:] = alphabetic[:-1] & ~alphabetic[1:]

        # collect sequence of binary observations per investigated character distance;
        # align each preceding word boundary with the representation at the current position
        columns = []

        for distance in distances:
            # shift selected boundary positions backwards by the investigated distance
            column = boundaries[start - distance:len(section) - distance]
            # retain occurrence or absence of a word ending
            columns.append(column)

        # stack aligned observations along the column axis;
        # each row represents one current sequence position and each column one investigated distance;
        # each entry represents presence or absence of a word boundary
        # at the corresponding distance from the current character
        boundary_targets.append(torch.stack(columns, dim=1).double())
        # assign each character its position within the current text section
        positions = torch.arange(len(section))
        # retain sequence position of each non-alphabetic character;
        # replace alphabetic positions by minus one -> excludes them from the identification of preceding delimiters
        delimiters = positions.masked_fill(alphabetic, -1)
        # determine greatest delimiter index observed up to each sequence position;
        # retain the position of the most recent non-alphabetic character
        # throughout the following continuous sequence of letters;
        # successive delimiters update starting reference of the following word
        last_delimiter = torch.cummax(delimiters, dim=0).values
        # subtract position of the most recent delimiter from current position;
        # obtain zero at each delimiter and successive positive integers
        # representing the position of each letter within the current word
        word_positions = positions - last_delimiter
        # retain alphabetic positions for which the beginning of the current word
        # can be determined from an observed preceding delimiter
        valid = alphabetic & (last_delimiter >= 0)
        # exclude initial context required for reconstructing preceding word boundaries;
        # align selection of valid alphabetic observations with representation matrices
        valid = valid[start:]
        word_masks.append(valid)
        # select observed word position of each retained alphabetic character
        word_targets.append(word_positions[start:][valid].double().unsqueeze(1))

    # initialize an additional language model with the architecture and initial parameters
    # of the reference model before its first parameter update
    with torch.random.fork_rng(devices=[]):
        # reproduce parameter initialization used at the beginning of the reference training run
        torch.manual_seed(1)
        # retain vocabulary size, hidden dimensionality, number of recurrent layers
        # and learned embedding dimensionality of the reference configuration
        untrained = LSTM(decoder.embedding.num_embeddings, decoder.hidden_size,
                         decoder.decoder.out_features, decoder.n_layers,
                         embedding_size=decoder.embedding.embedding_dim)
    # retain both networks in evaluation mode throughout the extraction of their representations
    untrained.eval()
    decoder.eval()
    # associate each representation with its corresponding source
    representations = {"character": None, "untrained": untrained, "trained": decoder}
    # collect the reconstruction results of both tasks in a common table
    results = []

    for name, model in representations.items():
        # report the representation currently examined
        print(f"Probing character representations | {name}", flush=True)
        # collect the representation matrices of the fitting and evaluation sections
        matrices = []

        for section in sections:
            if model is None:
                # represent each vocabulary index through a vector containing one active coordinate;
                # each coordinate corresponds to one possible character in the vocabulary;
                # the resulting representation contains the identity of the current character
                # independently of the characters preceding it
                sequence = torch.nn.functional.one_hot(section, num_classes=len(string.printable))
            else:
                # initialize the hidden states and cell states of all recurrent layers;
                # process the current text section independently of the preceding section
                state = model.init_hidden()
                # arrange the vocabulary indices in a matrix with one row per position
                # and one column representing the current character sequence
                indices = section.reshape(-1, 1)
                # replace each character index with the corresponding embedding vector;
                # retain the context independent representation of each successive character
                sequence = model.embedding(indices)
                # process the character embeddings;
                # obtain the hidden state of the final recurrent layer at every position;
                # retain the representations preceding the linear character decoder
                # to examine information accessible within the recurrent network itself
                sequence, _ = model.lstm(sequence, state)
                # -> obtain a matrix with one context dependent hidden vector per character position
                sequence = sequence.squeeze(1)
            # exclude the initial positions for which the longest investigated distance
            # does not permit the identification of a complete word boundary transition;
            # align each remaining representation with the corresponding reconstruction targets
            matrices.append(sequence[start:].double())

        # define the two reconstruction tasks through their respective string identifiers;
        # successively assign each identifier to the current task to select the corresponding
        # observations, reconstruction targets and evaluation procedure
        for task in ("word_boundary", "word_position"):
            if task == "word_boundary":
                # retain all available representations and the corresponding binary observations;
                # each target column represents the occurrence of a word ending
                # at one of the investigated character distances
                train_inputs, test_inputs = matrices
                train_targets, test_targets = boundary_targets
            else:
                # select only representations corresponding to valid alphabetic positions;
                # retain original sequence ordering of the selected representations;
                # associate each representation with the position of the current letter
                # within its corresponding word
                train_inputs = matrices[0][word_masks[0]]
                test_inputs = matrices[1][word_masks[1]]
                train_targets, test_targets = word_targets

            # average each representation coordinate across all selected fitting positions;
            # retain mean activation or character frequency per coordinate
            mean = train_inputs.mean(dim=0)
            # determine standard deviation of each coordinate around its corresponding mean
            std = train_inputs.std(dim=0, correction=0)
            # replace zero standard deviations of constant coordinates by one
            std[std == 0] = 1
            # center and scale each representation coordinate using its corresponding mean and standard deviation;
            # -> common scale for regularizing reconstruction weights
            train_inputs = (train_inputs - mean) / std
            # transform evaluation representations
            test_inputs = (test_inputs - mean) / std
            # average each target column across all fitting positions;
            # -> obtain word boundary frequency at each distance or the mean position within a word
            target_mean = train_targets.mean(dim=0)
            # subtract the corresponding target mean from each observed value
            centered_targets = train_targets - target_mean

            # multiply each representation column by every representation column
            # and sum the products across all fitting positions;
            # each entry of the resulting square matrix contains the summed cross-products
            # of the corresponding pair of standardized coordinates
            gram = train_inputs.T @ train_inputs
            # multiply each representation column by each centered target column
            # and sum the products across all fitting positions;
            # each entry measures the joint variation of one coordinate and one reconstruction target
            cross_products = train_inputs.T @ centered_targets
            # construct identity matrix with one row and column per representation coordinate;
            # its diagonal entries specify a ridge penalty of one for each reconstruction weight
            regularization = torch.eye(gram.size(0), dtype=gram.dtype)
            # add the regularization matrix to the matrix of representation cross-products;
            # solve the resulting system of linear equations jointly for all target columns;
            # each row of the weight matrix corresponds to one representation coordinate
            # and each column to one reconstruction target
            weights = torch.linalg.solve(gram + regularization, cross_products)
            # multiply each evaluation representation by each column of reconstruction weights
            # and sum the products across its coordinates;
            # each entry represents the estimated deviation from the corresponding fitting target mean
            scores = test_inputs @ weights

            # evaluate reconstruction of word boundaries independently for each character distance
            if task == "word_boundary":
                # identify estimates exceeding the corresponding fitting word boundary frequency;
                # each boolean entry indicates a predicted boundary at the corresponding distance
                predictions = scores > 0
                # identify entries of the target matrix representing observed word boundaries
                positive = test_targets == 1
                # identify entries of the target matrix representing their absence
                negative = test_targets == 0
                # select predicted boundaries coinciding with observed boundaries;
                # divide their number by the total number of observed boundaries in each column;
                # -> obtain proportion of correctly reconstructed word boundaries per distance
                sensitivity = (predictions & positive).sum(dim=0) / positive.sum(dim=0)
                # invert predicted boundary assignments and select correctly predicted absences;
                # divide their number by total number of observed absences in each column;
                # -> obtain proportion of correctly reconstructed non-boundary positions per distance
                specificity = (~predictions & negative).sum(dim=0) / negative.sum(dim=0)
                # average both class-specific reconstruction rates at each distance
                balanced_accuracy = (sensitivity + specificity) / 2
                # pair each investigated character distance with its corresponding balanced accuracy
                for distance, accuracy in zip(distances, balanced_accuracy):
                    # append one observation per representation and character distance
                    results.append({
                        "representation": name,
                        "task": task,
                        "distance": distance,
                        "balanced_accuracy": accuracy.item(),
                        "r_squared": None
                    })
            # evaluate reconstruction of numerical positions within continuous sequences of letters
            else:
                # add mean fitting word position to each estimated deviation;
                # -> obtain continuous estimate of the position of each evaluated letter within its word
                predictions = scores + target_mean
                # subtract each estimated word position from its observed value;
                # sum squared deviations to obtain total reconstruction error of the linear probe
                residual = (test_targets - predictions).square().sum()
                # subtract mean evaluation word position from each observed position;
                # sum squared deviations to obtain the error of predicting this mean for every letter
                total = (test_targets - test_targets.mean()).square().sum()
                # determine the reduction in squared error relative to predicting the evaluation mean
                r_squared = 1 - residual / total
                # append scalar coefficient of determination for the current representation
                results.append({
                    "representation": name,
                    "task": task,
                    "distance": None,
                    "balanced_accuracy": None,
                    "r_squared": r_squared.item()
                })

    # combine reconstruction results of all three representations in common table;
    # identify observations by their representation, reconstructed property and character distance
    # to replace corresponding observations when repeating the analysis
    results_path = save_results("probing.csv", results, ("representation", "task", "distance"))
    # report the location of the completed representation analysis
    print(f"Probing results saved to {results_path}", flush=True)
    # -> supply the collected observations and their storage location directly to the visualization
    plot_probing(results, results_path)
    ##########################################################################


def plot_probing(results, results_path):
    ############################ STUDENT SOLUTION ############################
    # visualize the reconstruction of preceding word boundaries and current word positions
    # from the three examined character representations;
    # results contains the numerical observations of both reconstruction tasks;
    # results_path identifies their corresponding storage location

    # associate each representation identifier with a descriptive label and color
    representations = {"character": ("Current Character", "tab:blue"), "untrained": ("Untrained LSTM", "tab:orange"),
                       "trained": ("Trained LSTM", "tab:green")}
    # initialize two coordinate systems within a common figure
    fig, (boundary_ax, word_ax) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.5, 1]})
    # select character distances investigated during word boundary reconstruction;
    # remove repeated distances across representations and arrange them in ascending order
    distances = sorted({row["distance"] for row in results if row["task"] == "word_boundary"})

    # collect descriptive labels, colors and scores for both figures
    labels = []
    colors = []
    scores = []

    # initialize lower observed accuracy at the maximum possible value;
    # successively retain the lowest measurement across all reconstruction curves
    minimum_accuracy = 1.0
    # retrieve each representation identifier together with its descriptive label and color;
    # select and associate the corresponding observations of both reconstruction tasks
    for name, (label, color) in representations.items():
        # select word boundary reconstruction results of the current representation;
        # arrange character distances and corresponding balanced accuracies in ascending order
        observations = sorted((row["distance"], row["balanced_accuracy"]) for row in results
                              if row["representation"] == name and row["task"] == "word_boundary")
        # separate character distances and corresponding reconstruction accuracies;
        # each pair of entries at the same index determines one point of the reconstruction curve
        positions, accuracies = zip(*observations)
        # compare lowest accuracy of the current representation with the previously retained minimum;
        # -> preserve lowest observed reconstruction accuracy across all representations
        minimum_accuracy = min(minimum_accuracy, min(accuracies))
        # connect successive reconstruction accuracies of the current representation;
        # identify individual measurements through markers and the corresponding curve through its label
        boundary_ax.plot(positions, accuracies, marker="o", markersize=4, linewidth=1.5, label=label, color=color)
        # select the single word position reconstruction result of the current representation
        score = next(row["r_squared"] for row in results
                     if row["representation"] == name and row["task"] == "word_position")

        # retain descriptive label, color and coefficient
        labels.append(label)
        colors.append(color)
        scores.append(score)

    # represent accessibility of preceding word boundaries across successive character distances;
    # retain actual distances between the investigated sequence positions;
    boundary_ax.set_title("Word Boundary Reconstruction")
    boundary_ax.set_xlabel("Character Distance")
    boundary_ax.set_ylabel("Balanced Accuracy")
    boundary_ax.set_xticks(distances)
    # retain a lower limit below the expected chance level
    boundary_ax.set_ylim(max(0.0, min(0.45, minimum_accuracy - 0.05)), 1.05)
    # indicate expected balanced accuracy of predictions independent of the target;
    # retain a common reference for evaluating reconstruction across all distances
    boundary_ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance Level")
    boundary_ax.legend()
    boundary_ax.grid(alpha=0.25)

    # compare reconstruction of current word positions across the three representations;
    # associate each representation with one bar reflecting its reconstruction performance
    # assign successive horizontal positions to the examined representations;
    # determine each bar height through the corresponding coefficient
    bars = word_ax.bar(range(len(scores)), scores, color=colors, width=0.65)
    word_ax.set_title("Within-Word Position Reconstruction")
    word_ax.set_ylabel(r"Coefficient of Determination ($R^2$)")
    # associate each horizontal position with its corresponding representation label
    word_ax.set_xticks(range(len(labels)), [label.replace(" ", "\n") for label in labels])
    word_ax.axhline(0, color="gray", linewidth=1)
    word_ax.set_ylim(min(0.0, min(scores)) - 0.10, 1.10)
    word_ax.bar_label(bars, fmt="%.3f", padding=3)
    word_ax.set_axisbelow(True)
    word_ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    figure_path = results_path.with_suffix(".png")
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # report location of the completed visualization
    print(f"Probing figure saved to {figure_path}", flush=True)
    ##########################################################################
