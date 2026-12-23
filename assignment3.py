import argparse
from language_model import custom_train
from extensions import feature_configurations
from utils import TRAIN_PATH, char_tensor, load_dataset


def main():
    parser = argparse.ArgumentParser(
        description='Train LSTM'
    )

    parser.add_argument(
        '--default_train', dest='default_train',
        help='Train LSTM with default hyperparameter',
        action='store_true'
    )

    parser.add_argument(
        '--custom_train', dest='custom_train',
        help='Train LSTM while tuning hyperparameter',
        action='store_true'
    )

    parser.add_argument(
        '--plot_loss', dest='plot_loss',
        help='Plot losses chart with different learning rates',
        action='store_true'
    )

    parser.add_argument(
        '--diff_temp', dest='diff_temp',
        help='Generate strings by using different temperature',
        action='store_true'
    )

    # allow interrupted training runs to continue from their most recent checkpoint
    # and reuse completed models when repeating corresponding experiments;
    # determines the matching checkpoint from the supplied hyperparameter configuration
    parser.add_argument(
        '--resume', dest='resume',
        help='Resume interrupted training runs and reuse completed models',
        action='store_true'
    )

    # extend the best performing hyperparameter configuration
    # to three complete traversals of the training corpus
    # and compare the resulting model with its previously trained reference configuration
    parser.add_argument(
        '--full_train', dest='full_train',
        help='Compare random section training with three complete corpus traversals',
        action='store_true'
    )

    # compare the default learned character representations with additional explicit properties,
    # equally sized learned representations and permuted property assignments;
    # retain recurrent architecture and training procedure across the resulting configurations
    parser.add_argument(
        '--feature_eng', dest='feature_eng',
        help='Compare learned and explicitly encoded character representations',
        action='store_true'
    )

    # enable the reconstruction of preceding word boundaries and current word positions;
    # compare the accessibility of both properties across the current character identity
    # and the recurrent representations before and after language model training
    parser.add_argument(
        '--probing', dest='probing',
        help='Probe recurrent representations for word boundaries and within-word positions',
        action='store_true'
    )

    args = parser.parse_args()

    ############################ STUDENT SOLUTION ############################
    # define the default architectural parameters and training procedure shared by the experiments;
    # each dictionary entry associates one parameter with its corresponding value;
    # retain 3000 parameter updates with two recurrent layers of 128 hidden units,
    # a learning rate of 0.005 and a loss averaging interval of ten updates

    # explicitly retain the original dimensionality of the learned character embeddings;
    # use this dimensionality to derive the extended input representations
    # independently of the dimensionality of the recurrent hidden states
    default = dict(n_layers=2, hidden_size=128, lr=0.005, n_epochs=3000, plot_every=10, embedding_size=128)
    # associate each experimental configuration with a unique identifier;
    # copy the default parameter values and replace only those determining the current comparison;
    # retain the same identifiers across training, evaluation and text generation
    # independently of the order in which the configurations are processed
    configurations = {
        # combine three hidden state dimensionalities with one and two recurrent layers;
        # retain the default learning rate across all six resulting configurations
        # to examine the effects of recurrent representation size and network depth
        # under the same optimization settings
        "A1": dict(default, n_layers=1, hidden_size=64),
        "A2": dict(default, n_layers=1),
        "A3": dict(default, n_layers=1, hidden_size=256),
        "A4": dict(default, hidden_size=64),
        "A5": default,
        "A6": dict(default, hidden_size=256),
        # extend comparisons with two additional learning rates;
        # retain the default hidden state dimensionality and number of recurrent layers
        # to isolate the effect of the learning rate on the same model architecture
        "A7": dict(default, lr=0.00125),
        "A8": dict(default, lr=0.020)
    }

    # determine all model configurations required by the selected experiments
    # before initializing and training the corresponding language models;
    # use configuration identifiers as dictionary keys to retain a single occurrence
    # of each model independently of how many experimental tasks require its training

    # include all eight configurations when comparing architectural parameters and learning rates;
    # otherwise initialize an empty dictionary for the individually requested experiments;
    # retain the original configuration definitions independently of the current selection
    selected = configurations.copy() if args.custom_train else {}

    # determine whether independent training, temperature comparison
    # or representation analysis requires the default language model
    if args.default_train or args.diff_temp or args.probing:
        # retain the reference configuration under its original identifiers
        selected["A5"] = configurations["A5"]
    # select configurations sharing the same architecture at different learning rates;
    # retain the default model together with the lower and higher learning rate configurations
    # to examine the influence of the learning rate on the development of the training loss
    if args.plot_loss:
        for name in ("A7", "A5", "A8"):
            selected[name] = configurations[name]
    # compare the original training procedure with three complete corpus traversals;
    # retain the architecture and learning rate of the previously best performing model;
    # copy the reference configuration and extend its training procedure
    # without modifying the original hyperparameter dictionary
    if args.full_train:
        selected["A6"] = configurations["A6"]
        selected["A9"] = {**configurations["A6"], "full_epochs": 3}
    # retain the default model A5 as the reference for comparing character representations;
    # reuse its original configuration identifier to prevent repeating the same training procedure
    # and storing a duplicate observation under a separate reference identifier
    if args.feature_eng:
        selected["A5"] = configurations["A5"]
        # construct the fixed feature matrix and derive the three additional configurations;
        # each returned dictionary entry associates one experimental identifier
        # with the corresponding parameters and optional matrix of character properties;
        # extend the selected experiments while retaining the default recurrent architecture
        # and optimization settings across all four character representations
        selected.update(feature_configurations(configurations["A5"]))
    # terminate execution if no experimental task requires a trained model
    if not selected:
        return

    # load and normalize the complete training corpus and replace each character with its vocabulary index;
    # retain the resulting one-dimensional tensor across all training configurations
    # to avoid repeatedly loading and encoding the same text
    data = char_tensor(load_dataset(TRAIN_PATH))
    # initialize empty character sequence for experiments requiring only training data
    test_data = ""
    # determine whether predictive evaluation, text generation or representation analysis
    # requires access to the extended test corpus
    if args.custom_train or args.full_train or args.diff_temp or args.feature_eng or args.probing:
        # load and normalize the complete test corpus once;
        # retain original character sequence for selecting the generation context
        # and the subsequent encoding of evaluation and reconstruction observations
        test_data = load_dataset('./data/dickens_test_large.txt')
    # train each selected configuration once and immediately perform its requested experimental tasks;
    # supply the common training and test sequences together with the selected command line arguments
    # to reuse learned parameters and recorded losses throughout the corresponding comparisons
    custom_train(selected, data, test_data, args)
    ##########################################################################


if __name__ == "__main__":
    main()
