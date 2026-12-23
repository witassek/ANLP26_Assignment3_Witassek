import unidecode
import string
import random
import time
import math
import torch
import csv
from pathlib import Path

CHUNK_LEN = 200
TRAIN_PATH = './data/dickens_train.txt'


def load_dataset(path):
    all_characters = string.printable
    n_characters = len(all_characters)

    file = unidecode.unidecode(open(path, 'r').read())
    return file


############################ STUDENT SOLUTION ############################
def random_chunk(data=None):
    # modified starter code to allow passing previously loaded and encoded training corpus;
    # reuse the same corpus across training updates to avoid repeatedly reading and normalizing the entire text

    # data contains vocabulary indices of all training characters in their original sequence order;
    # retain original loading procedure when no previously prepared corpus is supplied
    file = load_dataset(TRAIN_PATH) if data is None else data
    start_index = random.randint(0, len(file) - CHUNK_LEN - 1)
    end_index = start_index + CHUNK_LEN + 1
    return file[start_index:end_index]
##########################################################################


############################ STUDENT SOLUTION ############################
def char_tensor(strings):
    # modified starter code to replace repeated linear vocabulary searches with dictionary lookups
    # and individual tensor assignments with a single tensor construction to reduce encoding time

    # assign each vocabulary character its position in the ordered sequence of printable characters;
    # each dictionary key is a character and its value is the corresponding vocabulary index
    char_index = {character: index for index, character in enumerate(string.printable)}

    # replace each character with its vocabulary index while preserving the original sequence order;
    # each index selects the corresponding embedding row when used as input
    # and identifies the corresponding prediction column when used as target;
    # return a one-dimensional tensor of integer indices
    return torch.tensor([char_index[character] for character in strings], dtype=torch.long)
##########################################################################


############################ STUDENT SOLUTION ############################
def random_training_set(data=None):
    # modified starter code to derive both input and target from the same encoded character sequence;
    # avoid separately encoding overlapping subsequences and allocating two additional tensors per training update

    # select a contiguous section of the training corpus containing one additional character
    # to provide the observed continuation of the final input character
    chunk = random_chunk(data)
    # encode selected characters if the corpus has not already been converted to vocabulary indices;
    # both input and target subsequently refer to the same sequence of character indices
    if isinstance(chunk, str):
        chunk = char_tensor(chunk)
    # exclude final character to obtain the sequence of observed input characters;
    # each index selects the character embedding processed at the corresponding sequence position
    inp = chunk[:-1]
    # exclude first character to shift the sequence of observed characters by one position;
    # each index identifies the actual continuation of the context represented by the corresponding hidden state
    target = chunk[1:]

    # return two equally sized sequences of vocabulary indices offset by one character position;
    # each input index identifies current character and target index at the same position
    # identifies the immediately following character to be predicted
    return inp, target
##########################################################################


############################ STUDENT SOLUTION ############################
def full_training_set(data):
    # provide successive training sections covering all observed character transitions
    # of the encoded training corpus exactly once per epoch;
    # data contains vocabulary indices of all training characters in sequence order;
    # retain character order within individual training sections
    # and randomize the order in which these sections are supplied to train()

    # determine starting positions of successive training sections
    # by advancing through the encoded corpus in steps of the requested section length;
    # exclude the final character as a possible starting position
    # since no subsequent character is available as its prediction target;
    # each entry of the resulting list identifies the first input character
    # of one training section within the complete corpus
    start_positions = list(range(0, len(data) - 1, CHUNK_LEN))
    # randomly permute starting positions;
    # each training section therefore occurs exactly once within the current epoch
    # while successive parameter updates process sections in randomized order;
    # retains the original ordering of characters within each selected section
    random.shuffle(start_positions)

    # retrieve successive training sections in the order determined by the permutation;
    # construct the input and target sequences of each section immediately before training
    # to avoid storing separate collections of character sequences for the complete corpus
    for start_index in start_positions:
        # determine exclusive upper boundary of the current input sequence;
        # restrict the final boundary to the position of the last available target character
        # if the remaining number of character transitions is smaller than the requested section length
        end_index = min(start_index + CHUNK_LEN, len(data) - 1)
        # select consecutive vocabulary indices beginning at the current starting position;
        # each entry identifies the observed character supplied to the language model
        # at the corresponding position of the current training section
        inp = data[start_index:end_index]
        # shift both section boundaries by one character position;
        # each entry identifies the observed continuation of the corresponding input sequence;
        # the final target character of each section becomes the first input character
        # of the subsequent section in the original corpus order
        # -> retain transitions across adjacent section boundaries without repeating target positions
        target = data[start_index + 1:end_index + 1]
        # provide two equally sized tensor views referencing consecutive positions
        # of the same encoded character sequence;
        # suspend processing of the remaining starting positions until the next section is requested
        # -> one complete traversal supplies every available target position exactly once
        yield inp, target
###########################################################################


############################ STUDENT SOLUTION ############################
def save_results(filename, results, keys):
    # maintain a common results table for observations produced by different experimental functions;
    # filename identifies the table containing observations of the corresponding type;
    # results contains one dictionary per experimental observation
    # associating column names with their respective parameter values and evaluation results;
    # keys identifies the columns whose combined values uniquely determine one observation
    # -> retain existing observations while replacing repeated experimental conditions

    # associate supplied file name with the shared results directory;
    # create the directory if no preceding experiment has already initialized it
    results_path = Path("results") / filename
    results_path.parent.mkdir(exist_ok=True)
    # retrieve column names from the first experimental observation;
    # retain their original ordering for the subsequent representation of all observations
    columns = list(results[0])
    # associate each combination of identifying column values with its corresponding observation;
    # each dictionary entry represents one experimental condition and its corresponding table row
    observations = {}

    # retrieve previously stored observations
    if results_path.exists():
        # read each table row as a dictionary associating column names with stored values
        with results_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            # combine identifying column values of each existing observation into a tuple;
            # use the resulting tuple as dictionary key to retrieve the corresponding table row
            for row in reader:
                key = tuple(row[column] for column in keys)
                observations[key] = row

    # integrate newly obtained experimental observations into the existing results;
    # convert identifying values to strings to match the representation of previously read csv entries
    for row in results:
        # select the values of the identifying columns in their supplied order
        # and combine them into a common identifier of the experimental condition
        key = tuple("" if row[column] is None else str(row[column]) for column in keys)
        # replace the observation associated with an existing combination of identifying values
        # or append a new observation if the corresponding condition has not previously been evaluated
        # -> repeated executions retain one observation per experimental condition
        observations[key] = row

    # write combined observations to a temporary file before replacing the previous table;
    # preserve preceding results if writing the updated table is interrupted
    temporary = results_path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        # associate dictionary entries with their corresponding columns
        # and retain the common column order throughout the resulting table
        writer = csv.DictWriter(file, fieldnames=columns)
        # write column names followed by all previously retained and newly obtained observations
        writer.writeheader()
        writer.writerows(observations.values())
    # replace the preceding table with the successfully written collection of experimental results
    temporary.replace(results_path)
    # return location of the updated table
    return results_path
##########################################################################


def time_since(since):
    """
    A helper to print the amount of time passed.
    """
    s = time.time() - since
    m = math.floor(s / 60)
    s -= m * 60
    return '%dm %ds' % (m, s)
