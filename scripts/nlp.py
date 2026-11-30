def get_pairs(tokens):
    """
    Telt hoe vaak elke opeenvolgende token voorkomt.
    """

    pairs = {}

    for i in range(len(tokens) - 1):
        pair = (tokens[i], tokens[i + 1])

        if pair in pairs:
            pairs[pair] += 1
        else:
            pairs[pair] = 1

    return pairs

def train_bpe(text, vocab_size=300, min_frequency=2):
    """
    Bepaalt een Byte Pair Encoding op basis van een tekst.

    Input:
    vocab_size: maximaal aantal verschillende tokens
    min_frequency: minimaal aantal voorkomens om een paar samen te voegen
    """

    tokens = list(text)
    merges = []

    while 256 + len(merges) < vocab_size:

        pairs = get_pairs(tokens)

        if len(pairs) == 0:
            break

        best_pair = max(pairs, key = pairs.get)
        if pairs[best_pair] < min_frequency:
            break

        new_token = 256 + len(merges)
        merges.append((best_pair, new_token))
        new_tokens = []
        i = 0

        while i < len(tokens):
            if i < len(tokens) - 1:
                if (tokens[i], tokens[i + 1]) == best_pair:
                    new_tokens.append(new_token)
                    i += 2
                    continue

            new_tokens.append(tokens[i])
            i += 1

        tokens = new_tokens

    return merges