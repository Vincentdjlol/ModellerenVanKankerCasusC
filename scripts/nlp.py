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


def apply_bpe_encoding(text, merges):
    """
    Past een bestaande BPE-encoding toe op een tekst.
    Geeft een lijst met tokens terug.
    """
    tokens = list(text)

    for pair, new_token in merges:
        pair = tuple(pair)

        i = 0
        new_tokens = []

        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
                new_tokens.append(new_token)
                i += 2
                continue

            new_tokens.append(tokens[i])
            i += 1

        tokens = new_tokens

    return tokens


def decode_bpe(tokens, merges):
    """
    Zet BPE-tokens terug om naar leesbare tekst.
    """
    for pair, new_token in reversed(merges):
        pair = tuple(pair)
        decoded_tokens = []

        for token in tokens:
            if token == new_token:
                decoded_tokens.extend(pair)
            else:
                decoded_tokens.append(token)

        tokens = decoded_tokens

    return "".join(tokens)
