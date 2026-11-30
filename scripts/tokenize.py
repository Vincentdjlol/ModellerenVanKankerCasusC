import json
import argparse
from nlp import train_bpe, apply_bpe_encoding, decode_bpe


def read_text(input_file):
    """
    Leest een tekstbestand in en geeft de inhoud terug.
    """

    with open(input_file, "r", encoding = "utf-8") as file:
        text = file.read()

    return text


def save_encoding(merges, output_file):
    """
    Slaat de gemaakte BPE encoding op in een bestand.
    """

    encoding = {"merges": merges}

    with open(output_file, "w",encoding = "utf-8") as file:
        json.dump(encoding, file)


def load_encoding(encoding_file):
    """
    Leest bestaande BPE-encoding in.
    return: ....
    """
    with open(encoding_file, "r", encoding="UTF-8") as file:
        encoding = json.load(file)

    return encoding


def save_tokens(tokens, output_file):
    """

    :return:
    """
    # Functie krijgt tokens binnen, en zet dit weg in een .tok bestand
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(tokens, file)


def load_tokens(input_file):
    """
    Leest tokens uit een .tok-bestand.
    """
    with open(input_file, "r", encoding="utf-8") as file:
        tokens = json.load(file)

    return tokens


def save_text(text, output_file):
    """
    Slaat gedecodeerde tekst op in een .txt-bestand.
    """
    with open(output_file, "w", encoding="utf-8") as file:
        file.write(text)


def main():
    """
    main die alles aanroept
    """
    parser = argparse.ArgumentParser(description = "Lees een tekstbestand in en maak een BPE-encoding")

    parser.add_argument("input", help = "Het pad naar het tekstbestand")
    parser.add_argument("--train", required = True, help = "Bestand waarin de BPE-encoding wordt opgeslagen")
    parser.add_argument("--vocab-size", type = int, default = 300, help = "Maximaal aantal verschillende tokens met default 300")
    parser.add_argument("--min-frequency", type = int, default = 2, help = "Minimaal aantal voorkomens van een paar met default 2")
    parser.add_argument("--output", required=True, help="Bestand waarin de tokens worden opgeslagen")
    parser.add_argument("--decode", action="store_true", help="Decodeer een .tok-bestand")

    args = parser.parse_args()
    encoding = load_encoding(args.train)

    if args.decode:
        tokens = load_tokens(args.input)
        text = decode_bpe(tokens, encoding["merges"])
        save_text(text, args.output)

    else:
        text = read_text(args.input)
        merges = train_bpe(text, args.vocab_size, args.min_frequency)
        save_encoding(merges, args.train)

        tokens = apply_bpe_encoding(text, merges)
        save_tokens(tokens, args.output)


if __name__ == "__main__":
    main()
