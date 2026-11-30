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


def make_parser():
    """
    Maakt de command-lineargumenten aan.
    """

    parser = argparse.ArgumentParser(description="Lees een tekstbestand in en maak een BPE-encoding.")
    parser.add_argument("input", help="Het tekstbestand dat gecodeerd moet worden")
    parser.add_argument("--train", required=True, help="Bestand waarin de encoding wordt opgeslagen")
    parser.add_argument("--vocab-size", type=int, default=300, help="Maximaal aantal tokens")
    parser.add_argument("--min-frequency", type=int, default=2, help="Minimale frequentie van een paar")

    return parser


def make_encoding(input_file, vocab_size, min_frequency):
    """
    Leest het tekstbestand in en maakt de BPE-encoding.
    """
    text = read_text(input_file)
    merges = train_bpe(text, vocab_size = vocab_size, min_frequency = min_frequency)
    return merges


def write_encoding(merges, output_file):
    """
    Slaat de gemaakte BPE encoding op in een bestand.
    """

    encoding = {"merges": merges}

    with open(output_file, "w",encoding = "utf-8") as file:
        json.dump(encoding, file)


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
    parser = make_parser()
    args = parser.parse_args()
    merges = make_encoding(args.input, args.vocab_size, args.min_frequency)
    write_encoding(merges, args.train)

    if args.decode:
        encoding = write_encoding(args.train)
        tokens = load_tokens(args.input)
        text = decode_bpe(tokens, encoding["merges"])
        save_text(text, args.output)

    else:
        text = read_text(args.input)
        merges = train_bpe(text, args.vocab_size, args.min_frequency)
        write_encoding(merges, args.train)

        tokens = apply_bpe_encoding(text, merges)
        save_tokens(tokens, args.output)


if __name__ == "__main__":
    main()
