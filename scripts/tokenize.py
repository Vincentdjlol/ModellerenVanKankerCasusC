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
    parser.add_argument("--train", action="store_true", help="Bestand waarin de encoding wordt opgeslagen")
    parser.add_argument("--vocab-size", type=int, default=300, help="Maximaal aantal tokens")
    parser.add_argument("--min-frequency", type=int, default=2, help="Minimale frequentie van een paar")
    parser.add_argument("--encode", action="store_true", help="Zet tekst om naar tokens")
    parser.add_argument("--decode", action="store_true", help="Zet tokens terug om naar tekst")
    parser.add_argument("--output", help="Bestand waarin het resultaat wordt opgeslagen")
    parser.add_argument("--encoding", help="Bestaand encodingbestand om te gebruiken")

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
    Slaat de tokens op in een .tok-bestand.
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

def load_encoding(input_file):
    """
    Leest een bestaande BPE-encoding in.
    """
    with open(input_file, "r", encoding="utf-8") as file:
        encoding = json.load(file)

    return encoding


def train_encoding(input_file, output_file, vocab_size, min_frequency):
    """
    Maakt een nieuwe BPE-encoding en slaat deze op.
    """
    merges = make_encoding(input_file, vocab_size, min_frequency)
    write_encoding(merges, output_file)


def encode_text(input_file, encoding_file, output_file):
    """
    Zet tekst om naar tokens met een bestaande BPE-encoding.
    """
    text = read_text(input_file)
    encoding = load_encoding(encoding_file)
    tokens = apply_bpe_encoding(text, encoding["merges"])
    save_tokens(tokens, output_file)


def decode_text(input_file, encoding_file, output_file):
    """
    Zet tokens terug om naar leesbare tekst.
    """
    tokens = load_tokens(input_file)
    encoding = load_encoding(encoding_file)
    text = decode_bpe(tokens, encoding["merges"])
    save_text(text, output_file)


def main():
    """
    De main die alles aanroept.
    """
    parser = make_parser()
    args = parser.parse_args()

    if args.train:
        train_encoding(args.input, args.output, args.vocab_size, args.min_frequency)
    elif args.encode:
        encode_text(args.input, args.encoding, args.output)
    elif args.decode:
        decode_text(args.input, args.encoding, args.output)


if __name__ == "__main__":
    main()