import json
import argparse
from nlp import train_bpe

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

def main():
    """
    main die alles aanroept
    """
    parser = argparse.ArgumentParser(description = "Lees een tekstbestand in en maak een BPE-encoding")
    parser.add_argument("input", help = "Het pad naar het tekstbestand")
    parser.add_argument("--train", required = True, help = "Bestand waarin de BPE-encoding wordt opgeslagen")
    parser.add_argument("--vocab-size", type = int, default = 300, help = "Maximaal aantal verschillende tokens met default 300")
    parser.add_argument("--min-frequency", type = int, default = 2, help = "Minimaal aantal voorkomens van een paar met default 2")

    args = parser.parse_args()
    text = read_text(args.input)
    merges = train_bpe(text, vocab_size = args.vocab_size, min_frequency = args.min_frequency)
    save_encoding(merges, args.train)

    print("Encoding opgeslagen:", args.train)
    print("Aantal verschillende tokens:", 256 + len(merges))

if __name__ == "__main__":
    main()