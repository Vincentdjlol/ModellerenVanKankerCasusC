import argparse
from nlp import get_pairs
from nlp import train_bpe

def read_text(input_file):
    """
    Leest een tekstbestand in en geeft de inhoud terug.
    """

    with open(input_file, "r") as file:
        text = file.read()

    return text


def main():
    parser = argparse.ArgumentParser(description="Lees een tekstbestand in.")
    parser.add_argument("input")

    args = parser.parse_args()
    text = read_text(args.input)

    print(text)

if __name__ == "__main__":
    main()