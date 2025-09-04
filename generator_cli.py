# cli.py
# ===========================
import argparse
import csv
import os
from collections import Counter

from position_based_predictor import PositionBasedPredictor
from global_frequency_predictor import GlobalFrequencyPredictor
import config

OUTPUT_DIR = "outputs"
INPUT_DIR = "inputs"

def read_sequences(input_file: str):
    sequences = []
    in_path = os.path.join(INPUT_DIR, input_file)
    with open(in_path, "r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            sequences.append([int(x.strip()) for x in row])
    return sequences


def write_output(output_file: str, content: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, output_file)
    with open(out_path, "w") as f:
        f.write(content)
    print(f"[INFO] Results written to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Number Prediction Game")
    parser.add_argument("--input_file", help="Path to CSV file with sequences")
    parser.add_argument(
        "--algorithm",
        choices=["position", "global"],
        default="position",
        help="Prediction algorithm to use",
    )
    parser.add_argument(
        "--top_n", type=int, default=config.TOP_N, help="Number of top results to display"
    )
    parser.add_argument(
        "--output_file", type=str, default="results.txt", help="Output file name"
    )
    parser.add_argument(
        "--top_input",
        type=int,
        default=None,
        help="Use only the top N most frequent sequences from the input CSV for predictions",
    )
    args = parser.parse_args()

    # Read input
    sequences = read_sequences(args.input_file)
    # Optionally limit to top-N sequences from input
    if args.top_input:
        seq_counts = Counter(tuple(seq) for seq in sequences)
        top_sequences = [list(seq) for seq, _ in seq_counts.most_common(args.top_input)]
        sequences = top_sequences

    # Choose algorithm
    if args.algorithm == "position":
        predictor = PositionBasedPredictor(config.RANGES)
    else:
        predictor = GlobalFrequencyPredictor(config.RANGES)

    # Run prediction
    predictor.load_sequences(sequences)
    predictor.compute_probabilities()
    top_numbers = predictor.get_top_numbers(args.top_n)
    most_probable = predictor.most_probable_sequence()
    exists = predictor.sequence_exists(most_probable)

    # Prepare output
    lines = [f"Algorithm: {args.algorithm}", "\nTop numbers per position:"]
    for pos, nums in top_numbers.items():
        lines.append(f"  Position {pos + 1}: {nums}")
    lines.append(f"\nMost probable sequence: {most_probable}")
    lines.append(f"Sequence exists in input: {exists}")

    content = "\n".join(lines)

    # Print & save
    print(content)

    top_sequences = predictor.get_top_sequences(args.top_n)
    lines = ["\nTop sequences:"]
    for seq, prob in top_sequences:
        lines.append(f"  {seq} (p={prob:.6f})")

    content = "\n".join(lines)

    # Print & save
    print(content)
    write_output(args.output_file, content)


if __name__ == "__main__":
    main()