from collections import Counter
from typing import List, Tuple, Dict
from predictor_base import BasePredictor


class GlobalFrequencyPredictor(BasePredictor):
    """
    Predictor where positions 1–5 use combined global probabilities (regardless of position),
    and position 6 is independent.
    """

    def __init__(self, ranges: List[range]):
        self.ranges = ranges
        self.sequences: List[List[int]] = []
        self.probabilities: Dict[int, Dict[int, float]] = {}
        self.global_probs: Dict[int, float] = {}

    def load_sequences(self, sequences: List[List[int]]) -> None:
        self.sequences = sequences

    def compute_probabilities(self) -> None:
        # Count numbers in positions 1-5 (global)
        first_five_counts = Counter()
        sixth_counts = Counter()

        for seq in self.sequences:
            for num in seq[:5]:
                first_five_counts[num] += 1
            sixth_counts[seq[5]] += 1

        total_first_five = sum(first_five_counts.values())
        total_sixth = sum(sixth_counts.values())

        # Global probabilities for positions 1-5
        domain_1to5 = set()
        for r in self.ranges[:5]:
            domain_1to5.update(r)
        if total_first_five > 0:
            self.global_probs = {
                num: first_five_counts.get(num, 0) / total_first_five
                for num in sorted(domain_1to5)
            }
        else:
            self.global_probs = {num: 0.0 for num in sorted(domain_1to5)}

        # Probabilities for position 6
        domain_6 = set(self.ranges[5])
        if total_sixth > 0:
            sixth_probs = {
                num: sixth_counts.get(num, 0) / total_sixth
                for num in sorted(domain_6)
            }
        else:
            sixth_probs = {num: 0.0 for num in sorted(domain_6)}

        # Assign to self.probabilities
        self.probabilities = {i: dict(self.global_probs) for i in range(5)}
        self.probabilities[5] = sixth_probs

    def get_top_numbers(self, n: int) -> Dict[int, List[Tuple[int, float]]]:
        return {
            i: sorted(probs.items(), key=lambda x: -x[1])[:n]
            for i, probs in self.probabilities.items()
        }

    def most_probable_sequence(self) -> List[int]:
        # Pick top 5 numbers globally for positions 1-5
        top_five = sorted(
            [num for num, _ in sorted(self.global_probs.items(), key=lambda x: -x[1])[:5]]
        )
        # Top number for position 6
        sixth = max(self.probabilities[5].items(), key=lambda x: x[1])[0]
        return top_five + [sixth]

    def get_top_sequences(self, n: int) -> List[Tuple[List[int], float]]:
        # Top 5 numbers for positions 1-5
        top_five = sorted(
            [num for num, _ in sorted(self.global_probs.items(), key=lambda x: -x[1])[:5]]
        )
        # Top-N candidates for position 6
        sixth_top = sorted(
            self.probabilities[5].items(), key=lambda x: -x[1]
        )[:n]

        results = []
        for sixth, p6 in sixth_top:
            seq = top_five + [sixth]
            prob = 1.0
            for num in top_five:
                prob *= self.global_probs[num]
            prob *= p6
            results.append((seq, prob))

        # Sort top sequences by probability descending
        results.sort(key=lambda x: -x[1])
        return results[:n]

    def sequence_exists(self, sequence: List[int]) -> bool:
        return sequence in self.sequences