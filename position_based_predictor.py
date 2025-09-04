from collections import Counter
from typing import List, Tuple, Dict
from predictor_base import BasePredictor
import itertools
import heapq


class PositionBasedPredictor(BasePredictor):
    def __init__(self, ranges: List[Tuple[int, int]]):
        self.ranges = ranges
        self.sequences = []
        self.probabilities = {}

    def load_sequences(self, sequences: List[List[int]]) -> None:
        self.sequences = sequences

    def compute_probabilities(self) -> None:
        counts = [Counter() for _ in range(6)]
        total = [0] * 6
        for seq in self.sequences:
            for i, num in enumerate(seq):
                counts[i][num] += 1
                total[i] += 1
        self.probabilities = {
            i: {num: cnt / total[i] for num, cnt in counts[i].items()}
            for i in range(6)
        }

    def get_top_numbers(self, n: int) -> Dict[int, List[Tuple[int, float]]]:
        return {
            i: sorted(probs.items(), key=lambda x: x[1], reverse=True)[:n]
            for i, probs in self.probabilities.items()
        }

    def most_probable_sequence(self) -> List[int]:
        return [
            max(self.probabilities[i].items(), key=lambda x: x[1])[0]
            for i in range(6)
        ]

    def get_top_sequences(self, n: int) -> List[Tuple[List[int], float]]:
        # Take top-N candidates from each position
        candidate_lists = [
            sorted(probs.items(), key=lambda x: x[1], reverse=True)[:n]
            for probs in self.probabilities.values()
        ]

        # Generate combinations
        heap = []
        for combo in itertools.product(*candidate_lists):
            seq = [num for num, _ in combo]
            prob = 1.0
            for _, p in combo:
                prob *= p
            if len(set(seq[:5])) < 5:  # enforce no duplicates in first 5
                continue
            if len(heap) < n:
                heapq.heappush(heap, (prob, seq))
            else:
                heapq.heappushpop(heap, (prob, seq))

        # Sort highest probability first
        return [(seq, prob) for prob, seq in sorted(heap, key=lambda x: -x[0])]

    def sequence_exists(self, sequence: List[int]) -> bool:
        return sequence in self.sequences