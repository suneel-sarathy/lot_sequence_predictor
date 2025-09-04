from abc import ABC, abstractmethod
from typing import List, Tuple, Dict


class BasePredictor(ABC):
    """Abstract base class for number prediction algorithms."""

    @abstractmethod
    def load_sequences(self, sequences: List[List[int]]) -> None:
        pass

    @abstractmethod
    def compute_probabilities(self) -> None:
        pass

    @abstractmethod
    def get_top_numbers(self, n: int) -> Dict[int, List[Tuple[int, float]]]:
        pass

    @abstractmethod
    def most_probable_sequence(self) -> List[int]:
        pass

    @abstractmethod
    def get_top_sequences(self, n: int) -> List[Tuple[List[int], float]]:
        """Return top-n sequences with probabilities."""
        pass

    @abstractmethod
    def sequence_exists(self, sequence: List[int]) -> bool:
        pass