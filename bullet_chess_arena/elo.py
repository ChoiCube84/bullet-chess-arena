import math


class EloSystem:
    def __init__(self, k_factor=32):
        self.k_factor = k_factor

    def expected_score(self, rating_a, rating_b):
        """
        Calculate expected score for player A against player B.
        """
        return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))

    def calculate_new_ratings(self, rating_a, rating_b, actual_score_a):
        """
        Calculate new ratings for both players.
        actual_score_a: 1.0 (win), 0.5 (draw), 0.0 (loss)
        """
        expected_a = self.expected_score(rating_a, rating_b)
        change_a = self.k_factor * (actual_score_a - expected_a)

        new_rating_a = rating_a + change_a
        new_rating_b = rating_b - change_a  # Zero-sum

        return new_rating_a, new_rating_b
