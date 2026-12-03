import numpy as np
from scipy.stats import poisson

def generate_scoreline_markets(expected_home_goals, expected_away_goals, max_goals=6):
    """
    Uses Poisson distribution to calculate probabilities for scorelines and BTTS.
    """
    home_probs = [poisson.pmf(i, expected_home_goals) for i in range(max_goals + 1)]
    away_probs = [poisson.pmf(i, expected_away_goals) for i in range(max_goals + 1)]

    btts_prob = 0.0
    score_matrix = {}

    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            prob = home_probs[h] * away_probs[a]
            score_matrix[f"{h}-{a}"] = round(prob * 100, 2)
            
            if h > 0 and a > 0:
                btts_prob += prob

    top_scores = sorted(score_matrix.items(), key=lambda x: x[1], reverse=True)[:3]
    over_1_5 = sum(prob for score, prob in score_matrix.items() if sum(map(int, score.split('-'))) > 1.5)
    over_3_5 = sum(prob for score, prob in score_matrix.items() if sum(map(int, score.split('-'))) > 3.5)

    return {
        "BTTS Yes": round(btts_prob * 100, 1),
        "BTTS No": round((1 - btts_prob) * 100, 1),
        "Over 1.5 Goals": round(over_1_5, 1),
        "Over 3.5 Goals": round(over_3_5, 1),
        "Top 3 Exact Scores": ", ".join([f"{s} ({p}%)" for s, p in top_scores])
    }