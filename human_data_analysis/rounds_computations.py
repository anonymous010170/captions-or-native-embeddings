import numpy as np
from itertools import combinations
def knn_indices(D, k):
    """
    Returns list of sets: one set of k nearest neighbors per item.
    Assumes D is a distance matrix (NxN), lower = closer.
    """
    n = D.shape[0]
    idx_sets = []
    
    for i in range(n):
        nn = np.argsort(D[i])  # ascending distances
        nn = nn[nn != i]       # remove self
        idx_sets.append(set(nn[:k]))
    
    return idx_sets


def jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def model_disagreement_ranking(D_models, k):
    """
    D_models: dict like {
        "Jina": D_jina,
        "OpenCLIP": D_openclip,
        ...
    }
    
    Returns:
        list of (idx, disagreement_score), sorted descending
    """
    model_names = list(D_models.keys())
    knn = {m: knn_indices(D_models[m], k) for m in model_names}
    
    n = len(next(iter(knn.values())))
    scores = []
    
    for i in range(n):
        sims = []
        
        for m1, m2 in combinations(model_names, 2):
            sims.append(jaccard(knn[m1][i], knn[m2][i]))
        
        avg_sim = np.mean(sims)
        disagreement = 1 - avg_sim
        
        scores.append((i, disagreement))
    
    return sorted(scores, key=lambda x: x[1], reverse=True)
    
import itertools
import math
from ortools.sat.python import cp_model

def exact_min_rounds(candidate_set, k, m, time_limit_s=60):
    """
    Finds the exact minimum number of rounds (k-subsets, with repetition allowed)
    such that every pair of candidates co-occurs in at least m rounds.

    Returns: (rounds, total_rounds, lower_bound)
        rounds: list of tuples - the chosen k-subsets, expanded by multiplicity
    """
    candidates = sorted(candidate_set)
    v = len(candidates)
    if k > v:
        raise ValueError("k cannot exceed size of candidate set")

    all_subsets = list(itertools.combinations(candidates, k))
    pairs = list(itertools.combinations(candidates, 2))

    # which subsets cover which pair
    subsets_covering_pair = {p: [] for p in pairs}
    for idx, S in enumerate(all_subsets):
        for p in itertools.combinations(S, 2):
            subsets_covering_pair[p].append(idx)

    lb = math.ceil(m * math.comb(v, 2) / math.comb(k, 2))

    model = cp_model.CpModel()

    # x[idx] = number of times subset idx is used this round-multiset
    # upper bound per subset: at most m * something reasonable; m is safe upper bound
    max_use = m  # a single subset never needs to be used more than m times
    x = [model.NewIntVar(0, max_use, f"x_{i}") for i in range(len(all_subsets))]

    # coverage constraints
    for p in pairs:
        model.Add(sum(x[i] for i in subsets_covering_pair[p]) >= m)

    # objective: minimize total rounds used
    total_rounds = model.NewIntVar(lb, m * math.comb(v, 2), "total_rounds")
    model.Add(total_rounds == sum(x))
    model.Minimize(total_rounds)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("No solution found within time limit")

    rounds = []
    for i, S in enumerate(all_subsets):
        count = solver.Value(x[i])
        rounds.extend([S] * count)

    is_optimal = (status == cp_model.OPTIMAL)
    return rounds, len(rounds), lb, is_optimal


def verify_design(rounds, candidate_set, m):
    from collections import defaultdict
    counts = defaultdict(int)
    for r in rounds:
        for pair in itertools.combinations(sorted(r), 2):
            counts[pair] += 1
    all_pairs = itertools.combinations(sorted(candidate_set), 2)
    return all(counts[p] >= m for p in all_pairs), counts

