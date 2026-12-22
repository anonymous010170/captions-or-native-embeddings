
from stimuli_utils import (
    StimuliDataset,
    compute_most_discordants,
    top_k_closest,
    symmetric_ndcg,
)

dataset_subsets = [
    ("Animate", "Object"),
    ("Inanimate", "Object"),
    ("Indoor", "Scene"),
    ("Outdoor", "Scene"),
]

k = 4
results = []

for subset1, subset2 in dataset_subsets:
    print(f"Processing {subset1} / {subset2}...", flush=True)

    sd = StimuliDataset(subset1=subset1, subset2=subset2)
    D_jinav4 = sd.jinav4_image_cosine_distances(force_reembed=False)

    results.append(D_jinav4)

print("All subsets processed.", flush=True)
