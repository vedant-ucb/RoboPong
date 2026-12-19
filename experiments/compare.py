"""Mean radial miss, weighting each shared target equally."""
import csv
from collections import defaultdict
from math import hypot
from pathlib import Path
from statistics import mean

groups = {key: defaultdict(list) for key in ('2', '3', '4')}
with Path(__file__).with_name('throws.csv').open() as stream:
    for row in csv.DictReader(stream):
        if row['experiment'] in groups:
            groups[row['experiment']][row['target']].append(
                hypot(float(row['downrange_mm']), float(row['left_mm'])))
shared = sorted(set.intersection(*(set(group) for group in groups.values())))
print('Shared targets', *shared)
for key, group in groups.items():
    error = mean(mean(group[target]) for target in shared)
    count = sum(len(group[target]) for target in shared)
    print(f'Experiment {key} ({count} throws) {error:.2f} mm')
