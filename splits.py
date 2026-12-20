"""Report only complete transitions between successive map zones."""
import csv
import sys
from lemans import ZONES

def splits(rows):
    names = list(ZONES.values())
    prev = candidate = None
    start = None
    count = 0
    for row in rows:
        z = row['zone']
        if z != candidate:
            candidate, count, since = z, 0, float(row['elapsed_s'])
        count += 1
        if count != 3 or z == prev:
            continue
        if z not in names:
            prev = start = None
            continue
        adjacent = prev and names[(names.index(prev)+1)%len(names)] == z
        if adjacent and start is not None:
            yield prev, start, since-start
        start = since if adjacent else None
        prev = z

if __name__=='__main__':
    with open(sys.argv[1],newline='') as source:
        for name,t,duration in splits(csv.DictReader(source)):
            print(f'{name:22s} {t:8.2f} +{duration:.2f}s')
