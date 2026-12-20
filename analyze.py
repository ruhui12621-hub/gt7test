import csv
from itertools import groupby

def read(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            yield (float(row['elapsed_s']), float(row['offset_px']) if row['offset_px'] else None,
                   int(row['steer']), int(row['throttle']))

def metrics(rows):
    n = len(rows)
    missing = sum(x is None for _, x, _, _ in rows)
    jumps = sum(abs(a[2]-b[2]) > 12000 for a,b in zip(rows,rows[1:]))
    wide = sum(x is not None and abs(x)>150 for _,x,_,_ in rows)
    return n, missing, wide, jumps

if __name__ == '__main__':
    import sys
    rows = list(read(sys.argv[1] if len(sys.argv)>1 else 'baseline.csv'))
    print('start_s samples missing wide large_changes')
    for t, group in groupby(rows, key=lambda r:int(r[0]//30)*30):
        print(t, *metrics(list(group)))
    print('all', *metrics(rows))
