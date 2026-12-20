# Approximate 960x540 HUD coordinates. First point is the timing line.
import math
from statistics import median

PATH = [(804,45),(804,34),(810,25),(823,17),(831,25),(838,46),(841,55),
        (846,69),(849,79),(854,94),(856,122),(839,117),(820,105),(815,104),
        (806,80),(809,74),(805,66),(807,57),(804,45)]
# Pilot zones, not official sectors. Each entry starts at a PATH index.
ZONES = {0:'dunlop', 4:'straight_1', 5:'chicane_1', 6:'straight_2',
         7:'chicane_2', 8:'straight_3', 9:'mulsanne', 10:'return', 12:'indianapolis_arnage',
         13:'approach', 14:'porsche', 17:'ford'}
STRAIGHTS = {'straight_1','straight_2','straight_3','return','approach'}

def project(x,y):
    best = (float('inf'),0)
    for i, ((u,v),(a,b)) in enumerate(zip(PATH,PATH[1:])):
        dx,dy = a-u,b-v
        t = max(0,min(1,((x-u)*dx+(y-v)*dy)/(dx*dx+dy*dy)))
        best = min(best,(math.hypot(x-u-t*dx,y-v-t*dy),i+t))
    distance,p = best
    if distance > 5:
        return None
    return p % (len(PATH)-1)

def zone(p):
    if p is None:
        return 'unknown'
    return ZONES[max(i for i in ZONES if i<=p)]

class Pilot:
    def __init__(self):
        self.steer = 0
        self.recent = []
        self.lost = 0

    def update(self, x, sector, dt):
        # Units are ChiakiForge steering and R2. No active braking.
        dt = max(.001,min(.25,dt))
        straight = sector in STRAIGHTS
        limit = 6200 if straight else 27000
        if x is None:
            self.lost += dt
            self.recent.clear()
            target = self.steer * max(0,1-dt*5)
            gas = 0 if self.lost >= .25 else 105
        else:
            self.lost = 0
            self.recent = (self.recent+[x])[-3:]
            e = median(self.recent)
            target = max(-limit,min(limit,e*(27 if straight else 85)))
            gas = 206 if straight else 165
            if abs(e)>100 or sector=='unknown' or len(self.recent)<3:
                gas = 120
        delta = dt*(24000 if straight else 64000)
        self.steer += max(-delta,min(delta,target-self.steer))
        return round(self.steer),gas

