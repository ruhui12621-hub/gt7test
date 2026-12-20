"""Offline GT7 observer. Never sends inputs."""
import argparse
import csv
import cv2
import numpy as np
from lemans import Pilot, project, zone

def position(frame):
    b,g,r = cv2.split(frame[12:128,798:862].astype(np.int16))
    mask = ((r-g>18)&(r-b>15)).astype(np.uint8)
    _,_,stats,centers = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for (_,_,w,h,area),(x,y) in zip(stats[1:],centers[1:]):
        if 5<=area<=65 and max(w,h)<=10:
            p = project(x+798,y+12)
            if p is not None:
                candidates.append(p)
    return candidates[0] if len(candidates)==1 else None

def line(frame):
    b,g,r = cv2.split(frame[265:361,80:880].astype(np.int16))
    mask = ((g-b>=15)&(r-b>=15)&(abs(r-g)<=12)).astype(np.uint8)
    points = []
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv2.boundingRect(c)
        if not (4<=w<=85 and 2<=h<=min(w,32) and cv2.contourArea(c)>.25*w*h):
            continue
        j = y+h//2
        left,right = x-w//3-1,x+w+w//3
        if left<0 or right>=800 or max(g[j,left]-b[j,left],g[j,right]-b[j,right])>=10:
            continue
        points.append((x+w/2-400,j+265))
    # Require two separate dashes in a plausible perspective alignment.
    pairs = []
    for x,y in points:
        for u,v in points:
            if 5<=v-y<=50 and abs(x-u)<4*(v-y)+15:
                aim = x+(u-x)*max(0,min(1,(295-y)/(v-y)))
                pairs.append((abs(y-295)+abs(v-310)+.05*abs(aim),aim))
    return min(pairs)[1] if pairs else None

def replay(src,dst):
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not 1<=fps<=240:
        raise ValueError('Cannot read video or frame rate')
    pilot = Pilot()
    try:
        with open(dst,'x',newline='',encoding='utf8') as out:
            w = csv.writer(out)
            w.writerow(['elapsed_s','offset_px','steer','throttle','zone','map_index'])
            i = 0
            while True:
                ok,frame = cap.read()
                if not ok:
                    break
                frame = cv2.resize(frame,(960,540))
                p = position(frame)
                x = line(frame)
                s,g = pilot.update(x,zone(p),1/fps)
                w.writerow([round(i/fps,4),x,s,g,zone(p),p])
                i += 1
            if not i:
                raise ValueError('No decoded frames')
    finally:
        cap.release()

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('video')
    parser.add_argument('csv')
    args = parser.parse_args()
    replay(args.video,args.csv)
