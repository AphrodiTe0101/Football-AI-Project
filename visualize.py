import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import cv2
from collections import defaultdict

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--tracks', required=True)
    p.add_argument('--out', default='traj.png')
    p.add_argument('--pitch', default=None, help='optional pitch image to use as background')
    return p.parse_args()

def plot_trajectories(tracks_csv, out, pitch_img=None):
    df = pd.read_csv(tracks_csv)
    by_id = defaultdict(list)
    for _,r in df.iterrows():
        if not np.isnan(r['pitch_x']) and not np.isnan(r['pitch_y']):
            by_id[int(r['track_id'])].append((r['frame'], r['pitch_x'], r['pitch_y']))
    plt.figure(figsize=(10,6))
    if pitch_img:
        img = cv2.imread(pitch_img)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.imshow(img, extent=[0,105,0,68])
    for tid, pts in by_id.items():
        xs = [p[1] for p in pts]
        ys = [p[2] for p in pts]
        plt.plot(xs, ys, marker='.', linewidth=1)
    plt.title('Trajectories (pitch coordinates)')
    plt.xlabel('Pitch X (m)')
    plt.ylabel('Pitch Y (m)')
    plt.savefig(out, dpi=200)
    print('Saved', out)

if __name__=='__main__':
    args = parse_args()
    plot_trajectories(args.tracks, args.out, args.pitch)
