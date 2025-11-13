#!/usr/bin/env python3
import argparse
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from sort import Sort
from utils import compute_iou, dominant_color_kmeans, color_distance, load_team_colors
from collections import defaultdict

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--video', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--out', default='tracks.csv')
    p.add_argument('--conf', type=float, default=0.35)
    p.add_argument('--iou', type=float, default=0.45)
    p.add_argument('--team_colors', default=None, help='json file with {team_id:[B,G,R]}')
    p.add_argument('--homography', default=None, help='npz file with homography matrix H')
    return p.parse_args()

def main():
    args = parse_args()
    model = YOLO(args.weights)
    tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

    team_colors = load_team_colors(args.team_colors) if args.team_colors else None
    H = None
    if args.homography:
        H = np.load(args.homography)['H']

    cap = cv2.VideoCapture(args.video)
    frame_id = 0
    rows = []
    positions_by_id = defaultdict(list)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_id += 1
        results = model.predict(frame, imgsz=640, conf=args.conf, iou=args.iou, verbose=False)
        dets = []
        for r in results:
            for box in r.boxes.cpu().numpy():
                x1,y1,x2,y2,conf,cls = box[0], box[1], box[2], box[3], box[4], int(box[5])
                dets.append([x1,y1,x2,y2,conf,cls])
        if dets:
            d_np = np.array([[d[0],d[1],d[2],d[3],d[4]] for d in dets])
        else:
            d_np = np.empty((0,5))
        tracked = tracker.update(d_np)
        for t in tracked:
            x1,y1,x2,y2,tid = t
            xc = (x1+x2)/2
            yc = (y1+y2)/2
            best_cls = -1
            best_iou = 0
            for d in dets:
                iou = compute_iou([x1,y1,x2,y2],[d[0],d[1],d[2],d[3]])
                if iou>best_iou:
                    best_iou = iou
                    best_cls = d[5]
            team_id = None
            if best_cls==0 and team_colors is not None:
                xi1, yi1, xi2, yi2 = map(int, [x1,y1,x2,y2])
                xi1, yi1 = max(0,xi1), max(0,yi1)
                roi = frame[yi1:yi2, xi1:xi2]
                if roi.size>0:
                    dom = dominant_color_kmeans(roi, k=2)
                    team_id = min(team_colors.keys(), key=lambda k: color_distance(dom, team_colors[k]))
            pitch_xy = (None, None)
            if H is not None:
                pts = np.array([[[xc,yc]]], dtype='float32')
                dst = cv2.perspectiveTransform(pts, H)[0][0]
                pitch_xy = (float(dst[0]), float(dst[1]))
                positions_by_id[int(tid)].append((frame_id, pitch_xy[0], pitch_xy[1]))

            rows.append({
                'frame': frame_id, 'track_id': int(tid), 'class': int(best_cls),
                'bbox_x1': float(x1), 'bbox_y1': float(y1), 'bbox_x2': float(x2), 'bbox_y2': float(y2),
                'conf': float(best_iou), 'xc': float(xc), 'yc': float(yc),
                'team_id': int(team_id) if team_id is not None else None,
                'pitch_x': pitch_xy[0], 'pitch_y': pitch_xy[1]
            })

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print('Saved', args.out)

if __name__=='__main__':
    main()
