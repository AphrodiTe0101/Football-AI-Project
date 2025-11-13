# Minimal SORT implementation for demo purposes
import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment

class Track:
    def __init__(self, bbox, track_id):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.eye(7)
        for i in range(4):
            self.kf.F[i, i+3] = 1.0
        self.kf.H = np.zeros((4,7))
        self.kf.H[0,0] = 1.0
        self.kf.H[1,1] = 1.0
        self.kf.H[2,2] = 1.0
        self.kf.H[3,3] = 1.0
        self.kf.x[:4,0] = np.array(self._convert_bbox_to_z(bbox))
        self.time_since_update = 0
        self.id = track_id
        self.hits = 1
        self.age = 0

    def predict(self):
        self.kf.predict()
        self.age += 1
        if self.time_since_update>0:
            self.hits = 0
        self.time_since_update += 1

    def update(self, bbox):
        z = self._convert_bbox_to_z(bbox)
        self.kf.update(z)
        self.time_since_update = 0
        self.hits += 1

    def get_state(self):
        x = self.kf.x
        return self._convert_x_to_bbox(x)

    def _convert_bbox_to_z(self, bbox):
        x1,y1,x2,y2,score = bbox
        w = x2-x1
        h = y2-y1
        xc = x1 + w/2.
        yc = y1 + h/2.
        s = w*h
        r = w/float(h+1e-6)
        return [xc, yc, s, r]

    def _convert_x_to_bbox(self, x):
        xc, yc, s, r = x[0], x[1], x[2], x[3]
        w = np.sqrt(s*r)
        h = s/w
        x1 = xc - w/2.
        y1 = yc - h/2.
        x2 = xc + w/2.
        y2 = yc + h/2.
        return [x1, y1, x2, y2]

class Sort:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks = []
        self.next_id = 1

    def update(self, dets):
        if len(self.tracks)==0:
            for i in range(len(dets)):
                tr = Track(dets[i], self.next_id)
                self.next_id += 1
                self.tracks.append(tr)
            return np.array([list(tr.get_state()) + [tr.id] for tr in self.tracks])

        for tr in self.tracks:
            tr.predict()

        tr_bboxes = [tr.get_state() for tr in self.tracks]
        if len(dets)>0 and len(tr_bboxes)>0:
            iou_matrix = np.zeros((len(tr_bboxes), len(dets)), dtype=np.float32)
            for t, tb in enumerate(tr_bboxes):
                for d, det in enumerate(dets):
                    iou_matrix[t, d] = iou(tb, det[:4])
            row_ind, col_ind = linear_sum_assignment(-iou_matrix)
            assigned_tracks, assigned_dets = [], []
            for r,c in zip(row_ind, col_ind):
                if iou_matrix[r,c] < self.iou_threshold:
                    continue
                self.tracks[r].update(dets[c])
                assigned_tracks.append(r)
                assigned_dets.append(c)
            for d in range(len(dets)):
                if d not in assigned_dets:
                    tr = Track(dets[d], self.next_id)
                    self.next_id += 1
                    self.tracks.append(tr)
        ret = []
        new_tracks = []
        for tr in self.tracks:
            if tr.time_since_update < self.max_age and (tr.hits>=self.min_hits or tr.age<=self.min_hits):
                new_tracks.append(tr)
            if tr.time_since_update<self.max_age:
                state = tr.get_state()
                ret.append(state + [tr.id])
        self.tracks = new_tracks
        if len(ret)==0:
            return np.empty((0,5))
        return np.array(ret)

def iou(bb_test, bb_gt):
    xx1 = np.maximum(bb_test[0], bb_gt[0])
    yy1 = np.maximum(bb_test[1], bb_gt[1])
    xx2 = np.minimum(bb_test[2], bb_gt[2])
    yy2 = np.minimum(bb_test[3], bb_gt[3])
    w = np.maximum(0., xx2-xx1)
    h = np.maximum(0., yy2-yy1)
    inter = w*h
    area1 = (bb_test[2]-bb_test[0])*(bb_test[3]-bb_test[1])
    area2 = (bb_gt[2]-bb_gt[0])*(bb_gt[3]-bb_gt[1])
    o = inter/(area1+area2-inter+1e-6)
    return o
