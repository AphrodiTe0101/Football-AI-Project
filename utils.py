import numpy as np
import cv2
from sklearn.cluster import KMeans
import json

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB-xA)
    interH = max(0, yB-yA)
    interArea = interW*interH
    boxAArea = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    boxBArea = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])
    iou = interArea / float(boxAArea+boxBArea-interArea+1e-6)
    return iou

def dominant_color_kmeans(image, k=2):
    img = image.reshape((-1,3)).astype(np.float32)
    km = KMeans(n_clusters=k, random_state=0).fit(img)
    centers = km.cluster_centers_.astype(int)
    labels = km.labels_
    counts = np.bincount(labels)
    dominant = centers[np.argmax(counts)]
    return dominant.tolist()

def color_distance(c1, c2):
    return float(np.linalg.norm(np.array(c1)-np.array(c2)))

def load_team_colors(path):
    if path is None:
        return None
    with open(path,'r') as f:
        data = json.load(f)
    return {int(k): v for k,v in data.items()}
