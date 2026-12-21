import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


def gated(scores, limit):
    if not limit:
        return np.zeros(len(scores), bool)
    v = np.round(scores, 7)
    return v > np.partition(v, len(v) - limit - 1)[len(v) - limit - 1]


def build_anchor_inputs(t, D, model, share):
    features = {}
    anchors = {}
    cols = {}
    for y, (pos, X) in D.items():
        risk = model.predict_proba(X)[:, 1]
        allowed = t.cap(y, len(pos))
        scores = t.adjust(risk, pos, 0.55)
        high = gated(scores, int(allowed * share // 100))
        anchors[y] = high
        img = np.zeros(t.shape)
        img[t.rr[pos[high]], t.cc[pos[high]]] = 1
        env = [gaussian_filter(img, s)[t.rr[pos], t.cc[pos]] for s in (1.5, 3.5, 6)]
        features[y] = np.column_stack([X, risk, scores, *env])
        cols[y] = env[1]
    return (features, anchors, cols)


def select(t, pos, anchors, s, weight, radius, reserve):
    other = ~anchors
    img = np.zeros(t.shape)
    img[t.rr[pos[other]], t.cc[pos[other]]] = s[other]
    local = maximum_filter(img, size=2 * radius + 1)[t.rr[pos], t.cc[pos]]
    mean = gaussian_filter(img, 2.0)[t.rr[pos], t.cc[pos]]
    adjusted = s / (0.01 + mean) ** weight
    if radius:
        adjusted *= np.where(s >= local, 3.0, 1.0)
    result = anchors.copy()
    result[other] = gated(adjusted[other], reserve)
    return t.dom[pos[result]]
