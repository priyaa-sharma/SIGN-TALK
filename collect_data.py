import argparse
import csv
import os

import cv2
from utils import (HandTracker, draw_hands, extract_features,
                   extract_two_hand_features)

PRESETS = {
    "letters": list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    "numbers": list("0123456789"),
    "controls": ["SPACE", "DEL", "CLEAR", "SPEAK"],
}

parser = argparse.ArgumentParser(description="Collect static sign samples into a CSV dataset.")
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--labels", nargs="+", help="Custom labels to record.")
group.add_argument("--preset", choices=sorted(PRESETS.keys()), help="Quick label preset.")
parser.add_argument("--out", default="data/dataset.csv")
parser.add_argument("--two-hands", action="store_true", help="Record 126 two-hand features instead of 63.")
args = parser.parse_args()

labels = args.labels if args.labels else PRESETS[args.preset]
feat_dim = 126 if args.two_hands else 63

os.makedirs(os.path.dirname(args.out), exist_ok=True)
new_file = not os.path.exists(args.out)
f = open(args.out, "a", newline="")
writer = csv.writer(f)
if new_file:
    writer.writerow(["label"] + [f"f{i}" for i in range(feat_dim)])

tracker = HandTracker(num_hands=2 if args.two_hands else 1)
cap = cv2.VideoCapture(0)
idx, recording, counts = 0, False, {l: 0 for l in labels}

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    hands = tracker.find_all(frame)
    label = labels[idx]

    if hands:
        draw_hands(frame, hands)
        if recording:
            feats = extract_two_hand_features(hands) if args.two_hands else extract_features(hands[0])
            writer.writerow([label] + list(feats))
            counts[label] += 1

    status = "RECORDING" if recording else "paused"
    cv2.putText(frame, f"Label: {label}  ({counts[label]})  [{status}]",
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (0, 0, 255) if recording else (0, 200, 0), 2)
    cv2.putText(frame, "S: start/stop | N/P: next/prev | Q: quit",
                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 2)
    cv2.imshow("Collect data", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("s"):
        recording = not recording
    elif key == ord("n"):
        idx, recording = (idx + 1) % len(labels), False
    elif key == ord("p"):
        idx, recording = (idx - 1) % len(labels), False

f.close()
cap.release()
tracker.close()
cv2.destroyAllWindows()
print("Samples collected:", counts)
