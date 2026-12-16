import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque

LIMITE = 400   # nombre d'images pour tester ; mettre 0 pour toute la vidéo
modele = YOLO("yolo11m.pt")

def equipe(image, boite):
    x1, y1, x2, y2 = boite
    h, l = y2 - y1, x2 - x1
    torse = image[y1 + int(0.18*h): y1 + int(0.48*h),
                  x1 + int(0.25*l): x1 + int(0.75*l)]
    if torse.size == 0:
        return None
    hsv = cv2.cvtColor(torse, cv2.COLOR_BGR2HSV)
    pas_herbe = cv2.bitwise_not(cv2.inRange(hsv, (35, 40, 40), (85, 255, 255)))
    total = cv2.countNonZero(pas_herbe)
    if total < 10:
        return None
    bleu = cv2.inRange(hsv, (86, 70, 60), (115, 255, 255))
    noir = cv2.bitwise_and(cv2.inRange(hsv, (0, 0, 0), (180, 255, 75)), pas_herbe)
    jaune = cv2.inRange(hsv, (15, 70, 70), (34, 255, 255))
    scores = [cv2.countNonZero(m) / total for m in (bleu, noir, jaune)]
    i = int(np.argmax(scores))
    return i if scores[i] > 0.2 else None

video = cv2.VideoCapture("match.mp4")
if not video.isOpened():
    raise SystemExit("Impossible d'ouvrir match.mp4")

fps = video.get(cv2.CAP_PROP_FPS)
taille = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
          int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
sortie = cv2.VideoWriter("equipes.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, taille)

noms = ["Bleus", "Noirs", "Arbitre"]
couleurs = [(255, 0, 0), (0, 0, 0), (0, 255, 255)]

numero = 0
votes = {}
while True:
    ok, image = video.read()
    if not ok or (LIMITE and numero >= LIMITE):
        break
    res = modele.track(image, persist=True, tracker="bytetrack.yaml",
                       classes=[0, 32], conf=0.15, imgsz=1920,
                       agnostic_nms=True, verbose=False)[0]
    dessin = image.copy()
    for b in res.boxes:
        x1, y1, x2, y2 = boite = b.xyxy[0].int().tolist()
        nom, couleur = "Autre", (128, 128, 128)
        if int(b.cls[0]) == 32:
            nom, couleur = "Ballon", (255, 255, 255)
        else:
            i = equipe(image, boite)
            if b.id is not None:
                v = votes.setdefault(int(b.id[0]), deque(maxlen=60))
                if i is not None:
                    v.append(i)
                if v:
                    if v.count(2) >= 0.15 * len(v):
                        i = 2
                    else:
                        i = max(set(v), key=v.count)
            if i is not None:
                nom, couleur = noms[i], couleurs[i]
        cv2.rectangle(dessin, (x1, y1), (x2, y2), couleur, 2)
        cv2.putText(dessin, nom, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, couleur, 2)
    sortie.write(dessin)
    numero += 1
    if numero % 25 == 0:
        print(f"{numero} images traitées")

video.release()
sortie.release()
print("Terminé : equipes.mp4")