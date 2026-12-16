import cv2
from ultralytics import YOLO

modele = YOLO("yolo11n.pt")   # téléchargé automatiquement la première fois

video = cv2.VideoCapture("match.mp4")
if not video.isOpened():
    raise SystemExit("Impossible d'ouvrir match.mp4")

fps = video.get(cv2.CAP_PROP_FPS)
largeur = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
sortie = cv2.VideoWriter("detection.mp4",
                         cv2.VideoWriter_fourcc(*"mp4v"),
                         fps, (largeur, hauteur))

numero = 0
while True:
    ok, image = video.read()
    if not ok:
        break
    numero += 1

    # classe 0 = personne, classe 32 = ballon
    resultats = modele(image, classes=[0, 32], conf=0.25,
                       imgsz=1280, verbose=False)
    sortie.write(resultats[0].plot())   # image avec les boîtes

    if numero % 25 == 0:
        print(f"{numero} images traitées")

video.release()
sortie.release()
print("Terminé : detection.mp4")