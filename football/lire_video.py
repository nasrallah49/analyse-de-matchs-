import cv2

# Ouvrir la vidéo
video = cv2.VideoCapture("match.mp4")
if not video.isOpened():
    raise SystemExit("Impossible d'ouvrir match.mp4")

# Récupérer ses caractéristiques
fps = video.get(cv2.CAP_PROP_FPS)
largeur = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
hauteur = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Préparer la vidéo de sortie
sortie = cv2.VideoWriter(
    "resultat.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (largeur, hauteur),
)

numero = 0
while True:
    ok, image = video.read()   # lit l'image suivante
    if not ok:                 # fin de la vidéo
        break
    numero += 1

    # Écrire le numéro de l'image, pour voir que ça marche
    cv2.putText(image, f"Image {numero}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    sortie.write(image)

video.release()
sortie.release()
print(f"Terminé : {numero} images traitées")