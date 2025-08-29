# recognize.py
import os
import cv2
import face_recognition
from datetime import datetime
import csv

# Caminho da pasta com as imagens autorizadas
KNOWN_FACES_DIR = r"C:\Users\andr_magalhes\Documents\TCC_V2\known_faces\Fotos"

# Caminho do log (dentro da pasta TCC)
LOG_FILE = r"C:\Users\andr_magalhes\Documents\TCC_V2\log.csv"

TOLERANCE = 0.5   # ajuste de sensibilidade
MODEL = "hog"     # 'hog' = CPU, 'cnn' = mais pesado mas mais preciso

print("Carregando rostos autorizados...")

known_encodings = []
known_names = []

# Carrega todas as imagens da pasta
for filename in os.listdir(KNOWN_FACES_DIR):
    if filename.lower().endswith((".png", ".jpg", ".jpeg")):
        path = os.path.join(KNOWN_FACES_DIR, filename)
        image = face_recognition.load_image_file(path)
        encs = face_recognition.face_encodings(image)
        if encs:
            known_encodings.append(encs[0])
            name = os.path.splitext(filename)[0]
            known_names.append(name)
            print(f"  {filename} -> {name}")
        else:
            print(f"  AVISO: nenhum rosto encontrado em {filename}")

# Abre webcam
video = cv2.VideoCapture(0)
if not video.isOpened():
    raise Exception("Não foi possível abrir a webcam. Verifique a câmera ou o índice.")

# Cria arquivo de log caso não exista
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "name", "result"])

print("Iniciando reconhecimento. Pressione 'q' para sair.")

while True:
    ret, frame = video.read()
    if not ret:
        print("Erro ao ler frame da webcam.")
        break

    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_small, model=MODEL)
    face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

    for face_location, face_encoding in zip(face_locations, face_encodings):
        results = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=TOLERANCE)
        name = "Desconhecido"
        if True in results:
            first_match_index = results.index(True)
            name = known_names[first_match_index]
            color = (0, 255, 0)
            text = "Acesso Permitido"
        else:
            color = (0, 0, 255)
            text = "Acesso Negado"

        # Ajusta coordenadas (porque reduzimos a imagem antes)
        top, right, bottom, left = face_location
        top *= 2; right *= 2; bottom *= 2; left *= 2

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, f"{name} - {text}", (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Registra no log
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([now, name, text])

    cv2.imshow("Reconhecimento Facial", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
