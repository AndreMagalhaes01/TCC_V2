# capture_image.py
import cv2
import os

# Caminho completo da pasta onde as fotos ficarão salvas
PASTA_FOTOS = r"C:\Users\andr_magalhes\Documents\TCC_V2\known_faces\Fotos"

# Garante que a pasta existe
os.makedirs(PASTA_FOTOS, exist_ok=True)

# Nome do arquivo que será salvo
nome_arquivo = os.path.join(PASTA_FOTOS, "andre.jpg")

cam = cv2.VideoCapture(0)  # 0 = webcam padrão

print("A câmera vai abrir. Fique em frente à câmera com boa iluminação.")
print("Pressione 's' para salvar a foto, ou ESC para sair sem salvar.")

while True:
    ret, frame = cam.read()
    if not ret:
        print("Erro ao acessar a câmera.")
        break
    cv2.imshow("Pressione 's' para salvar", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        cv2.imwrite(nome_arquivo, frame)
        print(f"Foto salva em: {nome_arquivo}")
        break
    elif key == 27:  # ESC
        print("Saindo sem salvar.")
        break

cam.release()
cv2.destroyAllWindows()
