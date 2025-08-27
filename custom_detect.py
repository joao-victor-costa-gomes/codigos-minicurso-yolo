# CÓDIGO PARA FAZER DETECÇÃO DE OBJETOS COM MODELO QUE ACABOU DE SER TREINADO

from ultralytics import YOLO

modelo_treinado = 'yolov11_cpu_brain_tumor/weights/best.pt'

model = YOLO(modelo_treinado)

source_image = 'tumor_cerebral.jpg'

results = model(source_image, save=True)
results = results[0]

print("-" * 20)

for box in results.boxes:
    
    class_id = int(box.cls[0])
    class_name = results.names[class_id]

    confidence = float(box.conf[0])

    coords = box.xyxy[0].tolist()

    print(f"Objeto Detectado: {class_name}")
    print(f"  - Confiança: {confidence:.2f}")
    print(f"  - Localização [x1, y1, x2, y2]: {coords}")
    print("-" * 20)