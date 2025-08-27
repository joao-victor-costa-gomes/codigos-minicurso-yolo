# CÓDIGO PARA REALIZAR SEGMENTAÇÃO DE INSTÂNCIAS EM UMA IMAGEM

from ultralytics import YOLO

model = YOLO('yolo11n-seg.pt')

source_image = 'animais.jpg'

results = model(source_image, save=True)
results = results[0]

print("-" * 20)

for i in range(len(results.boxes)):
    
    class_id = int(results.boxes.cls[i])
    class_name = results.names[class_id]

    confidence = float(results.boxes.conf[i])

    mask_polygon = results.masks.xy[i]

    print(f"Objeto Detectado: {class_name}")
    print(f"  - Confiança: {confidence:.2f}")
    print(f"  -  Máscara: {mask_polygon}")
    print("-" * 20)