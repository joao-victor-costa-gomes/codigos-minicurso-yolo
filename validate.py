from ultralytics import YOLO

modelo_treinado = 'yolov11_cpu_brain_tumor/yolov11_cpu_brain_tumor/weights/best.pt'

model = YOLO(modelo_treinado)

metrics = model.val(
   data='brain_tumor_dataset/data.yaml', 
   split='test'                          
)
