from ultralytics import YOLO

model = YOLO("yolo11m.pt") # Ou algum outro modelo pré-treinado do YOLO que você preferir

print("\n\nIniciando Treinamento...\n\n")

model.train(
    data = "brain_tumor_dataset/data.yaml", # Localização do data.yaml do seu dataset
    epochs = 100, 
    imgsz = 640,  
    batch = 8,
    workers = 2,
    patience = 20,
    device = "cpu",
    name = "yolov11_cpu_brain_tumor", # Nome da diretório resultante
    exist_ok = True,
)

print("\n\nFim do Treinamento...\n\n")