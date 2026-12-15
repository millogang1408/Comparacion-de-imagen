# Sistema de detección y clasificación de cambios en imágenes

Aplicación de escritorio en Python que compara dos fotografías de un mismo espacio y clasifica cambios por categoría de objeto: nuevos, desaparecidos, desplazados y sin cambios.

## Modos de análisis

- **Objetos (interfaz actual):** YOLO11 nano detecta objetos de las categorías COCO y el sistema los asocia por geometría.
- **Escenas exteriores (módulo experimental):** processing/outdoor_change_detection.py alinea imágenes con ORB + homografía y propone regiones visualmente diferentes. Este módulo todavía no está integrado como opción en la interfaz.

## Requisitos

- Windows 11
- Python 3.10 o posterior compatible
- Alrededor de 1 GB libre para el entorno y las dependencias
- Conexión a Internet solo para descargar yolo11n.pt la primera vez

## Instalación

Desde la carpeta del proyecto:

\`\`\`powershell
python -m venv venv
venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
\`\`\`

## Ejecución

\`\`\`powershell
python main.py
\`\`\`

## Uso del modo actual

1. Seleccione la fotografía inicial.
2. Seleccione la fotografía posterior.
3. Ajuste confianza, coste, umbral de movimiento y preprocesamiento.
4. Pulse Iniciar análisis.
5. Consulte la tabla y las cajas coloreadas.
6. Use Guardar imágenes o Exportar informe.

Las cajas se representan sobre las fotografías originales. Los identificadores mostrados son temporales y no representan identidad física.

## Modelo

Se utiliza Ultralytics YOLO11 nano (yolo11n.pt), versión ligera para CPU. El modelo reconoce las 80 categorías COCO. No detecta semánticamente cualquier elemento de una escena.

## Pruebas

\`\`\`powershell
python -m pytest
\`\`\`

Las pruebas usan detecciones e imágenes sintéticas. No sustituyen la validación con fotografías reales.

## Documentación

- documentation/ARQUITECTURA.md: diseño técnico.
- documentation/MODELO_LIMITACIONES.md: modelo y limitaciones.
- documentation/EXTERIORES.md: enfoque experimental para escenas exteriores.
- documentation/VALIDACION.md: protocolo de pruebas y resultados reales disponibles.

## Limitaciones

- La perspectiva debe ser similar para el modo de objetos.
- La asociación no prueba identidad individual.
- Cambios menores pueden quedar en la clase sin cambios.
- Oclusiones, sombras y luz extrema pueden generar falsos positivos o negativos.
- YOLO solo reconoce las categorías de su conjunto entrenado.
- El modo exterior experimental detecta regiones diferentes, pero aún no identifica el tipo de elemento ni está conectado a la interfaz.
