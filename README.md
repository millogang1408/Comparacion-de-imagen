# Sistema de detección y clasificación de cambios en imágenes

Aplicación de escritorio en Python que compara dos fotografías de un mismo espacio y clasifica objetos como nuevos, desaparecidos, desplazados o sin cambios.

## Detector de objetos

La interfaz utiliza **YOLO-World** con un vocabulario configurable. La primera versión contempla cuatro familias:

- **Personas:** personas, niños y adultos.
- **Animales:** perros, gatos, aves y otros animales incluidos en el vocabulario.
- **Plantas:** árboles, palmeras, arbustos, flores, césped y plantas en macetas.
- **Objetos:** vehículos, muebles, elementos de vivienda, herramientas y otros objetos cotidianos.

El vocabulario está definido en `models/open_vocabulary_detector.py`. Se puede ampliar agregando términos y asignándolos a una familia. El detector devuelve cajas delimitadoras y etiquetas; no genera mapas de regiones de diferencia.

## Flujo de comparación

1. Se cargan las dos fotografías y se comprueba que sus dimensiones sean compatibles.
2. Se aplica el preprocesamiento seleccionado.
3. El detector reconoce las categorías del vocabulario en cada fotografía.
4. Las detecciones se agrupan por clase y se asocian mediante el algoritmo húngaro y el coste geométrico.
5. Cada detección se clasifica como nueva, desaparecida, desplazada o sin cambios.
6. Se dibujan cajas y etiquetas sobre las fotografías originales y se permite exportar el resultado.

La asociación es una correspondencia por clase y geometría; no demuestra identidad física entre dos detecciones.

## Requisitos e instalación

- Python 3.10 o posterior.
- Dependencias de `requirements.txt`.
- Conexión a Internet durante la primera ejecución para descargar `yolov8s-worldv2.pt`.

En PowerShell, desde la carpeta del proyecto:

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

## Pruebas

```powershell
python -m pytest
```

Las pruebas automatizadas utilizan modelos simulados para comprobar la conversión de resultados y la asignación de familias. No equivalen a una validación de precisión con fotografías reales.

## Limitaciones conocidas

- Vocabulario abierto no significa detección universal: un objeto puede no estar representado por los conceptos que el modelo aprendió.
- El modelo puede confundir elementos visualmente parecidos o no separar objetos muy juntos.
- Plantas y árboles pueden detectarse como una sola instancia grande, no como cada hoja o rama.
- Los objetos pequeños, lejanos, ocultos o con poca iluminación pueden no detectarse.
- El coste de ejecución en CPU puede ser elevado; el rendimiento depende del equipo.
- Los cambios de perspectiva, oclusiones y diferencias de iluminación pueden afectar la asociación.
- La detección no identifica personas ni animales individualmente ni determina propietarios o causas de cambios.

## Módulo experimental anterior

`processing/outdoor_change_detection.py` contiene un experimento separado de diferencias por regiones. No forma parte del flujo de la interfaz ni del resultado principal basado en identificación de objetos.
