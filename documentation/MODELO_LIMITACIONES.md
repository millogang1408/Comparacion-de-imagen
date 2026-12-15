# Modelo, vocabulario y limitaciones

## Modelo utilizado en la interfaz

- Modelo: YOLO-World `yolov8s-worldv2.pt`.
- Framework: Ultralytics.
- Tipo: detección de objetos con vocabulario abierto guiado por texto.
- API: `YOLOWorld` y `set_classes()`.
- La primera ejecución descarga los pesos si no están disponibles localmente.

El vocabulario personalizado se declara en `models/open_vocabulary_detector.py` y se divide en cuatro familias: persona, animal, planta y objeto. El detector devuelve cajas delimitadoras, nombre de clase, confianza y familia.

## Funcionamiento

Cada fotografía se procesa por separado. Las detecciones de ambas imágenes se agrupan por identificador de clase y se asocian mediante el algoritmo húngaro y el coste geométrico ya existente. Después se clasifican como nuevas, desaparecidas, desplazadas o sin cambios.

Las etiquetas de familia se muestran en las cajas y los resultados conservan la estructura común `Detection`, para mantener la compatibilidad con el módulo de asociación y el generador de informes.

## Alcance y limitaciones

- El vocabulario abierto permite solicitar conceptos fuera de las 80 clases COCO, pero no garantiza que el modelo reconozca cualquier objeto.
- Los términos incluidos actualmente son una selección inicial y deben ampliarse y validarse con las escenas reales del proyecto.
- Una detección de árbol o arbusto puede representar una masa vegetal completa, no cada planta individual.
- Las especies concretas, objetos raros, pequeños o parcialmente ocultos pueden pasar inadvertidos.
- Las cajas delimitadoras no separan perfectamente elementos que se superponen.
- La asociación usa categoría y geometría; no es reconocimiento de identidad física.
- La perspectiva, iluminación, sombras y oclusiones pueden afectar los resultados.
- El modelo `yolov8s-worldv2.pt` puede resultar lento en CPU. Debe medirse el tiempo en el equipo donde se ejecutará.

## Validación pendiente

Las pruebas automatizadas verifican la integración y el formato de las detecciones mediante modelos simulados. Antes de afirmar que el sistema cumple el objetivo con precisión, hay que ejecutar el modelo real sobre un conjunto de fotografías etiquetadas y medir precisión, exhaustividad, falsos positivos, falsos negativos y tiempo de ejecución.
