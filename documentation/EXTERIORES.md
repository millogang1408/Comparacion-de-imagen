# Modo experimental para escenas exteriores

## Objetivo

Añadir una segunda estrategia para fachadas, edificios, calles, patios y terrenos. A diferencia del modo YOLO, esta estrategia no depende de que cada elemento tenga una etiqueta COCO: busca regiones visuales que cambian entre dos fotografías.

## Flujo implementado

1. Extraer puntos característicos ORB en ambas imágenes.
2. Emparejar descriptores y estimar una homografía con RANSAC.
3. Reproyectar la segunda imagen sobre el sistema de coordenadas de la primera.
4. Normalizar estadísticamente la luminancia para reducir diferencias globales de exposición.
5. Calcular diferencias de luminancia y crominancia.
6. Aplicar umbral automático Otsu y operaciones morfológicas.
7. Agrupar píxeles conectados y devolver regiones con caja, área y proporción.

El módulo se encuentra en processing/outdoor_change_detection.py. La función principal es register_and_compare(image_a, image_b). Para imágenes ya alineadas se puede usar compare_aligned_scenes.

## Qué puede aportar

- Detectar regiones visuales diferentes en edificios, fachadas, pavimento, patios y terreno aunque YOLO no reconozca esos elementos como objetos.
- Tolerar pequeñas diferencias de encuadre cuando ORB encuentra suficientes puntos comunes.
- Reducir algunos falsos cambios debidos a diferencias globales de brillo.
- Entregar máscaras y regiones para visualización o evaluación posterior.

## Limitaciones

- Es detección visual de regiones, no interpretación semántica: no afirma que una región sea una ventana, grieta, árbol o construcción.
- Necesita solapamiento visual, suficientes detalles y una escena mayormente estática.
- Una homografía no corrige paralaje fuerte, grandes cambios de perspectiva ni escenas 3D con profundidades muy distintas.
- Vegetación movida por el viento, sombras, vehículos, personas, lluvia y reflejos pueden producir cambios aparentes.
- La normalización de luminancia no elimina sombras ni cambios complejos de iluminación.
- La máscara es una propuesta de cambio y debe revisarse visualmente.
- Este módulo es experimental: la interfaz de escritorio continúa ejecutando el flujo YOLO. La integración como selector de modo y la evaluación con fotografías reales quedan pendientes.

## Validación

Ejecutar python -m pytest -q. Las pruebas actuales usan imágenes sintéticas y no demuestran rendimiento en exteriores reales. Se necesitan pares reales de edificios, calles, vegetación y terreno, con anotaciones manuales y métricas de precisión, exhaustividad e IoU.
