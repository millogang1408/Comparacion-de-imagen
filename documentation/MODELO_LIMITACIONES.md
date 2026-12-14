# Modelo, categorias y limitaciones

## Modelo utilizado

- Nombre: YOLO11n
- Archivo: `yolo11n.pt`
- Framework: Ultralytics
- Version de Ultralytics utilizada durante la validacion: 8.4.236
- Tamanio del peso descargado: aproximadamente 5.4 MB
- Entrenamiento: modelo previamente entrenado sobre las categorias COCO disponibles en Ultralytics
- Categorias verificadas: 80
- Ejemplos relevantes: chair, dining table, bottle

El peso se descarga desde el repositorio oficial de Ultralytics la primera vez que se construye el detector.

## Requisitos

Para esta version el objetivo es ejecutar correctamente en un ordenador convencional usando CPU. GPU y CUDA pueden mejorar el tiempo, pero no son necesarias para iniciar las pruebas. La instalacion normal sigue las instrucciones de README.

## Cobertura

El modelo reconoce objetos cotidianos como sillas, mesas, computadores portatiles, personas y botellas. No existe una categoria para cualquier objeto imaginable. Por ejemplo, una categoria demasiado especifica puede no reconocerse o asociarse a una categoria mas general.

## Deteccion y confianza

El umbral inicial es `0.20`. Las imágenes grandes se analizan en cuatro recortes solapados a 960 px para conservar detalle de objetos pequeños y lejanos. Las cajas de la misma clase que se repiten entre recortes se fusionan por IoU. Un umbral alto reduce falsos positivos a costa de perder detecciones reales; uno bajo aumenta detecciones, pero tambien eleva apariciones o desapariciones falsas.

## Limitaciones

- Una fotografia desde otra perspectiva puede cambiar forma y posicion y no debe interpretarse como movimiento real.
- Si un objeto esta parcialmente oculto, puede no detectarse.
- Sombras o reflejos pueden crear cambios visuales que no corresponden a objetos.
- Dos objetos de la misma categoria pueden intercambiar ubicaciones y producir asociaciones incorrectas.
- El desplazamiento depende de cajas correctas y de la calibracion del umbral.
- El preprocesamiento inicial usa la imagen original; CLAHE y normalizacion siguen disponibles, pero pueden modificar texturas y no eliminan todas las diferencias de iluminacion.
- El sistema no determina identidad individual, propietario, causa ni responsable de un cambio.

## Trabajo futuro

Una mejora futura podria evaluar Open-Vocabulary detection, segmentacion, homografia para perspectivas ligeramente distintas, seguimiento visual, votacion temporal o un modelo ajustado a las categorias reales del aula. Antes de entrenar un modelo propio es necesario contar con suficientes imagenes etiquetadas y separar conjuntos de entrenamiento y prueba.
