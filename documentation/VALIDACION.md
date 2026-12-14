# Validacion del proyecto

## Estado real disponible

La validacion inicial se realizo en Windows con Python 3.10.11. El entorno virtual se creo dentro de `detector_cambios/venv`. Ultralytics 8.4.236 cargó `yolo11n.pt`; el peso fue descargado y el modelo confirmó 80 categorias.

Las pruebas actuales no usan fotos reales ni afirman precision frente a una referencia externa. Prueban los componentes deterministas sin depender de una red neuronal.

## Pruebas ejecutadas

- Forma e integridad de preprocesamiento.
- Rechazo de modos invalidos.
- Diferencia absoluta no negativa.
- Cambio visible en imagen oscura normalizada.
- Objeto sin cambios.
- Objeto nuevo, desaparecido y desplazado.
- Varias detecciones de la misma categoria sin asignacion duplicada.

## Resultado de ejecucion

La referencia de `7 passed in 1.11s` corresponde a una ejecucion anterior a esta rama de correcciones. Se añadieron pruebas de regresion para asignaciones no emparejadas y validacion de dimensiones, por lo que ese resultado anterior no debe presentarse como validacion de la version actual. La rama incorpora un flujo de GitHub Actions para ejecutar la suite; hasta que exista un resultado de ejecucion asociado a esta rama, el estado de las pruebas nuevas se considera pendiente.

Incluso con todas las pruebas unitarias aprobadas, eso no sustituye pruebas sobre fotografias reales ni una medicion de precision, recall, F1 o exactitud con etiquetas humanas.

## Casos pendientes con datos reales

1. Sin cambios relevantes entre las dos fotos.
2. Una categoria nueva en la imagen posterior.
3. Una categoria retirada en la imagen posterior.
4. Una silla o mesa desplazada.
5. Varias sillas con movimientos parciales.
6. Iluminacion distinta usando los cuatro modos de preprocesamiento.
7. Detecciones incorrectas, objetos ocluidos y objetos fuera del conjunto COCO.
8. Fotografías con dimensiones diferentes, que deben rechazarse explícitamente.

Para cada caso real debe conservarse una tabla de referencia creada manualmente. Solo entonces pueden calcularse precision, exhaustividad y F1 separando errores de deteccion y errores de asociacion.

## Criterios de informe

Los totales deben provenir de `summarize_changes()`. El informe no incluye una afirmacion de identidad individual y diferencia claramente deteccion, asociacion y clasificacion.
