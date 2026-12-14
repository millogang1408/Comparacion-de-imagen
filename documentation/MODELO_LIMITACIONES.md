# Modelo, categorias y limitaciones

## Modelo utilizado

- Nombre: YOLO11n.
- Archivo: `yolo11n.pt`.
- Framework: Ultralytics.
- Version registrada durante la validacion previa: Ultralytics 8.4.236.
- Entrenamiento: modelo previamente entrenado sobre las categorias COCO disponibles en Ultralytics.
- Cobertura documentada: 80 categorias COCO.

El peso se descarga desde Ultralytics la primera vez que se construye el detector. La disponibilidad de Internet puede ser necesaria en esa primera ejecucion.

## Funcionamiento implementado

El detector actual procesa cada fotografia completa mediante una llamada a `model.predict()`. No divide las imagenes en cuatro recortes ni fusiona detecciones procedentes de recortes. Cualquier referencia anterior a ese mecanismo no describe la implementacion actual.

El umbral inicial de confianza de la interfaz es `0.10`, ajustable desde la configuracion. El detector rechaza valores fuera del intervalo `[0.0, 1.0]`.

La aplicacion compara las detecciones de ambas fotografias por categoria y geometria. La asociacion no demuestra que dos detecciones sean el mismo objeto fisico.

## Preprocesamiento

La interfaz inicia con el modo `clahe`, pero permite elegir `none`, `clahe`, `luminance` y `clahe_luminance`. CLAHE mejora el contraste local y la normalizacion ajusta la luminancia; ninguno de estos metodos garantiza eliminar las diferencias de iluminacion ni mejorar siempre la deteccion.

Las transformaciones se aplican a las dos imagenes por separado antes de ejecutar el detector. Los resultados se dibujan sobre las imagenes originales.

## Limitaciones

- El modelo solo reconoce las categorias para las que fue entrenado.
- La deteccion se realiza sobre la imagen completa; objetos pequeños o lejanos pueden pasar inadvertidos.
- Una perspectiva o posicion de camara distinta puede alterar la geometria y provocar asociaciones incorrectas.
- Oclusiones, sombras, reflejos y cambios fuertes de iluminacion pueden generar falsos positivos o negativos.
- Dos objetos de la misma categoria pueden intercambiar posiciones y asociarse incorrectamente.
- La clasificacion de desplazamiento depende de las cajas detectadas y del umbral geometrico.
- El sistema no determina identidad individual, propietario, causa ni responsable de un cambio.

## Trabajo futuro

Se puede evaluar deteccion por recortes solapados, alineacion geometrica, segmentacion o un modelo ajustado a las categorias del escenario. Estas mejoras requieren pruebas comparativas y datos etiquetados antes de incorporarse a la version estable.
