# Diseño técnico inicial

## 1. Alcance

La aplicación analiza dos fotografías estáticas de un mismo espacio tomadas desde la misma posición y un ángulo similar. El objetivo es clasificar cambios entre objetos detectados por categoría: nuevos, desaparecidos, desplazados y sin cambios.

El sistema no identifica objetos individuales con identidad física garantizada. Cuando dos cajas pertenecen a la misma categoría, las relaciona según geometría y posición. Esa asociación es temporal y corresponde solo a una ejecución.

## 2. Flujo de procesamiento

```mermaid
flowchart LR
    A[Imagen A] --> V[Validación]
    B[Imagen B] --> V
    V --> P[Preprocesamiento]
    P --> D[YOLO sobre imagen completa]
    D --> G[Agrupación por categoría]
    G --> C[Coste geometría-posición]
    C --> H[Algoritmo húngaro]
    H --> K[Clasificación]
    K --> R[Visualización e informe]
```

## 3. Representación de datos

Una detección contiene:

- `class_id`: identificador numérico de la clase YOLO.
- `class_name`: nombre de la categoría.
- `confidence`: nivel de confianza en el intervalo [0,1].
- `box`: coordenadas (x1,y1,x2,y2).
- Centro y dimensiones derivados de la caja.

## 4. Preprocesamiento

La interfaz ofrece cuatro modos: `none`, `clahe`, `luminance` y `clahe_luminance`. El modo inicial es `clahe`. Las transformaciones se aplican por separado a cada imagen antes de la detección; las imágenes originales se conservan para visualizar los resultados.

CLAHE mejora el contraste local y la normalización modifica la luminancia global. Ninguno garantiza compensar toda diferencia de iluminación. Los modos deben compararse con las mismas fotografías y el mismo umbral de detección.

## 5. Asociación

Las detecciones se agrupan por `class_id`. Para cada par de detecciones de la misma categoría se calcula:

$$
D(i,j)=\frac{\sqrt{(x_i-x_j)^2+(y_i-y_j)^2}}{\sqrt{W^2+H^2}}
$$

La distancia se normaliza con la diagonal de la imagen.

El IoU mide la superposición:

$$
IoU(A,B)=\frac{area(A\cap B)}{area(A\cup B)}
$$

El coste inicial es:

$$
C(i,j)=0.7D(i,j)+0.3(1-IoU(i,j))
$$

La interfaz permite ajustar el peso de posición; el peso de IoU se calcula como su complemento. El coste máximo inicial es `0.55`.

La asignación húngara de SciPy utiliza columnas ficticias para permitir que una detección quede sin pareja. Los pares reales cuyo coste supera el máximo se consideran no válidos antes de resolver la asignación. Así se evita obligar al algoritmo a aceptar una pareja incompatible.

## 6. Clasificación

- Una pareja válida se clasifica como desplazada cuando su distancia normalizada alcanza el umbral de movimiento.
- Si no alcanza ese umbral, se clasifica como sin cambios.
- Las detecciones de A sin pareja se consideran desaparecidas.
- Las detecciones de B sin pareja se consideran nuevas.

El umbral inicial de movimiento es `0.035` de la diagonal. Debe calibrarse experimentalmente: pequeñas variaciones de la caja o de la cámara pueden influir en la distancia.

## 7. Visualización

- Verde: sin cambios.
- Naranja: desplazado.
- Rojo: desaparecido.
- Azul: nuevo.

Las detecciones asociadas comparten un identificador visible en ambas fotografías. No se dibujan líneas entre coordenadas de imágenes distintas sobre una sola fotografía, porque podrían sugerir una trayectoria física que el sistema no ha demostrado.

## 8. Informe

El informe de texto contiene fecha, rutas de entrada, modelo, umbral de confianza, cantidades globales y detalle por categoría. Si se proporcionan las dos imágenes de resultado, se guarda además una imagen JPG combinada mediante OpenCV.

## 9. Reglas de calidad

- Validar archivos legibles, formato de imagen y dimensiones.
- La primera versión exige dimensiones idénticas; no realiza alineación geométrica ni corrección de perspectiva.
- No alterar las imágenes originales.
- Evitar inferencias de identidad individual.
- Separar pruebas de detección y pruebas de asociación.
- Comparar preprocesamientos con el mismo modelo y umbral.
- Registrar incertidumbre ante detecciones fallidas.

## 10. Limitaciones conocidas

- Perspectivas distintas reducen la precisión de IoU y posición.
- El modelo conoce solo sus clases entrenadas.
- La detección actual procesa cada imagen completa y no utiliza recortes.
- Oclusiones y sombras pueden crear apariciones o desapariciones falsas.
- Dos objetos idénticos pueden asociarse incorrectamente por geometría.
- La iluminación extrema no puede compensarse completamente.
- Una sesión no aprende ni reconoce identidad física persistente.
