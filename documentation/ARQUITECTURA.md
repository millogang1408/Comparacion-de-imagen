# Diseño técnico inicial

## 1. Alcance

La aplicación analiza dos fotografías estáticas de un mismo espacio tomadas desde una perspectiva similar. El objetivo es clasificar cambios entre objetos detectados por categoría: nuevos, desaparecidos, desplazados y sin cambios.

El sistema no identifica personas ni objetos individuales con identidad física garantizada. Cuando dos cajas pertenecen a la misma categoría, los relaciona según geometría y posición. Esa asociación es temporal y corresponde solo a una ejecución.

## 2. Flujo de procesamiento

```mermaid
flowchart LR
    A[Imagen A] --> V[Validación]
    B[Imagen B] --> V
    V --> P[Preprocesamiento]
    P --> D[YOLO]
    D --> G[Agrupación por categoría]
    G --> C[Coste geometría-posición]
    C --> H[Algoritmo húngaro]
    H --> K[Clasificación]
    K --> R[Visualización e informe]
```

## 3. Representación de datos

Una detección tendrá:

- `class_id`: identificador numérico de la clase YOLO.
- `class_name`: nombre de la categoría.
- `confidence`: nivel de confianza en el intervalo $[0,1]$.
- `box`: coordenadas $(x_1,y_1,x_2,y_2)$.
- `center`: centro $(x_c,y_c)$.
- `width` y `height`: dimensiones de la caja.

El sistema usará dataclasses para evitar pasar diccionarios inconsistentes entre módulos.

## 4. Preprocesamiento

La primera versión aplicará CLAHE sobre el canal L en espacio LAB solo si mejora una prueba comparativa. También se podrá aplicar normalización global de luminancia opcional. Las imágenes originales se conservarán para el informe y las detectadas en ellas se visualizarán sobre las originales.

La selección disponible será:

- `none`: sin transformación.
- `clahe`: mejora local de contraste.
- `luminance`: normalización de brillo.
- `clahe_luminance`: ambas transformaciones.

CLAHE no elimina diferencias de iluminación ni garantiza mejor detección. Cada modo debe evaluarse con las mismas imágenes.

## 5. Asociación

Las detecciones se agrupan por `class_id`, nunca por nombre solamente. Para cada par de categorías iguales se calcula:

$$
D(i,j)=\frac{\sqrt{(x_i-x_j)^2+(y_i-y_j)^2}}{\sqrt{W^2+H^2}}
$$

La distancia se normaliza con la diagonal de la imagen. $D=0$ significa centros coincidentes y $D=1$ representa una separación máxima proporcional a la diagonal.

El IoU mide la superposición:

$$
IoU(A,B)=\frac{area(A\cap B)}{area(A\cup B)}
$$

El coste inicial propuesto será:

$$
C(i,j)=0.7D(i,j)+0.3(1-IoU(i,j))
$$

Se recomienda una asociación máxima de `0.55`, ajustable por interfaz o código. Los pesos permiten experimentar con posición y forma sin combinar unidades heterogéneas.

`linear_sum_assignment` de SciPy genera una asignación uno a uno sobre una matriz aumentada con columnas ficticias de no-asociación. Cada detección de A puede quedar sin pareja con un coste de rechazo superior al umbral. Los pares reales cuyo coste supera el máximo se marcan como no válidos antes de resolver la asignación. Esto evita que el algoritmo se vea obligado a emparejar detecciones incompatibles y que una pareja inválida bloquee otra asociación válida.

## 6. Clasificación

Dada una asociación válida:

- Si la distancia normalizada de centros es mayor o igual que el umbral `movement_threshold`, se considera desplazado.
- Si no, se considera sin cambios.

El umbral inicial será `0.035` de la diagonal. Esta decisión debe ajustarse experimentalmente; cambios menores pueden deberse a variación de caja o cámara.

Las detecciones A sin asociación son desaparecidas. Las detecciones B sin asociación son nuevas.

## 7. Visualización

- Verde: objeto sin cambios.
- Naranja: objeto desplazado.
- Rojo: objeto desaparecido.
- Azul: objeto nuevo.

Cada caja incluirá categoría y confianza. Las detecciones asociadas compartirán un identificador de pareja visible en ambas fotografías. No se dibujan líneas entre coordenadas de imágenes distintas sobre una sola fotografía, porque esas líneas no representan una trayectoria física.

## 8. Informe

El informe TXT contendrá rutas de entrada, fecha, cantidades globales y detalle por categoría. Cuando exista Pillow, la aplicación podrá generar una imagen combinada de resultados y exportar JPG/PNG. El informe HTML podrá añadirse después si mantiene el alcance académico sin aumentar dependencias.

## 9. Reglas de calidad

- Validar formatos, dimensiones y archivos legibles. La primera versión exige dimensiones idénticas; no realiza alineación geométrica ni corrección de perspectiva.
- No alterar las imágenes originales.
- Evitar inferencias de identidad individual.
- Separar pruebas de detección y pruebas de asociación.
- Comparar preprocesamientos con el mismo modelo y umbral.
- Registrar incertidumbre ante detecciones fallidas.

## 10. Limitaciones conocidas

- Perspectivas distintas reducen la precisión de IoU y posición.
- El modelo conoce solo sus clases entrenadas.
- Oclusiones y sombras pueden crear apariciones o desapariciones falsas.
- Dos objetos idénticos pueden asociarse incorrectamente por geometría.
- La iluminación extrema no puede compensarse completamente.
- Una sesión no aprende ni reconoce identidad física persistente.
