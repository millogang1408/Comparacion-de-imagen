# Sistema de deteccion y clasificacion de cambios en objetos

Aplicacion de escritorio en Python que compara dos fotografias de un mismo espacio y clasifica cambios por categoria de objeto: nuevos, desaparecidos, desplazados y sin cambios.

## Requisitos

- Windows 11
- Python 3.10 o posterior compatible
- Alrededor de 1 GB libre para el entorno y las dependencias
- Conexion a Internet solo para descargar `yolo11n.pt` la primera vez

## Instalacion

Desde la carpeta del proyecto:

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Ejecucion

```powershell
python main.py
```

## Uso

1. Seleccione la fotografia inicial.
2. Seleccione la fotografia posterior.
3. Ajuste confianza, coste, umbral de movimiento y preprocesamiento.
4. Pulse **Iniciar analisis**.
5. Consulte la tabla y las cajas coloreadas.
6. Use **Guardar imagenes** o **Exportar informe**.

Las cajas se representan sobre las fotografias originales. Los identificadores mostrados son temporales y no representan identidad fisica.

## Modelo

Se utiliza Ultralytics YOLO11 nano (`yolo11n.pt`), version ligera para CPU. Ultralytics descarga el peso automaticamente la primera ejecucion. El modelo conoce 80 categorias COCO, entre ellas silla, mesa, persona, botella y computadora portatil.

El sistema no detectara una categoria que no exista en el conjunto del modelo. Tampoco garantiza que dos apariciones de la misma categoria correspondan al mismo objeto fisico.

## Configuracion recomendada

- Confianza inicial de la interfaz: `0.10`
- Coste asociado inicial: `0.55`
- Umbral de desplazamiento: `0.035`
- Pesos: distancia `0.70`, IoU `0.30`
- Preprocesamiento inicial de la interfaz: `clahe` (contraste local; comparar también con `none`)

## Pruebas

```powershell
venv\Scripts\python -m pytest
```

Las pruebas utilizan detecciones sinteticas para validar de forma determinista preprocesamiento, IoU, emparejamiento, asignaciones no emparejadas y las cuatro clasificaciones. Ejecutelas localmente antes de considerar validada esta rama.

## Documentacion

- `documentation/ARQUITECTURA.md`: diseno tecnico.
- `documentation/MODELO_LIMITACIONES.md`: modelo y limitaciones.
- `documentation/VALIDACION.md`: protocolo de pruebas y resultados reales disponibles.

## Limitaciones

- La perspectiva debe ser similar.
- La asociacion no prueba identidad individual.
- Cambios menores pueden quedar en la clase sin cambios.
- Oclusiones, sombras y luz extrema pueden generar falsos positivos o negativos.
- YOLO solo reconoce las categorias de su conjunto entrenado.
