from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2


def generate_report(output_path: str | Path, image_a_path: str, image_b_path: str,
                    detections_a: list, detections_b: list, changes: list,
                    model_name: str, confidence_threshold: float,
                    result_a=None, result_b=None) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter(change.change_type for change in changes)
    family_counts = Counter(getattr(detection, "family", None) or "sin clasificar"
                             for detection in detections_a + detections_b)
    category_counts = {}
    for change in changes:
        category_counts.setdefault(change.category, Counter())
        category_counts[change.category][change.change_type] += 1

    lines = [
        "INFORME DE DETECCION DE CAMBIOS",
        "================================",
        f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Imagen inicial: {image_a_path}",
        f"Imagen posterior: {image_b_path}",
        f"Modelo: {model_name}",
        f"Umbral de confianza: {confidence_threshold:.2f}",
        "",
        f"Objetos detectados inicialmente: {len(detections_a)}",
        f"Objetos detectados posteriormente: {len(detections_b)}",
        f"Objetos nuevos: {counts['nuevo']}",
        f"Objetos desaparecidos: {counts['desaparecido']}",
        f"Objetos desplazados: {counts['desplazado']}",
        f"Objetos sin cambios: {counts['sin cambios']}",
        "",
        "Conteo por familia (ambas imagenes):",
        *[f"- {family}: {amount}" for family, amount in sorted(family_counts.items())],
        "",
        "Detalle por categoria:",
    ]

    for category in sorted(category_counts):
        detail = ", ".join(f"{kind}: {amount}" for kind, amount in sorted(category_counts[category].items()))
        lines.append(f"- {category}: {detail}")

    if not category_counts:
        lines.append("- Sin cambios detectados")

    lines.extend(["", "Nota: las asociaciones representan correspondencias por categoria y geometria, no identidad fisica garantizada."])
    output.write_text("\n".join(lines), encoding="utf-8")

    if result_a is not None and result_b is not None:
        combined = cv2.hconcat([result_a, result_b])
        cv2.imwrite(str(output.with_suffix(".jpg")), combined)

    return output
