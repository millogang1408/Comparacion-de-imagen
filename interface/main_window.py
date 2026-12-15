import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
import threading
import queue

import cv2
from PIL import Image, ImageTk

from association.classification import classify_changes, summarize_changes
from association.matching import associate
from interface.results_view import draw_results, draw_legend
from models.open_vocabulary_detector import OpenVocabularyDetector
from processing.image_validation import load_image, validate_image_pair
from processing.preprocessing import preprocess
from reports.report_generator import generate_report


class MainWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Detector de cambios en objetos")
        self.root.geometry("1180x760")
        self.root.minsize(760, 560)

        self.image_a_path = tk.StringVar()
        self.image_b_path = tk.StringVar()
        self.status = tk.StringVar(value="Seleccione dos fotografías.")
        self.confidence = tk.DoubleVar(value=0.10)
        self.max_cost = tk.DoubleVar(value=0.55)
        self.movement = tk.DoubleVar(value=0.035)
        self.alpha = tk.DoubleVar(value=0.70)
        self.preprocess_mode = tk.StringVar(value="clahe")

        self.original_a = None
        self.original_b = None
        self.result_a = None
        self.result_b = None
        self.detections_a = []
        self.detections_b = []
        self.matches = []
        self.changes = []
        self.preview_sources = {"a": None, "b": None}
        self.resize_job = None
        self.analysis_queue = queue.Queue()
        self.analysis_poll_job = None

        self._build_ui()
        self.root.bind("<Configure>", self._schedule_preview_resize)

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")
        top.columnconfigure(1, weight=1)

        ttk.Label(top, text="Imagen inicial:").grid(row=0, column=0, sticky="w")
        ttk.Entry(top, textvariable=self.image_a_path).grid(row=0, column=1, padx=5, sticky="ew")
        ttk.Button(top, text="Examinar", command=lambda: self._select_image(self.image_a_path)).grid(row=0, column=2)

        ttk.Label(top, text="Imagen posterior:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(top, textvariable=self.image_b_path).grid(row=1, column=1, padx=5, pady=4, sticky="ew")
        ttk.Button(top, text="Examinar", command=lambda: self._select_image(self.image_b_path)).grid(row=1, column=2, pady=4)

        controls = ttk.LabelFrame(self.root, text="Configuración", padding=8)
        controls.pack(fill="x", padx=8)
        for column in range(6):
            controls.columnconfigure(column, weight=1 if column in (1, 3, 5) else 0)

        ttk.Label(controls, text="Confianza:").grid(row=0, column=0)
        ttk.Scale(controls, from_=0.05, to=0.90, variable=self.confidence, length=150).grid(row=0, column=1)
        ttk.Label(controls, text="Coste máximo:").grid(row=0, column=2, padx=(12, 0))
        ttk.Scale(controls, from_=0.20, to=1.20, variable=self.max_cost, length=150).grid(row=0, column=3)
        ttk.Label(controls, text="Desplazamiento:").grid(row=0, column=4, padx=(12, 0))
        ttk.Scale(controls, from_=0.010, to=0.150, variable=self.movement, length=150).grid(row=0, column=5)

        ttk.Label(controls, text="Preprocesamiento:").grid(row=1, column=0, pady=6)
        ttk.Combobox(controls, textvariable=self.preprocess_mode, state="readonly", width=18,
                     values=("none", "clahe", "luminance", "clahe_luminance")).grid(row=1, column=1)
        ttk.Label(controls, text="Peso posición:").grid(row=1, column=2)
        ttk.Scale(controls, from_=0.0, to=1.0, variable=self.alpha, length=150).grid(row=1, column=3)

        self.analyze_button = ttk.Button(controls, text="Iniciar análisis", command=self._start_analysis)
        self.analyze_button.grid(row=1, column=4, padx=12)
        ttk.Button(controls, text="Guardar imágenes", command=self._save_images).grid(row=1, column=5)

        content = ttk.PanedWindow(self.root, orient="horizontal")
        content.pack(fill="both", expand=True, padx=8, pady=8)

        preview = ttk.Frame(content)
        table_frame = ttk.Frame(content)
        content.add(preview, weight=3)
        content.add(table_frame, weight=2)

        preview_images = ttk.Frame(preview)
        preview_images.pack(fill="both", expand=True)
        preview_images.columnconfigure(0, weight=1)
        preview_images.columnconfigure(1, weight=1)
        preview_images.rowconfigure(0, weight=1)

        self.preview_a = ttk.Label(preview_images, text="Imagen inicial", anchor="center")
        self.preview_a.grid(row=0, column=0, sticky="nsew", padx=3)
        self.preview_b = ttk.Label(preview_images, text="Imagen posterior", anchor="center")
        self.preview_b.grid(row=0, column=1, sticky="nsew", padx=3)

        ttk.Label(table_frame, text="Cambios clasificados").pack(anchor="w")
        columns = ("categoria", "tipo", "confianza", "desplazamiento")
        self.table = ttk.Treeview(table_frame, columns=columns, show="headings", height=18)
        headings = ("Categoría", "Tipo", "Conf. máx.", "Desplazamiento")
        for column, heading in zip(columns, headings):
            self.table.heading(column, text=heading)
            self.table.column(column, width=125)
        self.table.pack(fill="both", expand=True)

        summary_row = ttk.Frame(table_frame)
        summary_row.pack(fill="x", pady=6)
        self.summary_label = ttk.Label(summary_row, text="Resumen: sin análisis")
        self.summary_label.pack(side="left")
        ttk.Button(summary_row, text="Exportar informe", command=self._export_report).pack(side="right")

        status_bar = ttk.Frame(self.root, padding=(8, 4))
        status_bar.pack(fill="x")
        ttk.Label(status_bar, textvariable=self.status).pack(side="left", fill="x", expand=True)
        self.progress = ttk.Progressbar(status_bar, orient="horizontal", mode="indeterminate", length=220)
        self.progress.pack(side="right", padx=(8, 0))

    def _select_image(self, variable: tk.StringVar):
        path = filedialog.askopenfilename(title="Seleccionar fotografía",
                                          filetypes=(("Imágenes", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),))
        if path:
            variable.set(path)
            # Un nuevo archivo invalida los resultados anteriores para evitar
            # exportar un análisis viejo asociado a rutas nuevas.
            self.result_a = None
            self.result_b = None
            self.detections_a = []
            self.detections_b = []
            self.matches = []
            self.changes = []
            for row in self.table.get_children():
                self.table.delete(row)
            self.summary_label.configure(text="Resumen: sin análisis")
            self.status.set("Imágenes actualizadas. Inicie un nuevo análisis.")
            try:
                image = load_image(path)
                if variable is self.image_a_path:
                    self.original_a = image
                else:
                    self.original_b = image

                # Al cambiar cualquiera de las entradas, ambas vistas vuelven
                # a las fotos originales y no mezclan una foto nueva con
                # resultados anotados de un análisis anterior.
                self.preview_sources["a"] = self.original_a
                self.preview_sources["b"] = self.original_b
                self._show_preview_pair()
            except Exception as error:
                messagebox.showerror("Error de imagen", str(error))

    def _show_preview_pair(self):
        width = min(
            max(120, self.preview_a.winfo_width() - 8),
            max(120, self.preview_b.winfo_width() - 8),
        )
        height = min(
            max(120, self.preview_a.winfo_height() - 8),
            max(120, self.preview_b.winfo_height() - 8),
        )

        for side, label in (("a", self.preview_a), ("b", self.preview_b)):
            image_bgr = self.preview_sources[side]
            if image_bgr is None:
                continue

            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image_rgb)
            image.thumbnail((width, height), Image.Resampling.LANCZOS)

            canvas = Image.new("RGB", (width, height), (238, 238, 238))
            x = (width - image.width) // 2
            y = (height - image.height) // 2
            canvas.paste(image, (x, y))

            photo = ImageTk.PhotoImage(canvas)
            label.configure(image=photo, text="")
            label.image = photo

    def _schedule_preview_resize(self, _event=None):
        if self.resize_job is not None:
            self.root.after_cancel(self.resize_job)

        def resize_previews():
            self.resize_job = None
            self._show_preview_pair()

        self.resize_job = self.root.after(120, resize_previews)

    def _start_analysis(self):
        if not self.image_a_path.get() or not self.image_b_path.get():
            messagebox.showwarning("Faltan imágenes", "Seleccione ambas fotografías.")
            return

        # Leer todas las variables Tk en el hilo principal antes de iniciar el worker.
        config = {
            "path_a": self.image_a_path.get(),
            "path_b": self.image_b_path.get(),
            "confidence": self.confidence.get(),
            "max_cost": self.max_cost.get(),
            "movement": self.movement.get(),
            "alpha": self.alpha.get(),
            "preprocess_mode": self.preprocess_mode.get(),
        }
        self.status.set("Procesando imágenes...")
        self.analyze_button.configure(state="disabled")
        self.progress.start(10)
        self.analysis_poll_job = self.root.after(100, self._poll_analysis_queue)
        threading.Thread(target=self._analyze, args=(config,), daemon=True).start()

    def _analyze(self, config):
        try:
            image_a = load_image(config["path_a"])
            image_b = load_image(config["path_b"])
            width, height = validate_image_pair(image_a, image_b)

            processed_a = preprocess(image_a, config["preprocess_mode"])
            processed_b = preprocess(image_b, config["preprocess_mode"])

            detector = OpenVocabularyDetector(confidence_threshold=config["confidence"])
            detections_a = detector.detect(processed_a, config["confidence"])
            detections_b = detector.detect(processed_b, config["confidence"])

            beta = 1.0 - config["alpha"]
            matches, disappeared, new = associate(
                detections_a, detections_b, width, height,
                max_cost=config["max_cost"], alpha=config["alpha"], beta=beta,
            )
            changes = classify_changes(matches, disappeared, new, config["movement"])

            result_a, result_b = draw_results(image_a, image_b, detections_a, detections_b,
                                              changes, matches)
            result_a = draw_legend(result_a)
            result_b = draw_legend(result_b)

            payload = (result_a, result_b, detections_a, detections_b, matches, changes)
            self.analysis_queue.put(("success", payload))
        except Exception as error:
            self.analysis_queue.put(("error", error))

    def _poll_analysis_queue(self):
        try:
            result_type, payload = self.analysis_queue.get_nowait()
        except queue.Empty:
            self.analysis_poll_job = self.root.after(100, self._poll_analysis_queue)
            return

        self.analysis_poll_job = None
        if result_type == "error":
            self._analysis_error(payload)
            return

        (self.result_a, self.result_b, self.detections_a, self.detections_b,
         self.matches, self.changes) = payload
        self._present_results()

    def _present_results(self):
        self.progress.stop()
        self.analyze_button.configure(state="normal")
        self.preview_sources["a"] = self.result_a
        self.preview_sources["b"] = self.result_b
        self._show_preview_pair()

        for row in self.table.get_children():
            self.table.delete(row)

        for change in self.changes:
            if change.detection_a is not None:
                confidence = change.detection_a.confidence
                if change.detection_b is not None:
                    confidence = max(confidence, change.detection_b.confidence)
            else:
                confidence = change.detection_b.confidence

            distance = f"{change.normalized_distance:.4f}" if change.detection_a and change.detection_b else "-"
            self.table.insert("", "end", values=(change.category, change.change_type,
                                                  f"{confidence:.2f}", distance))

        summary = summarize_changes(self.changes)
        self.summary_label.configure(text=(
            f"Nuevos: {summary['nuevo']} | Desaparecidos: {summary['desaparecido']} | "
            f"Desplazados: {summary['desplazado']} | Sin cambios: {summary['sin cambios']}"
        ))
        self.status.set("Análisis completado.")

    def _analysis_error(self, error: Exception):
        self.progress.stop()
        self.analyze_button.configure(state="normal")
        self.status.set("El análisis no pudo completarse.")
        messagebox.showerror("Error durante el análisis", str(error))

    def _save_images(self):
        if self.result_a is None or self.result_b is None:
            messagebox.showwarning("Sin resultados", "Primero debe completar el análisis.")
            return

        folder = filedialog.askdirectory(title="Seleccionar carpeta para guardar")
        if folder:
            cv2.imwrite(str(Path(folder) / "imagen_inicial_resultado.jpg"), self.result_a)
            cv2.imwrite(str(Path(folder) / "imagen_posterior_resultado.jpg"), self.result_b)
            cv2.imwrite(str(Path(folder) / "resultado_combinado.jpg"), cv2.hconcat([self.result_a, self.result_b]))
            messagebox.showinfo("Imágenes guardadas", "Las imágenes se guardaron en la carpeta seleccionada.")

    def _export_report(self):
        if self.result_a is None or self.result_b is None:
            messagebox.showwarning("Sin resultados", "Primero debe completar el análisis.")
            return

        path = filedialog.asksaveasfilename(title="Guardar informe",
                                            defaultextension=".txt",
                                            filetypes=(("Texto", "*.txt"),))
        if path:
            generate_report(path, self.image_a_path.get(), self.image_b_path.get(),
                            self.detections_a, self.detections_b, self.changes,
                            "yolov8s-worldv2.pt", self.confidence.get(),
                            self.result_a, self.result_b)
            messagebox.showinfo("Informe exportado", f"Informe guardado en:\n{path}")


def run_app():
    root = tk.Tk()
    MainWindow(root)
    root.mainloop()
