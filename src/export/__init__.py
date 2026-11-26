"""Exportación del segmentador YOLO-seg a formatos desplegables (ONNX / TFLite).

- :mod:`src.export.segmenter_export`: exporta el checkpoint y escribe el manifiesto.
- :mod:`src.export.segmenter_parity`: compara instancias PyTorch vs. exportado.
- :mod:`src.export.segmenter_export_eval`: métricas reales del exportado sobre un split.
"""
