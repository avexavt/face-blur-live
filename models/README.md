# Модели

Приложение работает локально. Эти файлы уже лежат в репозитории, поэтому при первом запуске ничего скачивать не нужно.

| Файл | Назначение | Источник | Лицензия |
|---|---|---|---|
| `face_landmarker.task` | MediaPipe Face Landmarker для формы `oval`/`box` | [MediaPipe Face Landmarker](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task) | Apache 2.0 |
| `selfie_segmenter.tflite` | MediaPipe Selfie Segmenter, маска человека для формы `head` | [MediaPipe Selfie Segmenter](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite) | Apache 2.0 |
| `blaze_face_short_range.tflite` | MediaPipe BlazeFace, запасной детектор для `head` | [MediaPipe BlazeFace short-range](https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite) | Apache 2.0 |
| `blaze_face_full_range.tflite` | MediaPipe BlazeFace, запасной детектор для `head` | [MediaPipe BlazeFace full-range](https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/latest/blaze_face_full_range.tflite) | Apache 2.0 |
| `face_detection_yunet_2023mar.onnx` | YuNet, основной детектор лиц | [OpenCV Zoo / YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |

Тексты лицензий MediaPipe и YuNet лежат в [`../LICENSES`](../LICENSES).

Модели MediaPipe распространяются по Apache License 2.0: https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE
Модель YuNet распространяется по MIT License: https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE
