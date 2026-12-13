# SpeakFlow

![License](https://img.shields.io/badge/License-MIT-green.svg)
![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey.svg)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)

Live captions for whatever your PC is playing. SpeakFlow records system audio on Windows, transcribes it locally with Whisper large-v3-turbo, and can translate English speech into Spanish, French or German, all in a small desktop window.

Everything runs on your machine. No API keys and no cloud calls after the models are downloaded.

## Demo

| Transcription | Translation |
| --- | --- |
| [![Transcription demo](https://img.youtube.com/vi/-lypvEV-zt4/mqdefault.jpg)](https://youtu.be/-lypvEV-zt4) | [![Translation demo](https://img.youtube.com/vi/ytvD_oIRmM4/mqdefault.jpg)](https://youtu.be/ytvD_oIRmM4) |

## Features

- **System audio capture** through WASAPI loopback, so it works with calls, videos and games without a virtual cable.
- **Local transcription** with `openai/whisper-large-v3-turbo` through Hugging Face Transformers.
- **Translation** from English to Spanish, French or German with Helsinki-NLP Opus-MT models. Text already in the target language is passed through as is.
- **GPU acceleration** with CUDA and float16 when a GPU is available, with a CPU fallback.
- **Cleaner output:** noise reduction, silent chunks skipped, repeated words removed, and a cache for repeated translations.
- **Responsive UI:** recording, transcription and the Tkinter window run on separate threads.

## How it works

```
system audio (WASAPI loopback)
   │  6-second chunks
   ▼
record thread ──► queue ──► transcription thread
                              ├─ resample to 16 kHz mono, noise reduction
                              ├─ Whisper large-v3-turbo (batches of up to 4 chunks)
                              ├─ langdetect: already in the target language?
                              └─ Opus-MT translation (cached)
                                    ▼
                              Tkinter window with live text and word count
```

## Requirements

- Windows 10 or 11 (loopback capture uses `pyaudiowpatch`, which is Windows only)
- Python 3.8 or newer, with Tkinter (included in the python.org installer)
- An NVIDIA GPU with CUDA is recommended. It also runs on CPU, but much slower.

## Quick start

```powershell
git clone https://github.com/Blancochuy/SpeakFlow.git
cd SpeakFlow
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

The first run downloads the Whisper and translation models from Hugging Face, which takes a while.
For GPU support, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) before the other requirements.

## Usage

1. Play any audio on your PC.
2. Pick the output language: English (transcription only), Spanish, French or German.
3. Click **Start**. Text appears in the window as each chunk is processed.
4. Click **Stop** to end the session, or **Clear** to reset the text.

Logs are written to `app.log`.

## Project structure

```
SpeakFlow/
├── main.py                   # entry point: builds the manager and the window
├── transcription_manager.py  # audio capture, Whisper, translation, threading
├── gui_app.py                # Tkinter interface
├── audio_utils.py            # text cleanup helpers
└── logging_config.py         # console and file logging
```

Chunk length and batch size are set in `main.py`:

```python
TranscriptionManager(batch_size=4, record_seconds=6, overlap_seconds=1.5)
```

## Troubleshooting

**"Audio device not found"**: check that your default output device supports loopback:

```powershell
python -c "import pyaudiowpatch; print(pyaudiowpatch.PyAudio().get_default_wasapi_loopback())"
```

If it fails, change the default playback device in Windows sound settings.

**Slow transcription**: check that PyTorch sees your GPU with `python -c "import torch; print(torch.cuda.is_available())"`. If it prints `False`, reinstall PyTorch with CUDA support.

## Roadmap

- Microphone input
- Translation from languages other than English

## Credits

- [OpenAI Whisper](https://huggingface.co/openai/whisper-large-v3-turbo) for transcription
- [Helsinki-NLP Opus-MT](https://huggingface.co/Helsinki-NLP) for translation
- [PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch) for WASAPI loopback

## License

[MIT](LICENSE) © 2025 Jesus Blanco Castillo
