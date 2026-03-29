import os
import speech_recognition as sr
from utils.file_manager import save_uploaded_audio
from utils.error_handler import handle_audio_error

# Cache Whisper model — loads once, reused on every call
_whisper_model = None

def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        import whisper
        # tiny = fastest (same accuracy for clear speech), base = slightly better
        _whisper_model = whisper.load_model("tiny")
    return _whisper_model


def recognize_from_audio_file(uploaded_file, language="en-US"):
    """
    Transcribe uploaded WAV.
    Uses Whisper tiny (cached, fast) → falls back to Google STT.
    """
    temp_path = save_uploaded_audio(uploaded_file)

    # Whisper uses 2-letter codes (e.g., 'te' from 'te-IN')
    whisper_lang = language.split("-")[0]

    # ── Whisper ──────────────────────────────────────────────────────────────
    try:
        model = _get_whisper_model()
        result = model.transcribe(
            temp_path,
            language=whisper_lang,  # AI now listens in the chosen language!
            task="transcribe",
            fp16=False,
            verbose=False,
            condition_on_previous_text=True,
        )
        return result["text"].strip()

    except ImportError:
        pass  # not installed

    except Exception:
        pass  # failed — fall through

    # ── Google STT fallback ──────────────────────────────────────────────────
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(temp_path) as source:
            audio = recognizer.record(source)
        # Google needs the full code (e.g., "te-IN")
        return recognizer.recognize_google(audio, language=language)
    except sr.UnknownValueError:
        return "Could not understand the audio."
    except sr.RequestError as e:
        return handle_audio_error(e)
    except Exception as e:
        return handle_audio_error(e)
    finally:
        try:
            os.remove(temp_path)
        except Exception:
            pass