import os
import speech_recognition as sr
from utils.file_manager import save_uploaded_audio
from utils.error_handler import handle_audio_error

_whisper_model = None

def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        import whisper
        # tiny = fastest, base = slightly better
        _whisper_model = whisper.load_model("tiny")
    return _whisper_model

def recognize_from_audio_file(uploaded_file, language="en-US"):
    """
    Transcribe uploaded WAV.
    Uses Whisper tiny (cached, fast) → falls back to Google STT.
    """
    temp_path = save_uploaded_audio(uploaded_file)

    # ── FIX: Ensure correct language mapping ──
    # Whisper uses 'te', 'hi', 'en'. Google uses 'te-IN', 'hi-IN', 'en-US'.
    whisper_lang = language.split("-")[0].lower()

    try:
        model = _get_whisper_model()
        
        # We set condition_on_previous_text=False to prevent "hallucinations" 
        # or it repeating text from a previous failed detection.
        result = model.transcribe(
            temp_path,
            language=whisper_lang,
            task="transcribe",
            fp16=False,
            verbose=False,
            condition_on_previous_text=False, 
        )
        
        # If whisper fails to return meaningful text, we jump to Google
        text = result.get("text", "").strip()
        if text:
            return text

    except Exception:
        # If Whisper fails (e.g., memory issues), we fallback gracefully
        pass 

    # ── Google STT fallback ──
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
        # Clean up the temp file
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass