try:
    import audio.tools
    import audio.stft
    import audio.audio_processing
except ModuleNotFoundError:
    import preprocessing.audio.tools
    import preprocessing.audio.stft
    import preprocessing.audio.audio_processing
