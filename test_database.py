from src.database import save_prediction, get_prediction_history

result = save_prediction(
    emotion="Happy",
    confidence=85.50,
    audio_filename="test_audio.wav"
)

print("INSERT RESULT:", result)

history = get_prediction_history()
print("PREDICTION HISTORY:", history)