"""Choices shared by data generation, training and the listener."""

PHRASE = "Hey Juniper"

# Phrases that sound close, or contain half of it. They must not trigger.
NEAR_MISSES = [
    "Hey Jupiter", "Hey Jennifer", "Hey June", "Hey Junior", "Hey Julia", "Hey Judy",
    "Hey you", "Hey", "Juniper", "Jupiter", "Hey Jude", "Hey Uniper", "Hey Trooper",
    "Hey, do you know her?", "Hey, you need her", "Say Jupiter", "Hey George",
    "The juniper tree", "A juniper bush", "Juniper berries", "Gin and juniper",
    "Hey Johnny", "Hey, super", "Hey Cooper", "May, June, or July", "Okay Juno",
    "They do prefer", "Hey, soon upper", "Pay Jennifer", "Hey Ginger", "Hey Joe",
]

SAMPLE_RATE = 16_000
FRAME = 400  # 25 ms
HOP = 160  # 10 ms
N_FFT = 512
N_MELS = 40
WINDOW_FRAMES = 148  # 1.5 s of audio
WINDOW_SAMPLES = FRAME + (WINDOW_FRAMES - 1) * HOP

STRIDE_FRAMES = 8  # score every 80 ms
SMOOTH = 3  # average this many scores
QUIET_SCORES = 19  # stay quiet for about 1.5 s after firing
