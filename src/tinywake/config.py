"""Choices shared by data generation, training and the listener."""

PHRASE = "Hey Ada"

# Phrases that sound close, or contain half of it. They must not trigger.
NEAR_MISSES = [
    "Hey Ava", "Hey Ida", "Hey Adam", "Hey Eva", "Hey Ainsley", "Hey Amy", "Hey Abe",
    "Hey Alan", "Hey Eddie", "Hey Aiden", "Hey April", "Hey Etta", "Hey Edda", "Hey Jada",
    "Hey Dana", "Hey David", "Hey Data", "Hey you", "Hey", "Ada", "Okay Ada",
    "Say data", "Play data", "They ate a", "Hey, a day", "Hey, they", "Hey, either",
    "Hey, Laida", "Hey, eight", "Day after", "The data", "Hey, a dog", "Hated her",
    "Pay later", "Hey, later", "Made a", "Stayed a day", "Hey, wait a minute",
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
