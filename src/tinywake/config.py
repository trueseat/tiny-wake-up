"""Choices shared by data generation, training and the listener."""

PHRASE = "Hej Ada"

# Everything spoken is written as (language, text). The language decides the
# sounds; every voice then says those sounds with its own accent.
PHRASE_FORMS = [
    ("pl", "Hej Ada"), ("pl", "Hej Ada."), ("pl", "Hej Ada!"), ("pl", "Hej Ada?"),
    ("pl", "Hej, Ada"), ("en", "Hey Ahda"),
]

# Phrases that sound close, or contain half of it. They must not trigger.
NEAR_MISSES = [
    ("pl", text) for text in [
        "Hej Ewa", "Hej Aga", "Hej Ala", "Hej Ania", "Hej Asia", "Hej Ata", "Hej Ida",
        "Hej Edek", "Hej Magda", "Hej Wanda", "Hej Jagoda", "Hej Ola", "Hej Anna", "Hej Agata",
        "Hej", "Ada", "Hej tam", "Hej, co tam", "Hej, a co", "Hej, a gdzie", "Hej, rada",
        "Kanada", "zjada", "olej pada", "lepiej siada", "dalej gada", "wczoraj padało",
        "mniej wypada", "tej wady", "kolej na dach", "Hej, dawaj", "Hej, Hania", "Hej, Adela",
    ]
] + [
    ("en", text) for text in [
        "Hey Adam", "Hey Otto", "Hey Ida", "Hey Adele", "Hey Anna", "Hey Etta", "Hey Emma",
        "Hey", "Hey, a dog", "Hey, I do", "Hey, all day", "Hey, how do", "Hey, other",
        "Hey, nada", "Hey, are they", "Hey Amanda", "Hey, not a", "They ought to",
    ]
]

SENTENCES = [
    ("pl", text) for text in [
        "Dzisiaj po południu ma padać deszcz.", "Zostawiłem klucze na stole w kuchni.",
        "Czy możesz mi podać sól?", "Pociąg znowu się spóźnił.", "Zgaś światło w salonie.",
        "Hej, idziesz na obiad?", "Nastaw minutnik na dziesięć minut.", "To dobra rada.",
        "Kiedy zaczyna się spotkanie?", "Ona nigdy tam nie była.",
    ]
] + [
    ("en", text) for text in [
        "What time does the meeting start tomorrow?", "I left my keys on the kitchen table.",
        "Turn the lights down a little, please.", "Could you pass me the salt?",
        "Hey, are you coming to dinner?", "Play something quiet.", "Hey, look at that.",
        "It is going to rain later today.", "Set a timer for ten minutes.",
        "They ordered soup and a sandwich.",
    ]
]

# These start with the whole phrase, so firing on them is expected. Test only.
CONTAINS_PHRASE = [("pl", "Hej Adam"), ("pl", "Hej Adaś")]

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
