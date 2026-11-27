import difflib
from words_common import WORD_DISPLAY, load_phrase_metadata

# Common conversational vocabulary ordered roughly by everyday usefulness
COMMON_WORDS = [
    "HELLO", "HI", "HEY", "BYE", "GOODBYE", "PLEASE", "THANK", "THANKS", "YOU",
    "SORRY", "LOVE", "YES", "NO", "OK", "OKAY", "FINE", "GOOD", "BAD", "GREAT",
    "MORNING", "NIGHT", "AFTERNOON", "EVENING", "HELP", "NEED", "WANT", "LIKE",
    "WATER", "FOOD", "EAT", "DRINK", "HUNGRY", "THIRSTY", "BATHROOM", "TOILET",
    "HOME", "SCHOOL", "COLLEGE", "WORK", "FRIEND", "FAMILY", "MOM", "DAD",
    "NAME", "MY", "YOUR", "ME", "WE", "THEY", "HE", "SHE", "IT", "THIS", "THAT",
    "WHAT", "WHERE", "WHEN", "WHO", "WHY", "HOW", "ARE", "IS", "AM", "WAS",
    "WERE", "CAN", "COULD", "WILL", "WOULD", "HAVE", "HAS", "DO", "DOES", "DID",
    "GO", "COME", "WAIT", "STOP", "START", "LOOK", "SEE", "HEAR", "SPEAK", "SIGN",
    "TALK", "READ", "WRITE", "LEARN", "TEACH", "UNDERSTAND", "KNOW", "THINK",
    "FEEL", "HAPPY", "SAD", "TIRED", "SICK", "PAIN", "DOCTOR", "HOSPITAL",
    "PHONE", "CALL", "MESSAGE", "TIME", "TODAY", "TOMORROW", "YESTERDAY", "NOW",
    "LATER", "SOON", "ALWAYS", "NEVER", "MAYBE", "SURE", "WELCOME", "EXCUSE",
    "NICE", "MEET", "AGAIN", "MORE", "LESS", "BIG", "SMALL", "HOT", "COLD",
    "OPEN", "CLOSE", "GIVE", "TAKE", "MAKE", "PLAY", "WALK", "RUN", "SIT", "STAND",
    "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "ZERO",
    "CAT", "DOG", "BOOK", "PEN", "CAR", "BUS", "TRAIN", "ROOM", "DOOR", "TEA",
    "COFFEE", "MILK", "BREAD", "RICE", "APPLE", "MONEY", "BAG", "KEY",
]


def _vocabulary():
    words = list(COMMON_WORDS)
    seen = set(words)
    for display in WORD_DISPLAY.values():
        for part in display.upper().split():
            if part not in seen:
                words.append(part)
                seen.add(part)
    for key in load_phrase_metadata().keys():
        k = key.upper()
        if k not in seen:
            words.append(k)
            seen.add(k)
    return words


def get_active_token(sentence):
    """Return the trailing word currently being typed, or '' if sentence ends with space."""
    if not sentence or sentence.endswith(" "):
        return ""
    return sentence.split(" ")[-1].strip()


def suggest_words(token, limit=3):
    """Return top-N prefix and fuzzy matches for an uppercase partial/misspelled word."""
    token = token.strip().upper()
    if not token:
        return []

    vocab = _vocabulary()
    results = []
    seen = set()

    # Exact prefix matches first (prefer shorter common words)
    prefix_matches = [w for w in vocab if w.startswith(token)]
    prefix_matches.sort(key=lambda w: (len(w), w))
    for w in prefix_matches:
        if w not in seen:
            results.append(w)
            seen.add(w)
        if len(results) >= limit:
            return results

    # Fuzzy close matches next
    fuzzy = difflib.get_close_matches(token, vocab, n=limit * 2, cutoff=0.6)
    for w in fuzzy:
        if w not in seen:
            results.append(w)
            seen.add(w)
        if len(results) >= limit:
            break
    return results


def autocorrect_token(token):
    """Return corrected word if token is not in vocabulary and has a strong match."""
    token = token.strip().upper()
    if len(token) < 2:
        return token
    vocab = set(_vocabulary())
    if token in vocab:
        return token
    matches = difflib.get_close_matches(token, list(vocab), n=1, cutoff=0.78)
    return matches[0] if matches else token


def replace_active_token(sentence, replacement, append_space=True):
    """Replace the trailing word in `sentence` with `replacement`."""
    replacement = replacement.strip().upper()
    if not replacement:
        return sentence
    if not sentence or sentence.endswith(" "):
        out = sentence + replacement
    else:
        head, _sep, _tail = sentence.rpartition(" ")
        out = f"{head} {replacement}" if head else replacement
    return out + (" " if append_space else "")
