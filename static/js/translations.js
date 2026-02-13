/**
 * Sign labels in English, Hindi (Devanagari), and Marathi for A–Z and 0–9.
 * Used for display and TTS language.
 */
const SIGN_TRANSLATIONS = {
  en: {
    A: "A", B: "B", C: "C", D: "D", E: "E", F: "F", G: "G", H: "H", I: "I",
    J: "J", K: "K", L: "L", M: "M", N: "N", O: "O", P: "P", Q: "Q", R: "R",
    S: "S", T: "T", U: "U", V: "V", W: "W", X: "X", Y: "Y", Z: "Z",
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"
  },
  hi: {
    A: "ए", B: "बी", C: "सी", D: "डी", E: "ई", F: "एफ", G: "जी", H: "एच", I: "आई",
    J: "जे", K: "के", L: "एल", M: "एम", N: "एन", O: "ओ", P: "पी", Q: "क्यू", R: "आर",
    S: "एस", T: "टी", U: "यू", V: "वी", W: "डब्ल्यू", X: "एक्स", Y: "वाई", Z: "जेड",
    "0": "शून्य", "1": "एक", "2": "दो", "3": "तीन", "4": "चार",
    "5": "पाँच", "6": "छह", "7": "सात", "8": "आठ", "9": "नौ"
  },
  mr: {
    A: "ए", B: "बी", C: "सी", D: "डी", E: "ई", F: "एफ", G: "जी", H: "एच", I: "आय",
    J: "जे", K: "के", L: "एल", M: "एम", N: "एन", O: "ओ", P: "पी", Q: "क्यू", R: "आर",
    S: "एस", T: "टी", U: "यू", V: "वी", W: "डब्ल्यू", X: "एक्स", Y: "वाय", Z: "झेड",
    "0": "शून्य", "1": "एक", "2": "दोन", "3": "तीन", "4": "चार",
    "5": "पाच", "6": "सहा", "7": "सात", "8": "आठ", "9": "नऊ"
  }
};

/** TTS language codes for Web Speech API */
const TTS_LANG = { en: "en-IN", hi: "hi-IN", mr: "mr-IN" };

function getDisplaySign(sign, langCode) {
  if (sign === undefined || sign === null) return "—";
  if (typeof sign === "number" && sign >= 0 && sign <= 9) sign = String(sign);
  sign = String(sign);
  const lang = SIGN_TRANSLATIONS[langCode] || SIGN_TRANSLATIONS.en;
  return lang[sign] != null ? lang[sign] : sign;
}

function getTTSLang(langCode) {
  return TTS_LANG[langCode] || "en-IN";
}
