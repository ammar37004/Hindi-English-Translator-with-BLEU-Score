import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from nltk.translate.bleu_score import sentence_bleu
import nltk

nltk.download('punkt')

nltk.download('punkt')
word_pairs = [
    ("hello", "नमस्ते"), ("thank you", "धन्यवाद"), ("yes", "हाँ"), ("no", "नहीं"),
    ("love", "प्यार"), ("happy", "खुश"), ("sad", "दुखी"), ("angry", "गुस्सा"),
    ("food", "खाना"), ("water", "पानी"), ("sun", "सूरज"), ("moon", "चाँद"),
    ("star", "तारा"), ("tree", "पेड़"), ("flower", "फूल"), ("dog", "कुत्ता"),
    ("cat", "बिल्ली"), ("bird", "पक्षी"), ("fish", "मछली"), ("house", "घर"),
    ("car", "कार"), ("book", "किताब"), ("pen", "कलम"), ("computer", "कंप्यूटर"),
    ("phone", "फोन"), ("music", "संगीत"), ("movie", "फिल्म"), ("friend", "दोस्त"),
    ("family", "परिवार"), ("work", "काम"), ("school", "स्कूल"), ("teacher", "शिक्षक"),
    ("student", "छात्र"), ("doctor", "डॉक्टर"), ("nurse", "नर्स"), ("police", "पुलिस"),
    ("fire", "आग"), ("mountain", "पहाड़"), ("river", "नदी"), ("ocean", "समुद्र"),
    ("beach", "समुद्र तट"), ("forest", "जंगल"), ("city", "शहर"), ("village", "गाँव"),
    ("country", "देश"), ("world", "दुनिया"), ("time", "समय"), ("day", "दिन"),
    ("night", "रात"), ("morning", "सुबह"), ("evening", "शाम"), ("summer", "गर्मी"),
    ("winter", "सर्दी"), ("spring", "वसंत"), ("autumn", "पतझड़"), ("rain", "बारिश"),
    ("snow", "बर्फ"), ("wind", "हवा"), ("cloud", "बादल"), ("sky", "आकाश"),
    ("earth", "पृथ्वी"), ("fire", "आग"), ("air", "वायु"), ("metal", "धातु"),
    ("wood", "लकड़ी"), ("gold", "सोना"), ("silver", "चाँदी"), ("money", "पैसा"),
    ("business", "व्यापार"), ("job", "नौकरी"), ("office", "कार्यालय"), ("meeting", "बैठक"),
    ("presentation", "प्रस्तुति"), ("project", "परियोजना"), ("team", "टीम"), ("leader", "नेता"),
    ("employee", "कर्मचारी"), ("customer", "ग्राहक"), ("product", "उत्पाद"), ("service", "सेवा"),
    ("quality", "गुणवत्ता"), ("price", "कीमत"), ("market", "बाज़ार"), ("economy", "अर्थव्यवस्था"),
    ("government", "सरकार"), ("law", "कानून"), ("justice", "न्याय"), ("freedom", "स्वतंत्रता"),
    ("peace", "शांति"), ("war", "युद्ध"), ("health", "स्वास्थ्य"), ("disease", "बीमारी"),
    ("medicine", "दवा"), ("hospital", "अस्पताल"), ("clinic", "क्लिनिक"), ("exercise", "व्यायाम"),
    ("sport", "खेल"), ("game", "खेल"), ("play", "खेलना"), ("win", "जीतना"),
    ("lose", "हारना"), ("draw", "ड्रा"), ("competition", "प्रतियोगिता"), ("race", "दौड़"),
    ("jump", "कूदना"), ("run", "दौड़ना"), ("walk", "चलना"), ("dance", "नृत्य"),
    ("sing", "गाना"), ("laugh", "हँसना"), ("cry", "रोना"), ("sleep", "सोना"),
    ("wake", "जागना"), ("eat", "खाना"), ("drink", "पीना"), ("cook", "पकाना"),
    ("clean", "साफ करना"), ("wash", "धोना"), ("iron", "इस्त्री करना"), ("sew", "सिलना"),
    ("plant", "पौधा"), ("grow", "बढ़ना"), ("harvest", "फसल"), ("farm", "खेत"),
    ("animal", "जानवर"), ("insect", "कीड़ा"), ("butterfly", "तितली"), ("bee", "मधुमक्खी"),
    ("ant", "चींटी"), ("spider", "मकड़ी"), ("snake", "साँप"), ("tiger", "बाघ"),
    ("lion", "शेर"), ("elephant", "हाथी"), ("monkey", "बंदर"), ("bear", "भालू"),
    ("wolf", "भेड़िया"), ("fox", "लोमड़ी"), ("deer", "हिरण"), ("rabbit", "खरगोश"),
    ("mouse", "चूहा"), ("rat", "चूहा"), ("cow", "गाय"), ("bull", "बैल"),
    ("goat", "बकरी"), ("sheep", "भेड़"), ("pig", "सूअर"), ("horse", "घोड़ा"),
    ("donkey", "गधा"), ("chicken", "मुर्गी"), ("duck", "बत्तख"), ("goose", "हंस"),
    ("turkey", "टर्की"), ("pigeon", "कबूतर"), ("parrot", "तोता"), ("peacock", "मोर"),
    ("eagle", "चील"), ("owl", "उल्लू"), ("bat", "चमगादड़"), ("whale", "व्हेल"),
    ("shark", "शार्क"), ("dolphin", "डॉल्फिन"), ("octopus", "ऑक्टोपस"), ("crab", "केकड़ा"),
    ("shrimp", "झींगा"), ("lobster", "लॉबस्टर"), ("oyster", "सीप"), ("clam", "सीप"),
    ("snail", "घोंघा"), ("worm", "कीड़ा"), ("fruit", "फल"), ("vegetable", "सब्जी"),
    ("apple", "सेब"), ("banana", "केला"), ("orange", "संतरा"), ("grape", "अंगूर"),
    ("strawberry", "स्ट्रॉबेरी"), ("mango", "आम"), ("pineapple", "अनानास"), ("watermelon", "तरबूज"),
    ("coconut", "नारियल"), ("papaya", "पपीता"), ("guava", "अमरूद"), ("pomegranate", "अनार"),
    ("lemon", "नींबू"), ("lime", "नींबू"), ("fig", "अंजीर"), ("date", "खजूर"),
    ("apricot", "खुबानी"), ("peach", "आड़ू"), ("plum", "आलूबुखारा"), ("cherry", "चेरी"),
    ("potato", "आलू"), ("tomato", "टमाटर"), ("onion", "प्याज"), ("garlic", "लहसुन"),
    ("ginger", "अदरक"), ("carrot", "गाजर"), ("beetroot", "चुकंदर"), ("radish", "मूली"),
    ("cucumber", "खीरा"), ("pumpkin", "कद्दू"), ("eggplant", "बैंगन"), ("spinach", "पालक"),
    ("cabbage", "पत्तागोभी"), ("cauliflower", "फूलगोभी"), ("broccoli", "ब्रोकली"), ("peas", "मटर"),
    ("beans", "फलियाँ"), ("lentils", "दाल"), ("rice", "चावल"), ("wheat", "गेहूँ"),
    ("corn", "मक्का"), ("barley", "जौ"), ("oats", "जई"), ("rye", "राई"),
    ("millet", "बाजरा"), ("sorghum", "ज्वार"), ("sugar", "चीनी"), ("salt", "नमक"),
    ("pepper", "मिर्च"), ("oil", "तेल"), ("vinegar", "सिरका"), ("sauce", "सॉस"),
    ("spice", "मसाला"), ("herb", "जड़ी-बूटी"), ("tea", "चाय"), ("coffee", "कॉफी"),
    ("juice", "रस"), ("milk", "दूध"), ("yogurt", "दही"), ("cheese", "पनीर"),
    ("butter", "मक्खन"), ("cream", "क्रीम"), ("ice cream", "आइसक्रीम"), ("cake", "केक"),
    ("bread", "रोटी"), ("biscuit", "बिस्कुट"), ("cookie", "कुकी"), ("chocolate", "चॉकलेट"),
    ("candy", "कैंडी"), ("honey", "शहद"), ("jam", "जाम"), ("soup", "सूप"),
    ("salad", "सलाद"), ("sandwich", "सैंडविच"), ("burger", "बर्गर"), ("pizza", "पिज्जा"),
    ("pasta", "पास्ता"), ("noodles", "नूडल्स"), ("dumpling", "मोमो"), ("sushi", "सुशी"),
    ("curry", "करी"), ("biryani", "बिरयानी"), ("pilaf", "पुलाव"), ("kebab", "कबाब"),
    ("steak", "स्टीक"), ("roast", "भुना हुआ"), ("fry", "तला हुआ"), ("boil", "उबला हुआ"),
    ("bake", "बेक किया हुआ"), ("grill", "ग्रिल किया हुआ"), ("steam", "भाप में पका हुआ"), ("raw", "कच्चा"),
    ("ripe", "पका हुआ"), ("fresh", "ताजा"), ("stale", "बासी"), ("delicious", "स्वादिष्ट"),
    ("tasty", "स्वादिष्ट"), ("spicy", "मसालेदार"), ("sweet", "मीठा"), ("sour", "खट्टा"),
    ("bitter", "कड़वा"), ("salty", "नमकीन"), ("hot", "गरम"), ("cold", "ठंडा"),
    ("cool", "ठंडा"), ("warm", "गुनगुना"), ("freeze", "जमना"), ("melt", "पिघलना"),
    ("solid", "ठोस"), ("liquid", "तरल"), ("gas", "गैस"), ("vapor", "वाष्प"),
    ("smoke", "धुआँ"), ("dust", "धूल"), ("mud", "कीचड़"), ("sand", "रेत"),
    ("stone", "पत्थर"), ("rock", "चट्टान"), ("mountain", "पर्वत"), ("hill", "पहाड़ी"),
    ("valley", "घाटी"), ("cave", "गुफा"), ("desert", "रेगिस्तान"), ("island", "द्वीप"),
    ("continent", "महाद्वीप"), ("ocean", "महासागर"), ("sea", "समुद्र"), ("lake", "झील"),
    ("pond", "तालाब"), ("stream", "नाला"), ("waterfall", "झरना"), ("wave", "लहर"),
    ("tide", "ज्वार-भाटा"), ("coast", "तट"), ("shore", "किनारा"), ("beach", "समुद्र तट"),
    ("harbour", "बंदरगाह"), ("port", "पत्तन"), ("dock", "गोदी"), ("ship", "जहाज"),
    ("boat", "नाव"), ("sail", "पाल"), ("anchor", "लंगर"), ("lighthouse", "प्रकाशस्तंभ"),
    ("bridge", "पुल"), ("road", "सड़क"), ("street", "गली"), ("path", "रास्ता"),
    ("railway", "रेलवे"), ("train", "रेलगाड़ी"), ("bus", "बस"), ("taxi", "टैक्सी"),
    ("bicycle", "साइकिल"), ("motorcycle", "मोटरसाइकिल"), ("airplane", "हवाई जहाज"), ("helicopter", "हेलीकाप्टर"),
    ("rocket", "रॉकेट"), ("satellite", "उपग्रह"), ("space station", "अंतरिक्ष स्टेशन"), ("astronaut", "अंतरिक्ष यात्री"),
    ("planet", "ग्रह"), ("galaxy", "आकाशगंगा"), ("universe", "ब्रह्मांड"), ("atom", "परमाणु"),
    ("molecule", "अणु"), ("cell", "कोशिका"), ("tissue", "ऊतक"), ("organ", "अंग"),
    ("heart", "दिल"), ("brain", "दिमाग"), ("lung", "फेफड़ा"), ("liver", "जिगर"),
    ("kidney", "गुर्दा"), ("stomach", "पेट"), ("intestine", "आंत"), ("muscle", "मांसपेशी"),
    ("bone", "हड्डी"), ("blood", "खून"), ("vein", "नस"), ("artery", "धमनी"),
    ("skin", "त्वचा"), ("hair", "बाल"), ("nail", "नाखून"), ("tooth", "दांत"),
    ("eye", "आंख"), ("ear", "कान"), ("nose", "नाक"), ("mouth", "मुंह"),
    ("tongue", "जीभ"), ("lip", "होंठ"), ("chin", "ठुड्डी"), ("cheek", "गाल"),
    ("forehead", "माथा"), ("neck", "गर्दन"), ("shoulder", "कंधा"), ("arm", "बांह"),
    ("elbow", "कोहनी"), ("wrist", "कलाई"), ("hand", "हाथ")
]
english_words, hindi_words = zip(*word_pairs)
word_dict = dict(word_pairs)
reverse_word_dict = {v: k for k, v in word_dict.items()}

def preprocess(text):
    return text.lower()

# Vectorizer and dimensionality reduction (PCA)
vectorizer = CountVectorizer(analyzer='char', ngram_range=(1, 3), preprocessor=preprocess)
all_words = english_words + hindi_words
vectorizer.fit(all_words)

english_vectors = vectorizer.transform(english_words)
hindi_vectors = vectorizer.transform(hindi_words)

combined_vectors = np.vstack((english_vectors.toarray(), hindi_vectors.toarray()))
pca = PCA(n_components=50)
reduced_vectors = pca.fit_transform(combined_vectors)

reduced_english_vectors = reduced_vectors[:len(english_words)]
reduced_hindi_vectors = reduced_vectors[len(english_words):]

labels = ['english'] * len(english_words) + ['hindi'] * len(hindi_words)
X_train, X_test, y_train, y_test = train_test_split(reduced_vectors, labels, test_size=0.2, random_state=42)
print (y_test)
# KNN model
knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(reduced_vectors, english_words + hindi_words)

def translate_word(word, source_lang='english'):
    word = preprocess(word)
    input_vector = vectorizer.transform([word])
    input_reduced = pca.transform(input_vector.toarray())
    
    if source_lang == 'english':
        target_vectors = reduced_hindi_vectors
        target_words = hindi_words
    else:
        target_vectors = reduced_english_vectors
        target_words = english_words
    
    distances, indices = knn.kneighbors(input_reduced)
    nearest_word_index = indices[0][0]
    
    if nearest_word_index < len(english_words):
        nearest_word = english_words[nearest_word_index]
    else:
        nearest_word = hindi_words[nearest_word_index - len(english_words)]
    
    if source_lang == 'english':
        return word_dict.get(nearest_word, nearest_word)
    else:
        return reverse_word_dict.get(nearest_word, nearest_word)

def translate(text, source_lang='english'):
    words = text.lower().split()
    translated_words = [translate_word(word, source_lang) for word in words]
    return ' '.join(translated_words)

def detect_language(text):
    text = preprocess(text)
    input_vector = vectorizer.transform([text])
    input_reduced = pca.transform(input_vector.toarray())
    predicted_lang = knn.predict(input_reduced)
    return 'english' if predicted_lang[0] in english_words else 'hindi'

def calculate_translation_accuracy():
    english_to_hindi_correct = 0
    hindi_to_english_correct = 0
    
    for eng, hin in word_pairs:
        if translate(eng, 'english') == hin:
            english_to_hindi_correct += 1
        if translate(hin, 'hindi') == eng:
            hindi_to_english_correct += 1
    
    total_words = len(word_pairs)
    english_to_hindi_accuracy = (english_to_hindi_correct / total_words) * 100
    hindi_to_english_accuracy = (hindi_to_english_correct / total_words) * 100
    overall_accuracy = (english_to_hindi_accuracy + hindi_to_english_accuracy) / 2
    
    return overall_accuracy

def calculate_bleu_score(reference, hypothesis):
    reference_tokens = reference.split()
    hypothesis_tokens = hypothesis.split()

    if len(hypothesis_tokens) < 4:
        return sentence_bleu([reference_tokens], hypothesis_tokens, weights=(1, 0, 0, 0))
    else:
        return sentence_bleu([reference_tokens], hypothesis_tokens, weights=(0.25, 0.25, 0.25, 0.25))

# Accuracy calculation
translation_accuracy = calculate_translation_accuracy()
print(f"Overall Translation Accuracy: {translation_accuracy:.2f}%")

# Language detection accuracy
lang_detection_predictions = [detect_language(word) for word in all_words]
lang_detection_true = ['english'] * len(english_words) + ['hindi'] * len(hindi_words)
language_detection_accuracy = accuracy_score(lang_detection_true, lang_detection_predictions) * 100
print(f"Language Detection Accuracy: {language_detection_accuracy:.2f}%")